"""Learned green predictor (self-supervised, online): where will the green be H ms from now?

The app scores the live green, ~70 ms ahead of the packet's snapshot; the live agent's quadratic lead extrapolates
the last 6 snapshots against their first-arrival times, which are jittered by the 16 ms packet grid and the irregular
snapshot refresh (35-70 ms). At speed 500 (2T 2.4-8 px) that prediction error is the whole gap (30 Sep audit,
scripts/speed500_audit.py). A small network that corrects the quadratic, trained on logged data, cut the p90 error
from 2.4-2.9 px to 1.2-1.6 px across seeds (scripts/learned_predictor_eval.py).

Labels need no flags: every snapshot, once it has arrived, is the answer for forecasts made before it. So the model
keeps learning online: each query time t is kept with its features; when a snapshot first seen after t + H arrives,
the target (the snapshot content at t + H, interpolated between first arrivals) is known and the pair joins a replay
buffer; every `train_every` labels one Adam step runs on a random batch.

Features at query time t (as in scripts/train_learned_lead.py): the last K snapshots' positions relative to the newest
(K-1 pairs) and their first-arrival times relative to t (K), the horizon H, and the quadratic forecast (2). The network
outputs the correction to the quadratic; the prediction is relative to the newest snapshot.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np


def quad_forecast(tt: np.ndarray, gg: np.ndarray, h: float) -> np.ndarray:
    """Least-squares quadratic over (tt, gg) evaluated at h (the live lead's poly2, relative coordinates)."""
    A = np.stack([np.ones_like(tt), tt, tt * tt], 1)
    co = np.linalg.lstsq(A, gg, rcond=None)[0]
    return co[0] + co[1] * h + co[2] * h * h


def features(ts: np.ndarray, gs: np.ndarray, t_now: float, h: float, k: int) -> np.ndarray | None:
    """Feature vector from the last k snapshots (first-arrival ms, positions) at query time t_now; None if short."""
    if len(ts) < k:
        return None
    tt = ts[-k:] - t_now
    gg = gs[-k:] - gs[-1]
    q = quad_forecast(tt[-6:], gg[-6:], h)
    return np.concatenate([gg[:-1].ravel(), tt, [h], q])


class LearnedLead:
    def __init__(self, weights: str | Path, h_ms: float = 85.0, online: bool = True, lr: float = 3e-4,
                 train_every: int = 8, batch: int = 256, buffer: int = 20000, max_span_ms: float = 900.0,
                 max_err_px: float = 25.0, seed: int = 0) -> None:
        d = np.load(weights)
        self.k = int(d["k"])
        self.mu, self.sd = d["mu"].astype(np.float64), d["sd"].astype(np.float64)
        self.W = [d[f"W{i}"].astype(np.float64) for i in range(3)]
        self.b = [d[f"b{i}"].astype(np.float64) for i in range(3)]
        self.h_ms = float(h_ms)
        self.online = bool(online)
        self.max_span_ms = float(max_span_ms)
        self.max_err_px = float(max_err_px)
        self.snaps: deque[tuple[float, float, float]] = deque(maxlen=max(64, 4 * self.k))
        self.pending: deque[tuple[float, np.ndarray, np.ndarray]] = deque(maxlen=4096)  # (t_target, feat, g_newest)
        self.buf_x: deque[np.ndarray] = deque(maxlen=int(buffer))
        self.buf_y: deque[np.ndarray] = deque(maxlen=int(buffer))
        self.train_every, self.batch, self.lr = int(train_every), int(batch), float(lr)
        self.n_labels = 0
        self.n_updates = 0
        self.n_pred = 0
        self.n_fallback = 0
        self.err_recent: deque[float] = deque(maxlen=600)     # |label - prediction| max over axes, px
        self.err_quad: deque[float] = deque(maxlen=600)       # the quadratic's error on the same labels
        self._rng = np.random.default_rng(seed)
        self._torch = None

    # -- snapshots and labels -------------------------------------------------------------------------------
    def on_snapshot(self, t_ms: float, x: float, y: float) -> None:
        self.snaps.append((float(t_ms), float(x), float(y)))
        if len(self.snaps) < 2:
            return
        (t0, x0, y0), (t1, x1, y1) = self.snaps[-2], self.snaps[-1]
        while self.pending and self.pending[0][0] <= t1:
            t_tar, feat, g_new = self.pending.popleft()
            if t_tar < t0 or t1 - t0 > 200.0:          # the bracketing pair is gone (a gap): drop the label
                continue
            w = (t_tar - t0) / max(t1 - t0, 1e-6)
            target = np.array([x0 + w * (x1 - x0), y0 + w * (y1 - y0)]) - g_new
            q = feat[-2:]
            pred = q + self._mlp(feat)
            err = float(np.abs(target - pred).max())
            if err > self.max_err_px:                  # a path junction inside the horizon: not a lesson for the fit
                continue
            self.err_recent.append(err)
            self.err_quad.append(float(np.abs(target - q).max()))
            self.buf_x.append(feat)
            self.buf_y.append(target - q)
            self.n_labels += 1
            if self.online and self.n_labels % self.train_every == 0 and len(self.buf_x) >= self.batch:
                self._train_step()

    def record(self, t_now_ms: float) -> None:
        """Keep a query at t_now for a later label (online learning)."""
        if not self.online:
            return
        f = self._feat(t_now_ms)
        if f is not None:
            self.pending.append((t_now_ms + self.h_ms, f, np.array(self.snaps[-1][1:])))

    # -- prediction -----------------------------------------------------------------------------------------
    def _feat(self, t_now_ms: float, h: float | None = None) -> np.ndarray | None:
        if len(self.snaps) < self.k:
            return None
        arr = np.array(list(self.snaps)[-self.k:])
        if t_now_ms - arr[0, 0] > self.max_span_ms:     # a pause / gap in the history
            return None
        return features(arr[:, 0], arr[:, 1:], t_now_ms, self.h_ms if h is None else float(h), self.k)

    def _mlp(self, f: np.ndarray) -> np.ndarray:
        z = (f - self.mu) / self.sd
        z = np.maximum(z @ self.W[0] + self.b[0], 0.0)
        z = np.maximum(z @ self.W[1] + self.b[1], 0.0)
        return z @ self.W[2] + self.b[2]

    def predict(self, t_now_ms: float, h: float | None = None) -> tuple[float, float] | None:
        """Green at t_now + H relative to the newest snapshot (px), or None (caller falls back)."""
        f = self._feat(t_now_ms, h)
        if f is None:
            self.n_fallback += 1
            return None
        self.n_pred += 1
        p = f[-2:] + self._mlp(f)
        return float(p[0]), float(p[1])

    # -- online training ------------------------------------------------------------------------------------
    def _train_step(self) -> None:
        if self._torch is None:
            import torch

            net = torch.nn.Sequential(torch.nn.Linear(self.W[0].shape[0], self.W[0].shape[1]), torch.nn.ReLU(),
                                      torch.nn.Linear(self.W[1].shape[0], self.W[1].shape[1]), torch.nn.ReLU(),
                                      torch.nn.Linear(self.W[2].shape[0], self.W[2].shape[1]))
            with torch.no_grad():
                for i, j in enumerate((0, 2, 4)):
                    net[j].weight.copy_(torch.tensor(self.W[i].T))
                    net[j].bias.copy_(torch.tensor(self.b[i]))
            net = net.double()
            self._torch = (torch, net, torch.optim.Adam(net.parameters(), lr=self.lr))
        torch, net, opt = self._torch
        n = len(self.buf_x)
        j = self._rng.integers(0, n, size=self.batch)
        X = torch.tensor((np.array([self.buf_x[i] for i in j]) - self.mu) / self.sd)
        Y = torch.tensor(np.array([self.buf_y[i] for i in j]))
        loss = torch.nn.functional.huber_loss(net(X), Y, delta=1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for i, jj in enumerate((0, 2, 4)):
                self.W[i] = net[jj].weight.detach().numpy().T.copy()
                self.b[i] = net[jj].bias.detach().numpy().copy()
        self.n_updates += 1

    def diagnostics(self) -> dict:
        e = np.array(self.err_recent) if self.err_recent else np.array([np.nan])
        q = np.array(self.err_quad) if self.err_quad else np.array([np.nan])
        return {"ll_err_p50": float(np.nanmedian(e)), "ll_err_p90": float(np.nanpercentile(e, 90)),
                "ll_quad_err_p90": float(np.nanpercentile(q, 90)), "ll_updates": self.n_updates,
                "ll_labels": self.n_labels, "ll_fallback": self.n_fallback}
