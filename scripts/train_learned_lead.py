"""Pre-train the learned green predictor (chase/online/learned_lead.py) on logged live runs.

    uv run python scripts/train_learned_lead.py --train rep_inf_s21,rep_blind_s21,... --test rep_inf_s23 \
        --speed 500 --out models/learned_lead_500.npz

Samples at packet times t within each speed-500 cell (all phases after settle: the green's path does not depend on
the agent), with a random horizon H in [h_lo, h_hi] so the model serves any H in that range. Features and target as
in chase/online/learned_lead.py; the network (2 x 128 ReLU) learns the correction to the quadratic forecast
(Huber loss). The test run reports error percentiles and the share inside 2T per size at H = 80 and 100 ms,
quadratic vs learned, computed with the module's own numpy forward pass.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from speed500_audit import load

from chase.online.learned_lead import LearnedLead, features
from chase.online.reward import tolerance_T

K = 10


def dataset(run: str, speed: int, rng, h_lo: float, h_hi: float, h_fixed: float | None = None, data="data/online"):
    cfg, clk, p, _c = load(Path(data) / run)
    tsa = (p["t_arrival_us"] - clk["perf_us"]) / 1e6 + clk["sched_s"]
    ph = cfg["sweep"]["phases_s"] if "sweep" in cfg else None
    X, Y, S = [], [], []
    cells = cfg["sweep"]["cells"] if ph else []
    seen = set()
    for cell in cells:
        key = (cell["speed"], int(cell["size"]))
        if cell["speed"] != speed or key in seen and h_fixed is not None:
            continue
        seen.add(key)
        m = (tsa >= cell["t0"] + ph["settle"]) & (tsa < cell["t0"] + sum(ph.values()))
        t = p["t_arrival_us"][m].astype(float) / 1000.0
        g = np.stack([p["gx"][m], p["gy"][m]], 1).astype(float)
        if len(t) < 100:
            continue
        new = np.r_[True, np.any(g[1:] != g[:-1], 1)]
        ts, gs = t[new], g[new]
        for i in range(0, len(t), 2):
            k = np.searchsorted(ts, t[i], side="right") - 1
            h = h_fixed if h_fixed is not None else float(rng.uniform(h_lo, h_hi))
            if k < K or t[i] + h > ts[-1] or t[i] - ts[k - K + 1] > 900.0:
                continue
            f = features(ts[: k + 1], gs[: k + 1], t[i], h, K)
            j = np.searchsorted(ts, t[i] + h, side="right")      # first snapshot after the target
            if j >= len(ts) or ts[j] - ts[j - 1] > 200.0:
                continue
            target = np.array([np.interp(t[i] + h, ts, gs[:, a]) for a in (0, 1)]) - gs[k]
            if np.abs(target - f[-2:]).max() > 25.0:             # a junction inside the horizon
                continue
            X.append(f)
            Y.append(target)
            S.append(key[1])
    return np.array(X), np.array(Y), np.array(S)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--speed", type=int, default=500)
    ap.add_argument("--h-lo", type=float, default=60.0)
    ap.add_argument("--h-hi", type=float, default=120.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    import torch

    rng = np.random.default_rng(0)
    parts = [dataset(r, a.speed, rng, a.h_lo, a.h_hi) for r in a.train.split(",") if (Path("data/online") / r).exists()]
    X = np.concatenate([x[0] for x in parts if len(x[0])])
    Y = np.concatenate([x[1] for x in parts if len(x[1])])
    print(f"train samples {len(X)} from {len(parts)} runs")
    mu, sd = X.mean(0), X.std(0) + 1e-6
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], a.hidden), torch.nn.ReLU(),
                              torch.nn.Linear(a.hidden, a.hidden), torch.nn.ReLU(), torch.nn.Linear(a.hidden, 2))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(Y - X[:, -2:], dtype=torch.float32)
    for ep in range(a.epochs):
        perm = torch.randperm(len(xt))
        for b in range(0, len(xt), 512):
            j = perm[b:b + 512]
            loss = torch.nn.functional.huber_loss(net(xt[j]), yt[j], delta=1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep in (a.epochs // 2,):
            for gp in opt.param_groups:
                gp["lr"] = 3e-4
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, k=K, mu=mu, sd=sd, **{f"W{i}": net[j].weight.detach().numpy().T for i, j in enumerate((0, 2, 4))},
             **{f"b{i}": net[j].bias.detach().numpy() for i, j in enumerate((0, 2, 4))},
             speed=a.speed, h_lo=a.h_lo, h_hi=a.h_hi, train=a.train)
    ll = LearnedLead(a.out, online=False)
    res = {}
    for h in (80.0, 100.0):
        Xt, Yt, St = dataset(a.test, a.speed, rng, 0, 0, h_fixed=h)
        q = Xt[:, -2:]
        pl = q + np.array([ll._mlp(f) for f in Xt])
        for name, pred in (("quadratic", q), ("learned", pl)):
            ae = np.abs(pred - Yt)
            r = {"p50": [float(v) for v in np.median(ae, 0)], "p90": [float(v) for v in np.percentile(ae, 90, 0)]}
            for sz in sorted(set(St.tolist())):
                s = St == sz
                r[f"in2T_{sz}"] = float((ae[s] < 2 * tolerance_T(a.speed, sz)).all(1).mean())
            res[f"H{int(h)}_{name}"] = r
            print(f"H={h:.0f} {name:9s} p50 ({r['p50'][0]:.2f},{r['p50'][1]:.2f}) p90 ({r['p90'][0]:.2f},{r['p90'][1]:.2f}) "
                  + " ".join(f"{a.speed}/{sz}: {100 * r[f'in2T_{sz}']:.1f}%" for sz in sorted(set(St.tolist()))))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
