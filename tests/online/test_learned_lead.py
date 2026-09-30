"""Learned green predictor (chase/online/learned_lead.py): prediction, self-labelling, online training, actor use."""
import numpy as np

from chase.online.learned_lead import LearnedLead, features, quad_forecast


def _zero_model(path, k=10, hidden=8):
    nf = 2 * (k - 1) + k + 1 + 2
    rng = np.random.default_rng(0)
    np.savez(path, k=k, mu=np.zeros(nf), sd=np.ones(nf), W0=rng.normal(0, 0.1, (nf, hidden)), b0=np.zeros(hidden),
             W1=rng.normal(0, 0.1, (hidden, hidden)), b1=np.zeros(hidden), W2=np.zeros((hidden, 2)), b2=np.zeros(2))
    return path


def _circle(t_ms):
    w = 2 * np.pi / 8000.0
    return 400 + 150 * np.cos(w * t_ms), 300 + 150 * np.sin(w * t_ms)


def test_zero_correction_equals_the_quadratic(tmp_path):
    ll = LearnedLead(_zero_model(tmp_path / "m.npz"), h_ms=80.0, online=False)
    t = 0.0
    for _ in range(12):
        x, y = _circle(t)
        ll.on_snapshot(t, round(x), round(y))
        t += 49.0
    p = ll.predict(t)
    arr = np.array(list(ll.snaps)[-10:])
    f = features(arr[:, 0], arr[:, 1:], t, 80.0, 10)
    q = quad_forecast(f[18:28][-6:], (arr[:, 1:] - arr[-1, 1:])[-6:], 80.0)
    assert p is not None and np.allclose(p, q)
    assert ll.predict(t + 5000.0) is None          # history older than max_span_ms: fall back


def test_online_labels_and_training(tmp_path):
    ll = LearnedLead(_zero_model(tmp_path / "m.npz"), h_ms=80.0, online=True, train_every=4, batch=16)
    rng = np.random.default_rng(1)
    t, tp = 0.0, 0.0
    while t < 20000.0:
        x, y = _circle(t)
        ll.on_snapshot(t, round(x), round(y))
        nxt = t + rng.uniform(35, 65)
        while tp < nxt:                              # packets every ~16 ms between snapshots
            ll.record(tp)
            tp += 16.0
        t = nxt
    d = ll.diagnostics()
    assert d["ll_labels"] > 500 and d["ll_updates"] > 50
    assert np.isfinite(d["ll_err_p90"]) and d["ll_err_p90"] < 3.0


def test_actor_uses_the_learned_lead_against_stub(tmp_path):
    import csv

    from chase.online.actor import Actor
    from chase.online.common import load_config
    from chase.sim.server import StubServerThread, make_twin

    w = _zero_model(tmp_path / "m.npz")
    cfg = load_config(None, {
        "probe": {"on_connect": False}, "trust": {"hi_init": [1200, 900], "grow_px": 0},
        "schedule": {"echo_at_start": False, "eval_every_min": 0, "echo_every_min": 0},
        "lead": {"enabled": True, "method": "learned", "tau_ms": 70.0, "continuous": True,
                 "learned": {"weights": str(w), "h_ms": 85.0, "online": True}},
        "actor": {"metrics_every_s": 1.0}})
    twin = make_twin("nominal", seed=6, speed=200, size=50)
    with StubServerThread(twin, port=0, tx_period_ms=6.5) as srv:
        rc = Actor(cfg, tmp_path, host="127.0.0.1", port=srv.port, seconds=8.0).run()
    assert rc == 0
    with open(tmp_path / "metrics.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[-1]["lead_method"].startswith("learned")
    assert int(rows[-1]["ll_labels"]) > 0
