"""Multi-symbol calendar alignment and multi-symbol walk-forward tests."""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import kolibribt as kbt  # noqa: E402
from kolibribt import metrics  # noqa: E402


def _ts_day(y: int, m: int, d: int) -> int:
    return int(datetime(y, m, d, 23, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)


def _frame(days: list[int], seed: int, bars_per_day: int = 4):
    rng = np.random.default_rng(seed)
    ts = []
    close = []
    dev = []
    for d in days:
        t0 = _ts_day(2026, 1, d)
        for j in range(bars_per_day):
            ts.append(t0 + j * 60_000_000_000)
            close.append(100.0 + len(ts) * 0.01 + seed * 0.1)
            dev.append(1.0 if j == 0 else 0.0)
    c = np.asarray(close, dtype=np.float64)
    return {
        "open": c.copy(),
        "high": c + 0.1,
        "low": c - 0.1,
        "close": c,
        "microprice_dev": np.asarray(dev, dtype=np.float64),
        "ts_event": np.asarray(ts, dtype=np.int64),
    }


def _strategy() -> kbt.Strategy:
    return (
        kbt.Strategy.create("multi-cal")
        .long_entry("microprice_dev > 0.5")
        .short_entry("microprice_dev < -0.5")
        .long_exit("microprice_dev < 0.5")
        .short_exit("microprice_dev > -0.5")
        .params(thr=[1.0, 2.0])
    )


def test_multi_symbol_union_calendar_aligns_missing_days():
    # A trades days 5,6,7,8; B misses day 6.
    a = _frame([5, 6, 7, 8], seed=1)
    b = _frame([5, 7, 8], seed=2)
    st = _strategy()
    res = st.run({"A": a, "B": b}, weights={"A": 0.6, "B": 0.4}, record_trades=True)
    assert res.day_labels == ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]
    assert len(res.day_eq) == 4
    ra = st.run(a)
    rb = st.run(b)
    assert ra.day_labels == res.day_labels
    assert rb.day_labels == ["2026-01-05", "2026-01-07", "2026-01-08"]
    aligned_b = np.array([rb.day_eq[0], rb.day_eq[0], rb.day_eq[1], rb.day_eq[2]])
    rets = 0.6 * metrics.daily_returns(ra.day_eq, 1.0) + 0.4 * metrics.daily_returns(aligned_b, 1.0)
    exp = np.cumprod(1.0 + rets)
    exp = exp / exp[0]
    np.testing.assert_allclose(res.day_eq, exp, rtol=0, atol=1e-12)
    assert res.n_trades == ra.n_trades + rb.n_trades


def test_multi_symbol_calendar_alignment_sweep_and_random_sweep():
    a = _frame([5, 6, 7, 8], seed=3)
    b = _frame([5, 7, 8], seed=4)
    st = _strategy()
    data = {"A": a, "B": b}
    weights = {"A": 0.5, "B": 0.5}
    assert st.sweep(data, {"thr": [1.0, 2.0]}, weights=weights, workers=2).results
    sw = st.sweep(data, {"thr": [1.0, 2.0]}, weights=weights, workers=2)
    for r, th in zip(sw.results, [1.0, 2.0]):
        assert r.params == {"thr": th}
        assert r.day_labels == ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]
        assert len(r.day_eq) == 4
    rs = st.random_sweep(data, {"thr": (0.5, 2.5)}, n_samples=3, seed=7, workers=2)
    assert len(rs) == 3
    for r in rs:
        assert len(r.day_eq) == 4 and len(r.pnls) == r.n_trades


def test_multi_symbol_walk_forward_with_different_calendars():
    a = _frame([5, 6, 7, 8], seed=5)
    b = _frame([5, 6, 7, 8], seed=6)
    st = _strategy()
    wf = st.walk_forward(
        {"A": a, "B": b}, {"thr": [1.0, 2.0]},
        train_days=2, test_days=1, workers=2, weights={"A": 0.6, "B": 0.4},
    )
    assert len(wf.windows) >= 1
    assert len(wf.combined_equity) == len(wf.windows)
    for w in wf.windows:
        assert set(w) >= {"window", "train_days", "test_days", "selected_params",
                          "train_objective", "test_return_pct", "test_sharpe", "test_trades"}
        assert w["selected_params"] in ({"thr": 1.0}, {"thr": 2.0})
    # Window with a symbol absent (B ends at day 7, union test day 8) must not fail.
    b_short = _frame([5, 6, 7], seed=7)
    wf2 = st.walk_forward(
        {"A": a, "B": b_short}, {"thr": [1.0, 2.0]},
        train_days=2, test_days=1, workers=2,
    )
    assert len(wf2.windows) >= 2
    assert np.isfinite(wf2.combined_equity).all()


def test_multi_symbol_rebalance_cost():
    a = _frame([5, 6, 7, 8], seed=11)
    b = _frame([5, 6, 7, 8], seed=12)
    data = {"A": a, "B": b}
    w = {"A": 0.6, "B": 0.4}
    base = _strategy()
    free = base.run(data, params={"thr": 1.0}, weights=w)
    assert base.rebalance_cost_frac == 0.0
    assert base.rebalance_cost(bps=25) is base
    assert base.rebalance_cost_frac == pytest.approx(0.0025)
    with pytest.raises(ValueError):
        base.rebalance_cost(frac=0.1, bps=1)
    with pytest.raises(ValueError):
        base.rebalance_cost(frac=-0.1)
    with pytest.raises(ValueError):
        base.rebalance_cost(frac=1.0)
    paid = base.run(data, params={"thr": 1.0}, weights=w)
    # Rebalancing costs reduce equity whenever weights drift; zero-drift days
    # are unchanged. The sweep must agree with run for the same params.
    assert paid.day_eq[-1] <= free.day_eq[-1] + 1e-12
    assert np.isfinite(paid.day_eq).all()
    sw = base.sweep(data, {"thr": [1.0, 2.0]}, weights=w, workers=2).results
    assert len(sw) == 2
    for r in sw:
        manual = base.run(data, params=r.params, weights=w)
        np.testing.assert_allclose(r.day_eq, manual.day_eq, rtol=0, atol=1e-12)
    # Deterministic hand-check on a single drifting return pair.
    raw = [np.array([0.0, 0.10]), np.array([0.0, -0.10])]
    eq = base._combine_weighted_returns(raw, ["A", "B"], {"A": 0.5, "B": 0.5}, 0.01)
    # day 1: rp=0, drift=[0.55,0.45], turnover=0.05, cost=0.0005 -> r=-0.0005
    np.testing.assert_allclose(eq, [1.0, 0.9995], rtol=0, atol=1e-12)
    base.rebalance_cost(bps=0.0)
