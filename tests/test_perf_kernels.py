"""Coverage for AVX2/SIMD paths, zero-copy IO and Rust walk-forward/multi-symbol loops."""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import kolibribt as kbt  # noqa: E402
from kolibribt import _rust  # noqa: E402
from kolibribt.rules import compile_expression  # noqa: E402


def _data(n=2500, seed=3):
    rng = np.random.default_rng(seed)
    close = 20000 + np.cumsum(rng.normal(0, 0.25, n))
    open_ = close + rng.normal(0, 0.05, n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.3, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.3, n))
    dev = rng.normal(0, 1, n)
    day_end = np.arange(499, n, 500, dtype=np.int64)
    if day_end[-1] != n - 1:
        day_end = np.append(day_end, n - 1)
    return {"open": open_, "high": high, "low": low, "close": close, "microprice_dev": dev}, day_end


def test_rules_fast_bitset_matches_numpy_with_nans():
    if not _rust.available():
        pytest.skip("native core missing")
    rng = np.random.default_rng(99)
    n = 1500
    x = rng.normal(0, 1, n)
    y = rng.normal(0, 1, n)
    x[::17] = np.nan
    y[::23] = np.nan
    cols = {"x": x, "y": y}
    cases = [
        ("x > 0.25", x > 0.25),
        ("x >= 0.25", x >= 0.25),
        ("x < -0.25", x < -0.25),
        ("x <= -0.25", x <= -0.25),
        ("x == 0.0", x == 0.0),
        ("x != 0.0", x != 0.0),
        ("0.25 < x", 0.25 < x),
        ("x > y", x > y),
        ("x <= y", x <= y),
        ("not (x > 0.0)", ~(x > 0.0)),
        ("(x > 0.0) & (y < 0.5)", (x > 0.0) & (y < 0.5)),
        ("(x > 0.0) | (y > 0.0)", (x > 0.0) | (y > 0.0)),
        ("(x > 0.0) ^ (y > 0.0)", (x > 0.0) ^ (y > 0.0)),
        ("(x * 2.0 - y) > 0.3", (x * 2.0 - y) > 0.3),
    ]
    for expr, expected in cases:
        ce = compile_expression(expr, cols.keys(), [])
        got = ce.eval_bits(cols, [])
        want = kbt.to_bits(np.asarray(expected, dtype=np.bool_))
        np.testing.assert_array_equal(got, want, err_msg=expr)
        np.testing.assert_array_equal(ce.eval(cols, []), np.asarray(expected, dtype=np.bool_), err_msg=expr)


def test_metrics_and_tick_simd_edges():
    eq = np.array([1.0, 1.1, 1.1, 1.05, 1.2], dtype=np.float64)
    prev = np.concatenate(([1.0], eq[:-1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = np.where(prev != 0.0, eq / prev - 1.0, 0.0)
    expected = np.nan_to_num(expected, nan=0.0, posinf=0.0, neginf=0.0)
    np.testing.assert_array_equal(kbt.metrics.daily_returns(eq), expected)
    eq_zero = np.array([1.0, 0.0, 0.0, 0.5], dtype=np.float64)
    assert np.isfinite(kbt.metrics.daily_returns(eq_zero)).all()

    rng = np.random.default_rng(5)
    n = 4099
    bid = 100 + rng.normal(0, 0.1, n)
    ask = bid + 0.25
    bsz = rng.uniform(0, 10, n)
    asz = rng.uniform(0, 10, n)
    bsz[:10] = 0.0; asz[:5] = 0.0
    bsz[5] = np.nan; asz[6] = np.inf
    mp = kbt.microprice(bid, ask, bsz, asz)
    for i in range(n):
        denom = bsz[i] + asz[i]
        exp = (bid[i] * asz[i] + ask[i] * bsz[i]) / denom if denom > 0 and np.isfinite(denom) else 0.5 * (bid[i] + ask[i])
        assert mp[i] == pytest.approx(exp, rel=1e-12, abs=1e-12)
    obi = kbt.order_book_imbalance(bsz, asz)
    for i in range(20):
        denom = bsz[i] + asz[i]
        exp = (bsz[i] - asz[i]) / denom if denom > 0 and np.isfinite(denom) else 0.0
        assert obi[i] == pytest.approx(exp, rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(kbt.spread_ticks(bid, ask, 0.25), 1.0, rtol=1e-12)
    assert np.all(kbt.spread_ticks(bid, ask, 0.0) == 0.0)


def _write_io_files(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    df = pd.DataFrame({
        "ts_event": np.array([1_700_000_000_000_000_000, 1_700_000_001_000_000_001], dtype=np.int64),
        "open": [100.0, 101.25], "high": [101.0, 102.0], "low": [99.5, 100.75],
        "close": [100.5, 101.75], "feat": [0.1, np.nan],
    })
    out = {}
    for suffix in ("csv", "parquet", "feather"):
        p = tmp_path / f"bars.{suffix}"
        if suffix == "csv":
            df.to_csv(p, index=False)
        elif suffix == "parquet":
            df.to_parquet(p, index=False)
        else:
            df.to_feather(p)
        out[suffix] = p
    return out


def test_zero_copy_io_owner_and_views(tmp_path):
    if not (_rust.available() and _rust.io_csv_available()):
        pytest.skip("Rust IO unavailable")
    files = _write_io_files(tmp_path)
    lib = _rust.load_library()
    if not hasattr(lib, "kbt_io_open"):
        pytest.skip("zero-copy Rust IO unavailable")
    for fmt in ("csv", "parquet", "feather"):
        raw = _rust.io_table_to_arrays(str(files[fmt]), fmt)
        assert set(raw) == {"ts_event", "open", "high", "low", "close", "feat"}
        assert raw["ts_event"].dtype == np.int64
        np.testing.assert_allclose(raw["open"], [100.0, 101.25])
        np.testing.assert_allclose(raw["close"], [100.5, 101.75])
        np.testing.assert_allclose(raw["feat"], [0.1, np.nan], equal_nan=True)
        # zero-copy view backed by a ctypes buffer that keeps the Rust table owner
        arr = raw["open"]
        assert not arr.flags.owndata
        assert arr.base is not None and hasattr(arr.base, "_owner")
        view = arr[:]
        del raw, arr
        gc.collect()
        np.testing.assert_allclose(view, [100.0, 101.25])


def test_csv_streaming_edge_cases(tmp_path):
    p = tmp_path / "edge.csv"
    p.write_text(
        'ts,open,high,low,close,feat,bad\n'
        '1700000000000000000,100,101,99.5,100.5,,1\n'
        '1700000001000000000,100.5,101.5,100.0,101.0,nan,oops\n'
        '1700000002000000000,101,102,100.5,101.5,0.25,3\n',
        encoding="utf-8",
    )
    if not (_rust.available() and _rust.io_csv_available()):
        pytest.skip("Rust CSV IO unavailable")
    import kolibribt.io as kio
    out = kio.load_csv(p)
    assert set(out) == {"ts_event", "open", "high", "low", "close", "feat"}
    np.testing.assert_allclose(out["close"], [100.5, 101.0, 101.5])
    np.testing.assert_allclose(out["feat"], [np.nan, np.nan, 0.25], equal_nan=True)
    assert out["ts_event"].dtype == np.int64


def test_multi_symbol_native_matches_python_loop(monkeypatch):
    if not (_rust.available() and hasattr(_rust, "strategy_run_multi")):
        pytest.skip("native multi-symbol runner unavailable")
    d1, de = _data(2500, 41)
    d2, _ = _data(2500, 42)
    st = (
        kbt.Strategy.create("multi")
        .long_entry("microprice_dev > 0.7").short_entry("microprice_dev < -0.7")
        .long_exit("microprice_dev < 0.0").short_exit("microprice_dev > 0.0")
        .stop_loss(ticks=20, tick_size=0.25)
        .take_profit(ticks=40, tick_size=0.25)
        .trailing_stop(fraction=0.001)
        .exit_after_bars(50)
    )
    weights = {"AAA": 0.7, "BBB": 0.3}
    native = st.run({"AAA": d1, "BBB": d2}, day_end=de, weights=weights, record_trades=True)
    monkeypatch.delattr(_rust, "strategy_run_multi")
    fallback = st.run({"AAA": d1, "BBB": d2}, day_end=de, weights=weights, record_trades=True)
    np.testing.assert_allclose(native.day_eq, fallback.day_eq, rtol=0, atol=1e-15)
    assert native.n_trades == fallback.n_trades
    np.testing.assert_allclose(np.sort(native.pnls), np.sort(fallback.pnls), rtol=0, atol=1e-12)
    tn, tf = native.trades(), fallback.trades()
    assert list(tn.columns) == list(tf.columns)
    assert list(tn["symbol"]) == list(tf["symbol"])
    np.testing.assert_allclose(tn["pnl"], tf["pnl"], rtol=0, atol=1e-12)


def test_walk_forward_native_matches_python_loop(monkeypatch):
    if not (_rust.available() and hasattr(_rust, "walk_forward_run")):
        pytest.skip("native walk-forward runner unavailable")
    data, de = _data(4000, 5)
    st = (
        kbt.Strategy.create("wf")
        .long_entry("microprice_dev > thr").short_entry("microprice_dev < -thr")
        .long_exit("microprice_dev < 0.0").short_exit("microprice_dev > 0.0")
        .params(thr=[0.4, 0.8, 1.2])
        .fees(frac=0.00001).stop_loss(fraction=0.002).take_profit(fraction=0.004)
        .exit_after_bars(120)
    )
    native = st.walk_forward(data, day_end=de, train_days=4, test_days=2, workers=2)
    monkeypatch.delattr(_rust, "walk_forward_run")
    fallback = st.walk_forward(data, day_end=de, train_days=4, test_days=2, workers=2)
    assert len(native.windows) == len(fallback.windows) and len(native.windows) >= 1
    for a, b in zip(native.windows, fallback.windows):
        assert a["selected_params"] == b["selected_params"]
        assert a["train_objective"] == pytest.approx(b["train_objective"], abs=1e-12)
        assert a["test_return_pct"] == pytest.approx(b["test_return_pct"], abs=1e-12)
        assert a["test_sharpe"] == pytest.approx(b["test_sharpe"], abs=1e-12)
        assert a["test_trades"] == b["test_trades"]
    np.testing.assert_allclose(native.combined_equity, fallback.combined_equity, rtol=0, atol=1e-12)
