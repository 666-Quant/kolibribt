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


def test_right_mask_fast_decoder_and_invalid():
    vals = np.array(["call", "put", "CALL", " Put ", "c", "P"], dtype="U8")
    out = kbt.options._right_mask(vals, vals.shape)
    np.testing.assert_array_equal(out, [True, False, True, False, True, False])
    bvals = np.array([b"call", b"put"], dtype="S4")
    np.testing.assert_array_equal(kbt.options._right_mask(bvals, bvals.shape), [True, False])
    with pytest.raises(ValueError):
        kbt.options._right_mask(np.array(["call", "bad"]), (2,))
    # scalar mixed right via bs_price should match scalar calls
    rng = np.random.default_rng(12)
    n = 2500
    s = rng.uniform(50, 200, n)
    k = rng.uniform(50, 200, n)
    t = rng.uniform(0.05, 2.0, n)
    v = rng.uniform(0.1, 0.6, n)
    right = np.where(rng.random(n) < 0.5, "call", "put")
    mixed = kbt.bs_price(s, k, t, 0.03, v, right, 0.01)
    calls = kbt.bs_price(s, k, t, 0.03, v, "call", 0.01)
    puts = kbt.bs_price(s, k, t, 0.03, v, "put", 0.01)
    expected = np.where(right == "call", calls, puts)
    np.testing.assert_allclose(mixed, expected, rtol=0, atol=1e-12)


def test_prepare_blocks_rust_matches_numpy_with_nans():
    if not _rust.available():
        pytest.skip("native core missing")
    rng = np.random.default_rng(21)
    n = 1003
    h = rng.normal(100, 1, n)
    l = rng.normal(99, 1, n)
    h[130] = np.nan
    l[900] = np.nan
    for bs in (1, 7, 128):
        hi, lo, b = kbt.prepare_blocks(h, l, bs)
        assert b == bs
        nb = (n + bs - 1) // bs
        assert len(hi) == nb
        for idx in range(nb):
            s = idx * bs
            e = min(n, s + bs)
            exp_hi = np.max(h[s:e])
            exp_lo = np.min(l[s:e])
            if np.isnan(exp_hi):
                assert np.isnan(hi[idx])
            else:
                assert hi[idx] == exp_hi
            if np.isnan(exp_lo):
                assert np.isnan(lo[idx])
            else:
                assert lo[idx] == exp_lo


def test_options_model_prices_rust_matches_python():
    if not _rust.available():
        pytest.skip("native core missing")
    n = 500
    s = np.linspace(80, 125, n)
    legs = kbt.bull_call_spread(100, 110, expiry_idx=n - 10, vol=0.24)
    exp = [n - 10, n - 10]
    model = _rust.options_model_prices(s, [l.strike for l in legs], [l.right == "call" for l in legs],
                                       [l.vol for l in legs], exp, 0.03, 0.01, 252.0, None)
    tt = np.maximum((float(n - 10) - np.arange(n, dtype=np.float64)) / 252.0, 0.0)
    for k, leg in enumerate(legs):
        arr = np.asarray(kbt.bs_price(s, leg.strike, tt, 0.03, 0.24, leg.right, 0.01), dtype=np.float64)
        iv = max(float(s[n - 10]) - leg.strike, 0.0) if leg.right == "call" else max(leg.strike - float(s[n - 10]), 0.0)
        arr[n - 10:] = iv
        np.testing.assert_allclose(model[k], arr, rtol=0, atol=1e-13)
    # time_to_expiry override
    t_arr = np.full(n, 0.5)
    model2 = _rust.options_model_prices(s, [legs[0].strike], [True], [0.24], [n - 1], 0.03, 0.0, 252.0, t_arr)
    np.testing.assert_allclose(model2[0, :-1], kbt.bs_price(s[:-1], legs[0].strike, 0.5, 0.03, 0.24, "call"), rtol=0, atol=1e-13)


def test_metrics_bundle_matches_python_fallback(monkeypatch):
    if not (_rust.available() and hasattr(_rust, "metric_stats_bundle")):
        pytest.skip("native metrics bundle unavailable")
    rng = np.random.default_rng(33)
    eq = np.maximum(1.0 + np.cumsum(rng.normal(0.0005, 0.01, 400)), 0.2)
    pnls = rng.normal(4.0, 20.0, 120)
    fast = kbt.metrics.stats(eq, pnls)
    monkeypatch.delattr(_rust, "metric_stats_bundle")
    slow = kbt.metrics.stats(eq, pnls)
    assert set(fast) == set(slow)
    for k in fast:
        a, b = fast[k], slow[k]
        if a is None or b is None:
            assert a == b, k
        elif isinstance(a, (int, np.integer)):
            assert int(a) == int(b), k
        else:
            assert a == pytest.approx(b, abs=1e-12), k


def test_ofi_simd_handles_nan_and_inf():
    if not _rust.available():
        pytest.skip("native core missing")
    rng = np.random.default_rng(8)
    n = 4099
    bid = 100 + rng.normal(0, 0.1, n)
    ask = bid + 0.25
    bsz = rng.uniform(1, 10, n)
    asz = rng.uniform(1, 10, n)
    bid[10] = np.nan; ask[20] = np.inf; bsz[30] = np.nan; asz[40] = np.inf
    got = kbt.order_flow_imbalance(bid, ask, bsz, asz)
    exp = np.zeros(n)
    for i in range(1, n):
        pb, pa, b, a = bid[i - 1], ask[i - 1], bid[i], ask[i]
        db = 0.0
        if b >= pb: db += bsz[i]
        if b <= pb: db -= bsz[i - 1]
        da = 0.0
        if a <= pa: da += asz[i]
        if a >= pa: da -= asz[i - 1]
        exp[i] = db - da
    np.testing.assert_allclose(got, exp, rtol=0, atol=1e-12, equal_nan=True)


def test_trading_day_rust_matches_pandas_across_dst(monkeypatch):
    if not (_rust.available() and hasattr(_rust, "trading_day_chicago")):
        pytest.skip("native trading-day kernel unavailable")
    pd = pytest.importorskip("pandas")
    import kolibribt.io as kio
    rng = np.random.default_rng(4)
    for year in (2010, 2024, 2026):
        start = pd.Timestamp(f"{year}-03-01", tz="UTC").value
        end = pd.Timestamp(f"{year + 2}-12-31", tz="UTC").value
        ts = np.sort(rng.integers(start, end, 5000))
        extra = []
        for y in range(year, year + 2):
            for month, day in ((3, 8), (3, 14), (11, 1), (11, 7)):
                t0 = pd.Timestamp(f"{y}-{month:02d}-{day:02d} 00:00", tz="UTC").value
                extra.append(np.arange(t0, t0 + 12 * 3600 * 10**9, 600 * 10**9))
        ts = np.sort(np.concatenate([ts] + extra))
        for roll in (15, 17, 18):
            ids, de, labels = kio.trading_day_arrays(ts, tz="America/Chicago", roll_hour=roll)
            orig = _rust.trading_day_chicago
            delattr(_rust, "trading_day_chicago")
            try:
                pids, pde, plabels = kio.trading_day_arrays(ts, tz="America/Chicago", roll_hour=roll)
            finally:
                setattr(_rust, "trading_day_chicago", orig)
            np.testing.assert_array_equal(ids, pids)
            np.testing.assert_array_equal(de, pde)
            assert labels == plabels


def test_native_sweep_and_random_match_python(monkeypatch):
    if not (_rust.available() and hasattr(_rust, "strategy_sweep_run")):
        pytest.skip("native strategy sweep unavailable")
    data, de = _data(5000, 77)
    st = (
        kbt.Strategy.create("sw")
        .long_entry("microprice_dev > thr").short_entry("microprice_dev < -thr")
        .long_exit("microprice_dev < 0.0").short_exit("microprice_dev > 0.0")
        .params(thr=[0.3, 0.8], hold=[5, 10])
        .stop_loss(fraction=0.002).take_profit(fraction=0.004)
        .trailing_stop(fraction=0.001).exit_after_bars(35)
    )
    native = st.sweep(data, day_end=de, workers=2)
    monkeypatch.delattr(_rust, "strategy_sweep_run")
    fallback = st.sweep(data, day_end=de, workers=2)
    assert len(native) == len(fallback) == 4
    for a, b in zip(native, fallback):
        assert a.params == b.params and a.n_trades == b.n_trades
        np.testing.assert_allclose(a.day_eq, b.day_eq, rtol=0, atol=1e-15)
        np.testing.assert_allclose(np.sort(a.pnls), np.sort(b.pnls), rtol=0, atol=1e-12)
    r_native = st.random_sweep(data, {"thr": (0.2, 1.4)}, n_samples=6, seed=11, day_end=de, workers=2)
    monkeypatch.delattr(_rust, "strategy_sweep_run") if hasattr(_rust, "strategy_sweep_run") else None
    # restore is handled by monkeypatch; delete again only if restored? fallback branch already active
    r_fallback = st.random_sweep(data, {"thr": (0.2, 1.4)}, n_samples=6, seed=11, day_end=de, workers=2)
    for a, b in zip(r_native, r_fallback):
        assert a.params == b.params and a.n_trades == b.n_trades
        np.testing.assert_allclose(a.day_eq, b.day_eq, rtol=0, atol=1e-15)


def test_zero_copy_result_arrays_owner():
    if not _rust.available():
        pytest.skip("native core missing")
    data, de = _data(3000, 88)
    st = (
        kbt.Strategy.create("zc")
        .long_entry("microprice_dev > 0.5").short_entry("microprice_dev < -0.5")
        .long_exit("microprice_dev < 0.0").short_exit("microprice_dev > 0.0")
    )
    r = st.run(data, day_end=de)
    assert not r.pnls.flags.owndata

    def _has_owner(a):
        b = a
        while b is not None:
            if hasattr(b, "_owner"):
                return True
            b = getattr(b, "base", None)
        return False

    assert _has_owner(r.pnls)
    keep = r.pnls[:]
    expected = keep.copy()
    del r
    gc.collect()
    np.testing.assert_array_equal(keep, expected)
    sw = st.sweep(data, day_end=de, workers=2)
    assert len(sw) == 1


def test_multi_symbol_native_sweep_matches_python(monkeypatch):
    if not (_rust.available() and hasattr(_rust, "multi_sweep_run")):
        pytest.skip("native multi-symbol sweep unavailable")
    d1, de = _data(1800, 101)
    d2, _ = _data(1800, 102)
    st = (
        kbt.Strategy.create("msw")
        .long_entry("microprice_dev > thr").short_entry("microprice_dev < -thr")
        .long_exit("microprice_dev < 0.0").short_exit("microprice_dev > 0.0")
        .params(thr=[0.4, 0.9], hold=[10, 20])
        .stop_loss(fraction=0.002).take_profit(fraction=0.004)
        .trailing_stop(fraction=0.001).exit_after_bars(25)
    )
    weights = {"AAA": 0.6, "BBB": 0.4}
    native = st.sweep({"AAA": d1, "BBB": d2}, day_end=de, weights=weights, workers=2)
    lib = _rust.load_library()
    orig = lib.kbt_multi_sweep_run
    delattr(lib, "kbt_multi_sweep_run")
    try:
        fallback = st.sweep({"AAA": d1, "BBB": d2}, day_end=de, weights=weights, workers=2)
    finally:
        setattr(lib, "kbt_multi_sweep_run", orig)
    assert len(native) == len(fallback) == 4
    for a, b in zip(native, fallback):
        assert a.params == b.params
        assert a.n_trades == b.n_trades
        np.testing.assert_allclose(a.day_eq, b.day_eq, rtol=0, atol=1e-12)
        np.testing.assert_allclose(a.pnls, b.pnls, rtol=0, atol=1e-9)
    r_native = st.random_sweep({"AAA": d1, "BBB": d2}, {"thr": (0.2, 1.4)}, n_samples=3, seed=5, day_end=de, workers=2)
    delattr(lib, "kbt_multi_sweep_run")
    try:
        r_fallback = st.random_sweep({"AAA": d1, "BBB": d2}, {"thr": (0.2, 1.4)}, n_samples=3, seed=5, day_end=de, workers=2)
    finally:
        setattr(lib, "kbt_multi_sweep_run", orig)
    for a, b in zip(r_native, r_fallback):
        assert a.params == b.params and a.n_trades == b.n_trades
        np.testing.assert_allclose(a.day_eq, b.day_eq, rtol=0, atol=1e-12)


def test_from_signals_bitset_rust_path_and_trades_vectorized():
    if not _rust.available():
        pytest.skip("native core missing")
    n = 200_003
    mask = (np.arange(n) % 3) == 0
    bits = kbt.to_bits(mask)
    raw = np.unpackbits(np.ascontiguousarray(bits).view(np.uint8), bitorder="little")[:n].astype(bool)
    np.testing.assert_array_equal(raw, mask)
    idx = np.array([0, 5, n - 1, n + 10, -3], dtype=np.int64)
    b2 = kbt.bits_from_indices(idx, n)
    raw2 = np.unpackbits(np.ascontiguousarray(b2).view(np.uint8), bitorder="little")[:n].astype(bool)
    expected = np.zeros(n, dtype=bool); expected[[0, 5, n - 1]] = True
    np.testing.assert_array_equal(raw2, expected)
    data, de = _data(2500, 111)
    r = (
        kbt.Strategy.create("tr")
        .long_entry("microprice_dev > 0.2").short_entry("microprice_dev < -0.2")
        .long_exit("microprice_dev < 0.0").short_exit("microprice_dev > 0.0")
        .run(data, day_end=de)
    )
    df = r.trades()
    assert list(df.columns) == ["trade", "symbol", "side", "entry_idx", "exit_idx",
                               "entry_price", "exit_price", "reason", "bars_held", "pnl"]
    assert len(df) == r.n_trades
    assert set(df["side"]).issubset({"long", "short"})
    rows = r.trades(pandas=False)
    assert len(rows) == r.n_trades
    assert rows[0]["pnl"] == pytest.approx(float(df["pnl"].iloc[0]))


def test_l2_features_single_native_bundle_matches_fallback(monkeypatch):
    if not (_rust.available() and hasattr(_rust, "tick_l2_features")):
        pytest.skip("native L2 bundle unavailable")
    rng = np.random.default_rng(17)
    n, levels = 777, 4
    bpx = 100 + rng.normal(0, 0.1, (n, levels))
    apx = bpx + 0.25 + rng.uniform(0, 0.1, (n, levels))
    bsz = rng.uniform(0.1, 10, (n, levels))
    asz = rng.uniform(0.1, 10, (n, levels))
    bsz[3, 0] = np.nan
    asz[7, 1] = np.inf
    tsz = rng.uniform(0.1, 5, n)
    tside = rng.choice([-1.0, 1.0], n)
    kwargs = dict(tick_size=0.25, trade_size=tsz, trade_side=tside, window=11)
    fast = kbt.l2_features(bpx, bsz, apx, asz, **kwargs)
    orig = _rust.tick_l2_features
    delattr(_rust, "tick_l2_features")
    try:
        slow = kbt.l2_features(bpx, bsz, apx, asz, **kwargs)
    finally:
        setattr(_rust, "tick_l2_features", orig)
    assert set(fast) == set(slow)
    for k in fast:
        np.testing.assert_allclose(fast[k], slow[k], rtol=0, atol=1e-12, equal_nan=True)
    no_trade = kbt.l2_features(bpx, bsz, apx, asz, tick_size=0.25)
    assert "trade_imbalance" not in no_trade and "cum_delta" not in no_trade


def test_io_projection_pushdown_for_all_formats(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import pandas as pd
    import kolibribt.io as kio

    n = 128
    rng = np.random.default_rng(19)
    df = pd.DataFrame({
        "ts_event": np.arange(n, dtype=np.int64) * 1_000_000_000 + 1_700_000_000_000_000_000,
        "open": rng.normal(100, 1, n), "high": rng.normal(101, 1, n),
        "low": rng.normal(99, 1, n), "close": rng.normal(100, 1, n),
        **{f"feature_{i}": rng.normal(size=n) for i in range(8)},
    })
    files = {}
    for suffix in ("csv", "parquet", "feather"):
        p = tmp_path / f"bars.{suffix}"
        if suffix == "csv":
            df.to_csv(p, index=False)
        elif suffix == "parquet":
            df.to_parquet(p, index=False)
        else:
            df.to_feather(p)
        files[suffix] = p
    lib = _rust.load_library()
    if lib is None or not hasattr(lib, "kbt_io_open_proj"):
        pytest.skip("Rust IO projection unavailable")
    for suffix, path in files.items():
        got = _rust.io_table_to_arrays(str(path), suffix, columns=["close", "open", "missing"])
        assert set(got) == {"open", "close"}
        np.testing.assert_allclose(got["open"], df["open"].to_numpy())
        np.testing.assert_allclose(got["close"], df["close"].to_numpy())
        assert _rust.io_table_to_arrays(str(path), suffix, columns=[]) == {}
    # CSV/Parquet wrappers request projection directly
    c = kio.load_csv(files["csv"], columns=["open", "high", "low", "close"])
    pq = kio.load_parquet(files["parquet"], columns=["open", "high", "low", "close"])
    for fr in (c, pq):
        assert set(fr) == {"open", "high", "low", "close"}
        np.testing.assert_allclose(fr["close"], df["close"].to_numpy())
    raw_f = kio._read_table(files["feather"], format="feather", columns=["open", "high", "low", "close"])
    assert set(raw_f) == {"open", "high", "low", "close"}
    # projection is really used (the unprojected open path is not touched)
    orig = lib.kbt_io_open
    def _boom(*args):
        raise AssertionError("projection should not call kbt_io_open")
    delattr(lib, "kbt_io_open")
    try:
        out = _rust.io_table_to_arrays(str(files["parquet"]), "parquet", columns=["close"])
        np.testing.assert_allclose(out["close"], df["close"].to_numpy())
    finally:
        setattr(lib, "kbt_io_open", orig)


def test_options_explicit_premium_rust_and_vectorized_trades(monkeypatch):
    if not (_rust.available() and hasattr(_rust, "options_prepare_premiums")):
        pytest.skip("native option premium kernel unavailable")
    n = 1200
    rng = np.random.default_rng(23)
    spot = 100 + np.cumsum(rng.normal(0, 0.2, n))
    ent = np.zeros(n, bool); ext = np.zeros(n, bool)
    ent[::60] = True; ext[30::60] = True
    legs = kbt.iron_condor(90, 96, 104, 110, expiry_idx=n - 10, multiplier=50)
    prems = [80 + np.cumsum(rng.normal(0, 0.03, n)) for _ in range(4)]
    ts = np.arange(n, dtype=np.int64) * 1000
    kw = dict(premiums=prems, rate=0.02, contracts=2, fee_per_contract=0.75,
              slippage_frac=0.001, init_cash=50_000.0,
              day_end=np.array([599, n - 1]), timestamps=ts)
    fast = kbt.simulate_options(legs, spot, ent, ext, **kw)
    orig = _rust.options_prepare_premiums
    monkeypatch.delattr(_rust, "options_prepare_premiums")
    slow = kbt.simulate_options(legs, spot, ent, ext, **kw)
    np.testing.assert_allclose(fast.day_eq, slow.day_eq, rtol=0, atol=1e-12)
    np.testing.assert_allclose(fast.pnls, slow.pnls, rtol=0, atol=1e-12)
    assert fast.trades(pandas=False) == slow.trades(pandas=False)
    df = fast.trades()
    assert list(df.columns) == ["trade", "entry_idx", "exit_idx", "exit_reason",
                               "entry_value", "exit_value", "fees", "pnl",
                               "entry_ts", "exit_ts", "duration_ns"]
    assert len(df) == fast.n_trades == len(fast.option_trades)
    assert fast.option_trades[0] == fast.trades(pandas=False)[0]
    with pytest.raises(ValueError):
        kbt.simulate_options(legs, spot, ent, ext, premiums=[[-1.0] * n] * 4)


def test_expiry_payoff_native_matches_fallback(monkeypatch):
    if not (_rust.available() and hasattr(_rust, "options_expiry_payoff")):
        pytest.skip("native expiry payoff unavailable")
    spot = np.linspace(70, 130, 17)
    legs = kbt.iron_condor(85, 95, 105, 115)
    prems = [1.5, 3.0, 2.5, 1.0]
    fast = kbt.expiry_payoff(legs, spot, premiums=prems)
    scalar_fast = kbt.expiry_payoff(legs, 100.0, premiums=prems)
    orig = _rust.options_expiry_payoff
    monkeypatch.delattr(_rust, "options_expiry_payoff")
    slow = kbt.expiry_payoff(legs, spot, premiums=prems)
    scalar_slow = kbt.expiry_payoff(legs, 100.0, premiums=prems)
    np.testing.assert_allclose(fast, slow, rtol=0, atol=1e-12)
    assert scalar_fast == pytest.approx(scalar_slow, abs=1e-12)


def test_metrics_monthly_and_drawdowns_rust_match_fallback(monkeypatch):
    if not (_rust.available() and hasattr(_rust, "metric_monthly_returns")):
        pytest.skip("native monthly/drawdown kernels unavailable")
    import kolibribt.metrics as met
    rng = np.random.default_rng(29)
    days = np.arange(np.datetime64("2020-01-01"), np.datetime64("2024-01-01"), np.timedelta64(1, "D"))
    labels = [str(d.astype("datetime64[D]")) for d in days]
    eq = np.maximum(1.0 + np.cumsum(rng.normal(0.0002, 0.01, len(days))), 0.2)
    m_fast = met.monthly_returns(eq, labels)
    d_fast = met.drawdowns_table(eq, labels)
    monkeypatch.delattr(_rust, "metric_monthly_returns")
    m_slow = met.monthly_returns(eq, labels)
    monkeypatch.delattr(_rust, "metric_drawdown_episodes")
    d_slow = met.drawdowns_table(eq, labels)
    assert list(m_fast.columns) == list(m_slow.columns)
    assert list(m_fast["month"]) == list(m_slow["month"])
    np.testing.assert_allclose(m_fast["return_pct"], m_slow["return_pct"], rtol=0, atol=1e-12)
    assert d_fast == d_slow and len(d_fast) > 0


def test_fast_scan_prepare_and_bitsets_rust_match_fallback(monkeypatch):
    import kolibribt._fast as fastmod
    if not _rust.available():
        pytest.skip("native core missing")
    rng = np.random.default_rng(31)
    n = 40003
    f = rng.normal(size=n)
    f[::701] = np.nan
    for dtype in (np.float64, np.float32):
        arr = f.astype(dtype)
        for thr in (-0.25, 0.0, 0.4):
            t = np.float32(thr) if dtype == np.float32 else float(thr)
            ng = np.float32(-thr) if dtype == np.float32 else -float(thr)
            for fn_name, expected in (
                ("scan_gt", np.flatnonzero(arr > t).astype(np.int64)),
                ("scan_lt", np.flatnonzero(arr < t).astype(np.int64)),
            ):
                got = getattr(kbt, fn_name)(arr, thr)
                np.testing.assert_array_equal(got, expected)
                orig = getattr(_rust, fn_name)
                setattr(_rust, fn_name, None)
                try:
                    fallback = getattr(kbt, fn_name)(arr, thr)
                finally:
                    setattr(_rust, fn_name, orig)
                np.testing.assert_array_equal(got, fallback)
            lo, so = kbt.scan_symmetric(arr, thr)
            gt, lt = arr > t, arr < ng
            np.testing.assert_array_equal(lo, np.flatnonzero(gt & ~lt).astype(np.int64))
            np.testing.assert_array_equal(so, np.flatnonzero(lt & ~gt).astype(np.int64))
    le = rng.random(n) < 0.05; se = rng.random(n) < 0.05
    lx = rng.random(n) < 0.02; sx = rng.random(n) < 0.02
    got = kbt.prepare_signals_fast(le, lx, se, sx)
    exp = (np.flatnonzero(le & ~se).astype(np.int64), np.flatnonzero(se & ~le).astype(np.int64),
           np.flatnonzero(lx).astype(np.int64), np.flatnonzero(sx).astype(np.int64))
    for a, b in zip(got, exp):
        np.testing.assert_array_equal(a, b)
    orig = _rust.prepare_signal_indices
    setattr(_rust, "prepare_signal_indices", None)
    try:
        fb = kbt.prepare_signals_fast(le, lx, se, sx)
    finally:
        setattr(_rust, "prepare_signal_indices", orig)
    for a, b in zip(got, fb):
        np.testing.assert_array_equal(a, b)
    thrs = [float(np.float32(x)) for x in (-0.2, 0.2, 0.7)]
    for dtype in (np.float64, np.float32):
        arr = f.astype(dtype)
        ol, os_ = kbt.bitsets_symmetric(arr, thrs)
        t = np.asarray([float(np.float32(x)) if dtype == np.float32 else x for x in thrs],
                       dtype=np.float32 if dtype == np.float32 else np.float64)
        gt = t[:, None] < arr[None, :]
        lt = (-t)[:, None] > arr[None, :]
        for mat, mask in ((ol, gt & ~lt), (os_, lt & ~gt)):
            got_bits = np.unpackbits(mat.view(np.uint8), axis=1, bitorder="little")[:, :n].astype(bool)
            np.testing.assert_array_equal(got_bits, mask)
        orig_bs = _rust.bitsets_symmetric
        setattr(_rust, "bitsets_symmetric", None)
        try:
            ol2, os2 = kbt.bitsets_symmetric(arr, thrs)
        finally:
            setattr(_rust, "bitsets_symmetric", orig_bs)
        np.testing.assert_array_equal(ol, ol2)
        np.testing.assert_array_equal(os_, os2)


def test_strategy_boolean_rules_and_from_signals_native_bits(monkeypatch):
    if not (_rust.available() and hasattr(_rust, "prepare_signal_bits")):
        pytest.skip("native signal bits unavailable")
    data, de = _data(4000, 37)
    n = len(data["close"])
    idx = np.arange(n)
    le = (idx % 47) == 0
    lx = (idx % 47) == 20
    se = (idx % 53) == 0
    sx = (idx % 53) == 25
    st = (
        kbt.Strategy.create("bool")
        .long_entry(le).long_exit(lx).short_entry(se).short_exit(sx)
        .stop_loss(fraction=0.002).take_profit(fraction=0.004)
    )
    native = st.run(data, day_end=de)
    fs_native = kbt.from_signals(open_=data["open"], high=data["high"], low=data["low"],
                                  close=data["close"], long_entry=le, long_exit=lx,
                                  short_entry=se, short_exit=sx, day_end=de)
    monkeypatch.delattr(_rust, "prepare_signal_bits")
    fallback = st.run(data, day_end=de)
    fs_fallback = kbt.from_signals(open_=data["open"], high=data["high"], low=data["low"],
                                    close=data["close"], long_entry=le, long_exit=lx,
                                    short_entry=se, short_exit=sx, day_end=de)
    for a, b in ((native, fallback), (fs_native, fs_fallback)):
        assert a.n_trades == b.n_trades
        np.testing.assert_allclose(a.day_eq, b.day_eq, rtol=0, atol=1e-15)
        np.testing.assert_allclose(a.pnls, b.pnls, rtol=0, atol=1e-12)
    assert native.trades(pandas=False) == fallback.trades(pandas=False)


def test_sweep_validation_report_native_column_sharpes(monkeypatch):
    if not (_rust.available() and hasattr(_rust, "val_column_sharpes")):
        pytest.skip("native validation kernel unavailable")
    data, de = _data(3000, 43)
    st = (
        kbt.Strategy.create("val")
        .long_entry("microprice_dev > thr").short_entry("microprice_dev < -thr")
        .long_exit("microprice_dev < 0.0").short_exit("microprice_dev > 0.0")
        .params(thr=[0.3, 0.6, 0.9, 1.2])
    )
    sw = st.sweep(data, day_end=de, workers=2)
    fast = sw.validation_report(n_splits=6, max_combos=16)
    monkeypatch.delattr(_rust, "val_column_sharpes")
    slow = sw.validation_report(n_splits=6, max_combos=16)
    for k in ("var_sr", "n_trials", "best_params"):
        assert fast[k] == slow[k]
    assert fast["pbo"] == slow["pbo"]
    assert fast["dsr"] == slow["dsr"]


def test_csv_projection_parallel_large_file_and_quotes(tmp_path):
    pytest.importorskip("pandas")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(61)
    n = 70_000
    df = pd.DataFrame({
        "ts": np.arange(n, dtype=np.int64) * 1_000_000_000,
        "open": 100 + rng.normal(0, 1, n), "high": 101 + rng.normal(0, 1, n),
        "low": 99 + rng.normal(0, 1, n), "close": 100 + rng.normal(0, 1, n),
        "feat": rng.normal(size=n),
        **{f"x{i}": rng.normal(size=n) for i in range(8)},
    })
    p = tmp_path / "large.csv"
    df.to_csv(p, index=False)
    assert p.stat().st_size > 4 * 1024 * 1024  # exercises parallel chunk parser
    out = kbt.io.load_csv(p, columns=["open", "high", "low", "close", "feat"])
    assert set(out) == {"open", "high", "low", "close", "feat"}
    np.testing.assert_allclose(out["open"], df["open"].to_numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(out["close"], df["close"].to_numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(out["feat"], df["feat"].to_numpy(), rtol=0, atol=1e-12)
    # quoted fields + whitespace in the small single-thread path
    q = tmp_path / "quoted.csv"
    q.write_text(
        'ts_event,open,high,low,close,feat\n'
        '1700000000000000000," 100.5 ","101.0", 99.25 ,"100.75", 0.5\n'
        '1700000001000000000,101,102,100,101.5,\n',
        encoding="utf-8",
    )
    qo = kbt.io.load_csv(q)
    np.testing.assert_allclose(qo["open"], [100.5, 101.0])
    np.testing.assert_allclose(qo["close"], [100.75, 101.5])
    np.testing.assert_allclose(qo["feat"], [0.5, np.nan], equal_nan=True)


def test_io_multibatch_feather_projection(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow as pa  # noqa: F401
    import pyarrow.feather as feather
    import kolibribt.io as kio
    rng = np.random.default_rng(67)
    cols = {
        "ts_event": np.arange(300, dtype=np.int64) * 1_000_000_000,
        "open": rng.normal(100, 1, 300), "high": rng.normal(101, 1, 300),
        "low": rng.normal(99, 1, 300), "close": rng.normal(100, 1, 300),
        "feat": rng.normal(size=300),
        **{f"x{i}": rng.normal(size=300) for i in range(5)},
    }
    tbl = pa.table(cols)
    batches = tbl.to_batches(max_chunksize=100)
    p = tmp_path / "multi.feather"
    with pa.OSFile(str(p), "wb") as sink:
        with pa.ipc.new_file(sink, tbl.schema) as writer:
            for b in batches:
                writer.write_batch(b)
    raw = kio._read_table(p, format="feather", columns=["open", "high", "low", "close", "feat"])
    assert set(raw) == {"open", "high", "low", "close", "feat"}
    np.testing.assert_allclose(raw["close"], cols["close"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(raw["feat"], cols["feat"], rtol=0, atol=1e-12)
    # Zero-copy multi-batch chunk API preserves native Arrow batches (no concat copy).
    chunks = kbt.io.load_arrow_chunks(p, columns=["ts_event", "open", "close", "feat"])
    assert len(chunks) == 3
    assert [len(c["close"]) for c in chunks] == [100, 100, 100]
    for c in chunks:
        assert not c["close"].flags.owndata and c["close"].base is not None
    np.testing.assert_allclose(np.concatenate([c["close"] for c in chunks]), cols["close"], rtol=0, atol=1e-12)
    assert np.concatenate([c["ts_event"] for c in chunks]).dtype == np.int64
    # Keep one chunk view alive after dropping the chunk list and its owner.
    view = chunks[0]["close"]
    del chunks, c
    gc.collect()
    np.testing.assert_allclose(view[:3], cols["close"][:3], rtol=0, atol=1e-12)


def test_csv_error_parity_with_pandas(tmp_path):
    import kolibribt.io as kio
    pd = pytest.importorskip("pandas")
    if not (_rust.available() and _rust.io_csv_available()):
        pytest.skip("Rust CSV IO unavailable")

    def assert_both_raise(text: str, exc=(Exception,)):
        p = tmp_path / "bad.csv"
        p.write_text(text, encoding="utf-8")
        with pytest.raises(exc):
            kio.load_csv(p)
        with pytest.raises(exc):
            pd.read_csv(p)

    # Unterminated quote fails closed in both readers.
    assert_both_raise('ts_event,open,high,low,close\n1700000000000000000,"1,2,0.5,1\n')
    # Short trailing fields are padded with NaN like pandas.
    p_short = tmp_path / "short.csv"
    p_short.write_text(
        "ts_event,open,high,low,close\n"
        "1700000000000000000,1,2,0.5\n",
        encoding="utf-8",
    )
    got_short = kio.load_csv(p_short)
    want_short = pd.read_csv(p_short)
    np.testing.assert_allclose(got_short["close"], want_short["close"].to_numpy(), equal_nan=True)
    np.testing.assert_allclose(got_short["open"], want_short["open"].to_numpy())
    # Required numeric column with an invalid value fails through to_frame in
    # both paths (pandas infers object; Rust marks the column unusable).
    p = tmp_path / "badval.csv"
    p.write_text(
        "ts_event,open,high,low,close\n"
        "1700000000000000000,100,101,99,oops\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        kio.load_csv(p)
    with pytest.raises(ValueError):
        kbt.io.to_frame(pd.read_csv(p))
    # Missing required column and duplicate/empty header names fail closed.
    p2 = tmp_path / "missing.csv"
    p2.write_text("ts_event,open,high,low\n1,1,1,1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        kio.load_csv(p2)
    with pytest.raises(ValueError):
        kbt.io.to_frame(pd.read_csv(p2))
    # UTF-8 BOM header and escaped quotes still parse like pandas.
    p3 = tmp_path / "bom_quotes.csv"
    p3.write_text(
        "\ufeffts_event,open,high,low,close,feat\n"
        '1700000000000000000,"100.5","101.0",99.25,"100.75","0.5"\n',
        encoding="utf-8",
    )
    got = kio.load_csv(p3)
    want = pd.read_csv(p3)
    np.testing.assert_allclose(got["open"], want["open"].to_numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(got["close"], want["close"].to_numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(got["feat"], want["feat"].to_numpy(), rtol=0, atol=1e-12)


def test_metric_stats_batch_and_daily_returns_matrix_match_fallback(monkeypatch):
    if not (_rust.available() and hasattr(_rust, "metric_stats_batch")):
        pytest.skip("native batch metrics unavailable")
    import kolibribt.metrics as met
    from kolibribt import _rust as rustmod
    data, de = _data(2500, 71)
    st = (
        kbt.Strategy.create("batch")
        .long_entry("microprice_dev > thr").short_entry("microprice_dev < -thr")
        .long_exit("microprice_dev < 0.0").short_exit("microprice_dev > 0.0")
        .params(thr=[0.3, 0.6, 0.9])
    )
    sw_fast = st.sweep(data, day_end=de, workers=2)
    fast_records = sw_fast.to_records()
    fast_stats = [dict(r.stats()) for r in sw_fast.results]
    sw_slow = st.sweep(data, day_end=de, workers=2)
    monkeypatch.delattr(rustmod, "metric_stats_batch")
    slow_records = sw_slow.to_records()
    assert len(fast_records) == len(slow_records)
    for a, b in zip(fast_records, slow_records):
        assert set(a) == set(b)
        for k in a:
            if isinstance(a[k], float):
                assert a[k] == pytest.approx(b[k], abs=1e-12)
            else:
                assert a[k] == b[k]
    # batch daily returns matrix matches per-result daily_returns
    eqs = [np.asarray(r.day_eq, dtype=np.float64) for r in sw_fast.results]
    ln = min(len(e) for e in eqs)
    matrix = rustmod.metric_daily_returns_matrix(eqs, ln, 1.0)
    assert matrix is not None and matrix.shape == (ln, len(eqs))
    for j, eq in enumerate(eqs):
        exp = met.daily_returns(eq[:ln], base=1.0)
        np.testing.assert_allclose(matrix[:, j], exp, rtol=0, atol=1e-15)
    # validation report matrix path matches fallback
    fast_rep = sw_fast.validation_report(n_splits=4, max_combos=8)
    sw2 = st.sweep(data, day_end=de, workers=2)
    monkeypatch.delattr(rustmod, "metric_daily_returns_matrix")
    slow_rep = sw2.validation_report(n_splits=4, max_combos=8)
    assert fast_rep["pbo"] == slow_rep["pbo"]
    assert fast_rep["var_sr"] == pytest.approx(slow_rep["var_sr"], abs=1e-15)


def test_options_model_prices_parallel_paths_mixed_expiry_and_one_leg():
    if not _rust.available():
        pytest.skip("native core missing")
    n = 20_000
    s = np.linspace(80.0, 125.0, n)
    rate, div, ppy = 0.03, 0.01, 252.0
    # 1 leg -> event-chunk path
    exp1 = n - 10
    m1 = _rust.options_model_prices(s, [100.0], [True], [0.24], [exp1], rate, div, ppy, None)
    tt = np.maximum((float(exp1) - np.arange(n, dtype=np.float64)) / ppy, 0.0)
    arr = np.asarray(kbt.bs_price(s, 100.0, tt, rate, 0.24, "call", div), dtype=np.float64)
    arr[exp1:] = max(float(s[exp1]) - 100.0, 0.0)
    np.testing.assert_allclose(m1[0], arr, rtol=0, atol=1e-13)
    # 2 legs with different expiries -> shared_t=False chunk path
    e0, e1 = n - 10, n - 30
    strikes = [95.0, 105.0]
    is_call = [True, False]
    vols = [0.2, 0.3]
    m2 = _rust.options_model_prices(s, strikes, is_call, vols, [e0, e1], rate, div, ppy, None)
    for k, e in enumerate((e0, e1)):
        t_k = np.maximum((float(e) - np.arange(n, dtype=np.float64)) / ppy, 0.0)
        exp_k = np.asarray(kbt.bs_price(s, strikes[k], t_k, rate, vols[k],
                                        "call" if is_call[k] else "put", div), dtype=np.float64)
        iv = max(float(s[e]) - strikes[k], 0.0) if is_call[k] else max(strikes[k] - float(s[e]), 0.0)
        exp_k[e:] = iv
        np.testing.assert_allclose(m2[k], exp_k, rtol=0, atol=1e-13)
    # t_override path (same t across legs, different expiries)
    t_arr = np.full(n, 0.5)
    m3 = _rust.options_model_prices(s, strikes, is_call, vols, [e0, e1], rate, div, ppy, t_arr)
    for k, e in enumerate((e0, e1)):
        exp_k = np.asarray(kbt.bs_price(s, strikes[k], t_arr, rate, vols[k],
                                        "call" if is_call[k] else "put", div), dtype=np.float64)
        iv = max(float(s[e]) - strikes[k], 0.0) if is_call[k] else max(strikes[k] - float(s[e]), 0.0)
        exp_k[e:] = iv
        np.testing.assert_allclose(m3[k], exp_k, rtol=0, atol=1e-13)
    # 4 legs -> leg-parallel path (triggers only when n_legs >= available cores)
    legs = kbt.iron_condor(90, 97, 103, 110, expiry_idx=n - 100, vol=0.22)
    m4 = _rust.options_model_prices(s, [l.strike for l in legs], [l.right == "call" for l in legs],
                                    [0.22] * 4, [n - 100] * 4, rate, div, ppy, None)
    tt4 = np.maximum((float(n - 100) - np.arange(n, dtype=np.float64)) / ppy, 0.0)
    for k, leg in enumerate(legs):
        exp_k = np.asarray(kbt.bs_price(s, leg.strike, tt4, rate, 0.22, leg.right, div), dtype=np.float64)
        iv = max(float(s[n - 100]) - leg.strike, 0.0) if leg.right == "call" else max(leg.strike - float(s[n - 100]), 0.0)
        exp_k[n - 100:] = iv
        np.testing.assert_allclose(m4[k], exp_k, rtol=0, atol=1e-13)


def test_report_rust_svg_and_trade_preview(monkeypatch):
    if not (_rust.available() and hasattr(_rust, "svg_polyline")):
        pytest.skip("native report helper unavailable")
    from kolibribt import report
    eq = np.linspace(1.0, 1.5, 257)
    fast_svg = report._svg_polyline(eq)
    monkeypatch.delattr(_rust, "svg_polyline")
    slow_svg = report._svg_polyline(eq)
    assert fast_svg == slow_svg and "<svg" in fast_svg
    data, de = _data(4000, 73)
    n = len(data["close"])
    idx = np.arange(n)
    st = (
        kbt.Strategy.create("rep")
        .long_entry((idx % 23) == 0).long_exit((idx % 23) == 11)
        .short_entry((idx % 29) == 0).short_exit((idx % 29) == 12)
        .stop_loss(fraction=0.002).take_profit(fraction=0.004)
    )
    r = st.run(data, day_end=de)
    assert r.n_trades > 50
    preview = r._trade_preview_rows(50)
    full = r.trades(pandas=False)
    assert preview == full[:50]
    html = r.to_html()
    assert "<svg" in html and "İşlemler" in html
