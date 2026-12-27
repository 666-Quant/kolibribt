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
