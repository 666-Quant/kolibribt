"""Randomized property/differential tests for Rust kernels vs references."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import kolibribt as kbt  # noqa: E402
from kolibribt.rules import compile_expression  # noqa: E402


def test_random_bar_engine_matches_python_reference():
    for seed in range(25):
        rng = np.random.default_rng(1000 + seed)
        n = 260
        close = 100.0 + np.cumsum(rng.normal(0.0, 0.4, n))
        open_ = close + rng.normal(0.0, 0.08, n)
        high = np.maximum(open_, close) + rng.uniform(0.0, 0.5, n)
        low = np.minimum(open_, close) - rng.uniform(0.0, 0.5, n)
        nd = int(rng.integers(1, 7))
        cuts = np.sort(rng.choice(np.arange(1, n), size=nd - 1, replace=False))
        de = np.concatenate((cuts, [n - 1])).astype(np.int64)
        p = float(rng.uniform(0.04, 0.15))
        le = rng.random(n) < p
        lx = rng.random(n) < p
        se = rng.random(n) < p
        sx = rng.random(n) < p
        kw = dict(
            contracts=float(rng.choice([0.5, 1.0, 2.0])),
            sl_stop=float(rng.choice([0.0, rng.uniform(0.002, 0.02)])),
            tp_stop=float(rng.choice([0.0, rng.uniform(0.003, 0.03)])),
            fees_frac=float(rng.choice([0.0, rng.uniform(0.0, 0.0001)])),
            slip_frac=float(rng.choice([0.0, rng.uniform(0.0, 0.00005)])),
            init_cash=float(rng.choice([10_000.0, 50_000.0, 100_000.0])),
        )
        ref = kbt.simulate(open_=open_, high=high, low=low, close=close,
                           long_entry=le, long_exit=lx, short_entry=se, short_exit=sx,
                           day_end=de, **kw)
        fast = kbt.simulate_fast(open_=open_, high=high, low=low, close=close,
                                 long_entry=le, long_exit=lx, short_entry=se, short_exit=sx,
                                 day_end=de, **kw)
        assert fast["n_trades"] == ref["n_trades"], seed
        np.testing.assert_allclose(fast["day_eq"], ref["day_eq"], rtol=0, atol=1e-6, err_msg=str(seed))
        if ref["n_trades"]:
            np.testing.assert_allclose(fast["pnls"], ref["pnls"], rtol=0, atol=1e-6, err_msg=str(seed))


def test_random_rule_expressions_match_numpy_and_bits():
    rng = np.random.default_rng(2026)
    n = 4000
    cols = {
        "a": rng.normal(0, 1, n),
        "b": rng.normal(0, 1, n),
        "c": rng.uniform(0.1, 5.0, n),
    }
    cols["a"][::97] = np.nan
    cols["b"][::131] = np.inf
    ops = [">", "<", ">=", "<="]
    arith = [("a", "b"), ("a", "c"), ("c", "a"), ("b", "c")]
    for _ in range(60):
        xname, yname = arith[int(rng.integers(0, len(arith)))]
        op = ops[int(rng.integers(0, len(ops)))]
        const = float(rng.uniform(-1.5, 1.5))
        rhs_val = float(f"{float(rng.uniform(0.0, 1.0)):.3f}")
        expr = f"({xname} {op} {const}) & ({yname} < {rhs_val})"
        ce = compile_expression(expr, cols.keys(), [])
        got = ce.eval(cols)
        if op == ">":
            left = cols[xname] > const
        elif op == "<":
            left = cols[xname] < const
        elif op == ">=":
            left = cols[xname] >= const
        else:
            left = cols[xname] <= const
        expected = left & (cols[yname] < rhs_val)
        np.testing.assert_array_equal(got, expected, err_msg=expr)
        bits = ce.eval_bits(cols, n=n)
        raw = np.unpackbits(np.ascontiguousarray(bits).view(np.uint8), bitorder="little")[:n].astype(bool)
        np.testing.assert_array_equal(raw, expected, err_msg=expr)
        # arithmetic expression sanity as a numeric rule root
        aexpr = f"({xname} + {yname}) * 0.5 > {const:.3f}"
        ce2 = compile_expression(aexpr, cols.keys(), [])
        exp2 = (cols[xname] + cols[yname]) * 0.5 > float(f"{const:.3f}")
        np.testing.assert_array_equal(ce2.eval(cols), exp2, err_msg=aexpr)


def test_random_black_scholes_put_call_parity_and_iv_roundtrip():
    rng = np.random.default_rng(77)
    for _ in range(80):
        s = float(rng.uniform(20.0, 300.0))
        k = float(rng.uniform(20.0, 300.0))
        t = float(rng.uniform(0.03, 3.0))
        r = float(rng.uniform(-0.01, 0.08))
        q = float(rng.uniform(0.0, 0.04))
        vol = float(rng.uniform(0.08, 0.8))
        c = kbt.bs_price(s, k, t, r, vol, "call", q)
        p = kbt.bs_price(s, k, t, r, vol, "put", q)
        parity = s * math.exp(-q * t) - k * math.exp(-r * t)
        assert c == pytest.approx(p + parity, rel=1e-10, abs=1e-9)
        assert c >= max(s * math.exp(-q * t) - k * math.exp(-r * t), 0.0) - 1e-9
        intrinsic_c = max(s * math.exp(-q * t) - k * math.exp(-r * t), 0.0)
        if c > intrinsic_c + 1e-8:
            iv_c = kbt.implied_volatility(c, s, k, t, r, "call", q)
            assert iv_c == pytest.approx(vol, rel=2e-4, abs=2e-4)
        intrinsic_p = max(k * math.exp(-r * t) - s * math.exp(-q * t), 0.0)
        if p > intrinsic_p + 1e-8:
            iv_p = kbt.implied_volatility(p, s, k, t, r, "put", q)
            assert iv_p == pytest.approx(vol, rel=2e-4, abs=2e-4)


def test_random_csv_projected_load_matches_pandas(tmp_path):
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(55)
    for trial in range(10):
        n = int(rng.integers(5, 80))
        base = int(rng.integers(1_700_000_000, 1_800_000_000)) * 1_000_000_000
        ts = base + np.cumsum(rng.integers(1, 1_000_000, n))
        df = pd.DataFrame({
            "ts_event": ts,
            "open": rng.normal(100, 1, n),
            "high": rng.normal(101, 1, n),
            "low": rng.normal(99, 1, n),
            "close": rng.normal(100, 1, n),
            "feat": rng.normal(size=n),
            **{f"x{i}": rng.normal(size=n) for i in range(4)},
        })
        if n > 4:
            df.loc[2, "feat"] = np.nan
        p = tmp_path / f"r{trial}.csv"
        df.to_csv(p, index=False)
        cols = ["ts_event", "open", "high", "low", "close", "feat"]
        got = kbt.io.load_csv(p, columns=cols)
        want = pd.read_csv(p, usecols=cols)
        for c in cols:
            if c == "ts_event":
                np.testing.assert_array_equal(got[c], want[c].to_numpy())
            else:
                np.testing.assert_allclose(got[c], want[c].to_numpy(), rtol=0, atol=1e-12, equal_nan=True)
