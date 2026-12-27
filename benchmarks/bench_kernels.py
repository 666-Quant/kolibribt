"""Benchmark AVX2 rule/metric/indicator/tick/options kernels (synthetic timing data).

Run: python benchmarks/bench_kernels.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kolibribt as kbt  # noqa: E402
from kolibribt import _rust  # noqa: E402
from kolibribt.rules import compile_expression  # noqa: E402


def _bench(fn, reps: int, warm: int = 2) -> float:
    for _ in range(warm):
        fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps * 1000.0


def main() -> None:
    rng = np.random.default_rng(123)
    n_rules = 4_000_000
    dev = rng.normal(0, 1, n_rules)
    d = rng.normal(0, 1, n_rules)
    ce = compile_expression("(dev > thr) & (d > 0.0)", ["dev", "d"], ["thr"])
    ce.eval_bits({"dev": dev, "d": d}, {"thr": 0.3})
    t_rules = _bench(lambda: ce.eval_bits({"dev": dev, "d": d}, {"thr": 0.3}), 5)
    del dev, d

    eq = np.maximum(1.0 + np.cumsum(rng.normal(0.0001, 0.01, n_rules)) / 10.0, 0.2)
    rets = kbt.metrics.daily_returns(eq)
    t_daily = _bench(lambda: kbt.metrics.daily_returns(eq), 15)
    t_sharpe = _bench(lambda: kbt.metrics.sharpe(rets), 10)

    x = rng.normal(0, 1, 2_000_000)
    t_diff = _bench(lambda: kbt.indicators.diff(x, 1), 20)
    t_clip = _bench(lambda: kbt.indicators.clip(x, -1.0, 1.0), 20)

    n_tick = 1_000_000
    bid = 100 + rng.normal(0, 0.1, n_tick)
    ask = bid + 0.25
    bsz = rng.uniform(1, 10, n_tick)
    asz = rng.uniform(1, 10, n_tick)
    kbt.microprice(bid, ask, bsz, asz)
    t_mp = _bench(lambda: kbt.microprice(bid, ask, bsz, asz), 15)
    t_obi = _bench(lambda: kbt.order_book_imbalance(bsz, asz), 15)
    t_spread = _bench(lambda: kbt.spread_ticks(bid, ask, 0.25), 20)

    n_opt = 100_000
    prem = np.abs(rng.normal(5, 1, (4, n_opt)))
    signs = np.array([1, -1, -1, 1], dtype=np.int32)
    qty = np.ones(4)
    mult = np.full(4, 100.0)
    expiry = np.full(4, n_opt - 1, dtype=np.int64)
    ent = np.zeros(n_opt, dtype=bool)
    ext = np.zeros(n_opt, dtype=bool)
    ent[::10] = True
    ext[5::10] = True
    day_end = np.array([n_opt // 2 - 1, n_opt - 1], dtype=np.int64)

    def run_opt():
        return _rust.options_simulate(prem, signs, qty, mult, expiry, ent, ext, day_end, 100000.0, 0.75, 0.001, 0)

    run_opt()
    t_opt = _bench(run_opt, 10, warm=3)

    print("=== KolibriBT kernel benchmark (synthetic timing data) ===")
    print(f"rules 4M bars (fast bitset): {t_rules:.2f} ms")
    print(f"metrics 4M: daily_returns {t_daily:.2f} ms | sharpe {t_sharpe:.2f} ms")
    print(f"indicators 2M: diff {t_diff:.2f} ms | clip {t_clip:.2f} ms")
    print(f"tick 1M: microprice {t_mp:.2f} ms | obi {t_obi:.2f} ms | spread {t_spread:.2f} ms")
    print(f"options 100k x 4-leg dense simulator: {t_opt:.2f} ms")


if __name__ == "__main__":
    main()
