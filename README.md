<div id="top">

<div align="center">
  <img src="assets/banner.png" alt="KolibriBT — event-sparse Rust-first backtesting engine" width="100%">
</div>

# KolibriBT

**A tiny, event-sparse, Rust-first backtesting engine for bars, tick/L2 orderflow and options.**

Built to sweep **10,000 parameter sets over 4,000,000 one-second bars** with a native Rust core and a thin Python research API.

> Kolibri (Turkish: *hummingbird*) — fast, small, hovers in place.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Rust](https://img.shields.io/badge/Rust-2021-000000?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)
[![CI](https://github.com/666-Quant/kolibribt/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/666-Quant/kolibribt/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/kolibribt?style=flat-square&color=4fb3a5)](https://pypi.org/project/kolibribt/)
[![License](https://img.shields.io/badge/License-MIT-4fb3a5?style=flat-square)](LICENSE)

**Current version:** 0.17.0 — the Rust core is the only execution backend. The legacy numba JIT backend and dependency were removed; the pure-Python reference simulator remains for parity tests.

</div>

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Semantics](#semantics)
- [Strategy and research API](#strategy-and-research-api)
- [Tick, L2 orderflow and options](#tick-l2-orderflow-and-options)
- [Rust core](#rust-core)
- [Benchmarks](#benchmarks)
- [Project structure](#project-structure)
- [Testing and CI](#testing-and-ci)
- [Status and roadmap](#status-and-roadmap)
- [Documentation and examples](#documentation-and-examples)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

KolibriBT is an event-sparse backtesting engine for bar, tick/L2 orderflow and options strategies. It is built for rapid parameter sweeps on one-second futures data, with a Nautilus-like execution model and a Python API for research, reporting and validation.

**Why KolibriBT?**

The native Rust core runs the same semantics across bar, tick/L2 and options engines, while Python stays a thin API and reporting layer. The core features include:

- **Fast sweeps:** batch threshold sweeps over millions of bars with a Rust thread pool.
- **SIMD kernels:** runtime-dispatched AVX2 paths for rule comparisons/arithmetic, metrics, indicators, tick features and dense options marks (scalar fallback on non-AVX2 CPUs).
- **Zero-copy IO:** streaming Rust CSV/Parquet/Feather readers expose Rust-owned column buffers directly as NumPy views, avoiding intermediate packed buffers and Python copies; column projection pushdown skips unrequested Parquet/Feather columns and CSV fields.
- **Rust orchestration:** multi-symbol portfolios, single/multi-symbol generic sweeps, random sweeps and parallel walk-forward optimisation run their outer symbol/window/combo loops in Rust, with cached static rule bitsets and zero-copy result arrays.
- **Rust trading-day grouping:** CME/Chicago DST-aware day buckets from epoch-ns timestamps without pandas on the default path (parity-tested against pandas).
- **Rust-only engine:** bar, tick/L2, options, indicators, rules, metrics, validation and IO share one C ABI library.
- **Parity checks:** the pure-Python reference simulator, independent NumPy/Black-Scholes checks and golden Strategy snapshots gate core changes.
- **Research API:** fluent Strategy builder, Result, SweepResult, walk-forward and multi-symbol portfolios.
- **Orderflow and options:** L2 depth features, depth-sweep fills, Black-Scholes greeks and multi-leg structures.
- **Self-contained tooling:** pure-Rust CLI, HTML tearsheets, Rust CSV/Parquet/Feather IO and optional matplotlib plots.

---

## Features

| Component | Details |
| --- | --- |
| **Execution core** | <ul><li>Single Rust C ABI core for bars, tick/L2 orderflow and options</li><li>No numba or Python JIT fallback</li></ul> |
| **Bar engine** | <ul><li>Event-sparse Nautilus-like TP/SL simulation</li><li>Advanced kernel with trailing stop, breakeven, time exit, partial take-profit, limit/stop entries and sizing modes</li></ul> |
| **Orderflow** | <ul><li>Tick, quote and L2 depth features (microprice, OBI, OFI, trade imbalance, depth VWAP)</li><li>Depth-sweep simulation with latency, slippage and per-contract fees</li></ul> |
| **Options** | <ul><li>Black-Scholes price, greeks and bracketed Newton implied volatility</li><li>CME/OCC symbol parsing, `OptionChain`, polynomial smile + multi-expiry total-variance vol surface (Black-76 via `dividend=rate`)</li><li>Multi-leg structures and cash-settled options backtester</li></ul> |
| **Strategy API** | <ul><li>Fluent Strategy builder, Result, SweepResult and WalkForwardResult</li><li>Parallel sweep, random sweep, walk-forward and multi-symbol portfolios</li></ul> |
| **Validation** | <ul><li>Monte Carlo, Expected Max Sharpe, Deflated Sharpe and PBO/CSCV</li><li>Rust-backed metrics and technical indicator libraries</li></ul> |
| **Data and IO** | <ul><li>Rust CSV, Parquet, Feather, native Sierra `.scid` bar + raw tick-event and `.depth` L2 snapshot readers</li><li>CME-style trading-day inference from timestamps + US market holiday helpers</li></ul> |
| **Reporting** | <ul><li>Dependency-free HTML tearsheet with inline SVG</li><li>Optional matplotlib plots and parquet export</li></ul> |
| **Tooling** | <ul><li>Standalone `kolibri_rs` CLI with `bench`, `run` and `sweep`</li><li>Rust-native parallel walk-forward &amp; multi-symbol portfolio loops</li><li>GitHub Actions CI for Linux, macOS and Windows</li></ul> |

---

## Installation

### Requirements

- Python **>= 3.10**
- NumPy (installed automatically)
- Optional: `pandas` for DataFrame helpers, `matplotlib` for plots, `pyarrow` for parquet export
- Building from source only: Rust toolchain (stable) and Cargo

### From PyPI

```bash
pip install kolibribt
```

Platform wheels bundle the native Rust core; no Rust toolchain is needed.
Optional extras:

```bash
pip install "kolibribt[pandas]"   # DataFrame helpers
pip install "kolibribt[plot]"     # matplotlib + pandas
pip install pyarrow               # parquet export
```

### From source (0.14.0)

```bash
git clone https://github.com/666-Quant/kolibribt.git
cd kolibribt

bash rust/build.sh
python -m pip install -e ".[pandas]"
```

`rust/build.sh` runs `cargo build --release` and copies the C ABI library into `kolibribt/_native/`.
The native library is mandatory; if it is missing, KolibriBT raises an error asking you to run
`bash rust/build.sh` (there is no Python fallback backend).

### PyPI status

The next release target is **0.17.0** with Linux, Windows and macOS wheels plus an sdist (PyPI trusted-publisher setup is still required for PyPI publication; see `docs/publishing.md`).
Release publishing uses PyPI Trusted Publishing and is documented in
[`docs/publishing.md`](docs/publishing.md).

---

## Quickstart

```python
import kolibribt as kbt

strategy = (
    kbt.Strategy.create("microprice")
    .long_entry("microprice_dev > thr")
    .short_entry("microprice_dev < -thr")
    .long_exit("microprice_dev < 0.0")
    .short_exit("microprice_dev > 0.0")
    .params(thr=[0.5, 1.0, 1.5])
    .stop_loss(ticks=20, tick_size=0.25)
    .take_profit(ticks=40, tick_size=0.25)
    .fees(frac=0.00002)
    .slippage(frac=0.00001)
)

res = strategy.run(data, params={"thr": 1.0}, day_end=day_end)
print(res.stats())
print(res.equity())          # pandas Series, or NumPy array when pandas is unavailable
res.to_html("tearsheet.html")

sweep = strategy.sweep(data, day_end=day_end, workers=4)
print(sweep.best("net_sharpe").params)
print(sweep.heatmap("thr", "rr", metric="net_sharpe"))

wf = strategy.walk_forward(data, day_end=day_end, train_days=20, test_days=5)
print(wf.summary())
```

`data` is a dict of 1-D NumPy arrays (`open`, `high`, `low`, `close` plus feature columns) or a pandas DataFrame. If `day_end` is omitted and the frame has `ts_event` (epoch ns), CME-style trading days are inferred (requires pandas).

### Low-level fast path

```python
import numpy as np
import kolibribt as kbt

blocks = kbt.prepare_blocks(h, l)
xl = kbt.scan_lt(f, 0.0)
xs = kbt.scan_gt(f, 0.0)

out = kbt.simulate_fast(
    open_=o, high=h, low=l, close=c,
    long_entry=f > thr, long_exit=f < 0.0,
    short_entry=f < -thr, short_exit=f > 0.0,
    day_end=day_end, blocks=blocks,
    contracts=1, sl_stop=0.0005, tp_stop=0.001,
    fees_frac=0.00002, slip_frac=0.00001, init_cash=100_000.0,
)

results = kbt.sweep_thresholds(
    f.astype(np.float32), np.linspace(1.5, 3.5, 10_000),
    exit_long_bars=xl, exit_short_bars=xs,
    open_=o, high=h, low=l, close=c, day_end=day_end, blocks=blocks,
    contracts=1, sl_stop=0.0005, tp_stop=0.001,
    fees_frac=0.00002, slip_frac=0.00001, init_cash=100_000.0,
    workers=4,
)
```

For `float32` features the threshold is rounded to `float32` before comparison. The threshold sweep runs inside the Rust thread pool (`sweep_thresholds(..., workers=N)`); general `Strategy.sweep` uses a Python `ThreadPoolExecutor` around Rust runs, with the threshold template routed through the batch sweep.

Low-level primitives exported by the package include `scan_gt`, `scan_lt`, `scan_symmetric`, `prepare_signals_fast`, `prepare_blocks`, `simulate_fast_bits`, `to_bits`, `bits_from_indices`, `bitsets_symmetric` and `run_threshold`. The dense index scans (`scan_*`, `prepare_signals_fast`) use two-pass exact-allocation AVX2 Rust kernels with NumPy fallbacks; `_rust.scan_symmetric`, bitset packers and the batch sweep kernels are Rust/AVX2-backed as well.

---

## Semantics

Nautilus-like execution, identical to the pure-Python reference simulator in `kolibribt/sim.py` (originally cross-checked against the orderflow vectorbt order-function reference):

1. Signals are evaluated at bar close and filled at the **next bar's open** (long entry `open*(1+slip)`, short entry `open*(1-slip)`).
2. TP/SL protection is active from the entry bar's open. Stop-market is gap-aware and pays slippage; take-profit is a gap-aware limit order with no slippage. If both stop and target are touched in one bar, the **stop is assumed first** (conservative).
3. Exit signals fill at the next open. On a protection-exit bar signals are not evaluated; on a signal-exit bar the same close is evaluated again (a new entry may be armed for the next open); a same-bar entry + protection exit re-evaluates the close.
4. An open position at the last bar is closed at the last close (exit fee only), matching the reference closing trade record.
5. Fees are `abs(size) * price * fee_frac` per fill.
6. Drawdown statistics are computed over the in-market equity samples: peak starts at `init_cash` at bar -1; a barrier-exit bar contributes a sample of post-trade cash; signal exits at the open contribute no sample; duration is the longest `bar - peak_bar` underwater span (extended to `n_bars` when the last sample is still underwater).

---

## Strategy and research API

```python
import kolibribt as kbt

strategy = (
    kbt.Strategy.create("microprice")
    .long_entry("microprice_dev > thr")
    .short_entry("microprice_dev < -thr")
    .long_exit("microprice_dev < 0.0")
    .short_exit("microprice_dev > 0.0")
    .params(thr=[0.5, 1.0, 1.5])
    .stop_loss(ticks=20, tick_size=0.25)
    .take_profit(ticks=40, tick_size=0.25)
    .fees(frac=0.00002)
    .slippage(frac=0.00001)
)

res = strategy.run(data, params={"thr": 1.0}, day_end=day_end)
res.stats()            # sharpe, sortino, calmar, PF, DD, win_rate, ...
res.equity()           # pandas Series (or NumPy array)
res.trades()           # DataFrame/list of closed trades
res.to_html("tearsheet.html")
res.export("out")      # stats.json, equity/trades parquet (pandas + pyarrow), tearsheet.html

sweep = strategy.sweep(data, day_end=day_end, workers=4)
sweep.best("net_sharpe")
sweep.to_dataframe()
sweep.heatmap("thr", "rr", metric="net_sharpe")
sweep.robustness()
sweep.top_configs(by="plateau")
sweep.validation_report()       # PBO (CSCV) + DSR

wf = strategy.walk_forward(data, day_end=day_end, train_days=20, test_days=5)
wf.summary()                    # positive_frac, combined_return_pct

mc = kbt.validation.monte_carlo(res.day_eq, n_paths=1000)
kbt.validation.deflated_sharpe_ratio(res.returns(), n_trials=10, var_sr=0.01)
kbt.validation.pbo_cscv(returns_matrix, n_splits=10)

kbt.from_signals(
    open_=o, high=h, low=l, close=c,
    long_entry=le, long_exit=lx, short_entry=se, short_exit=sx,
    day_end=day_end, sl_stop=0.0005, tp_stop=0.001,
)
```

Included modules:

- **Rule DSL (`kolibribt.rules`)** — safe parser/validator/evaluator in Rust: comparisons, boolean ops, arithmetic, `if/else`, and indicators/rolling functions (`rolling_mean/std/min/max`, `ema`, `wma`, `rsi`, `atr`, `vwap`, `zscore`, `bb_upper/lower`, `cross_above/below`, `shift`, `diff`, ...).
- **Indicators (`kolibribt.indicators`)** — native Rust implementations plus `sma`, `wma`, `true_range`, `bollinger_bands`.
- **Strategy API (`kolibribt.strategy`)** — fluent builder, `Result`/`SweepResult`/`WalkForwardResult`, `from_signals`, parallel `sweep`, `random_sweep`, rolling/anchored `walk_forward`, tick/pct/fraction stops and targets, fee/slippage fractions, price multiplier, arbitrary feature columns, trailing stop, breakeven, time exit, partial take-profit, limit/stop entries and `fixed`/`risk`/`notional`/`leverage` sizing.
- **Trade log** — entry/exit bar indices, prices, side, exit reason (`stop`, `take_profit`, `signal`, `time`, `end_of_data`), bars held and PnL.
- **Multi-symbol** — `strategy.run({"MNQ": df1, "MES": df2}, day_end=...)` and `sweep`/`random_sweep` across symbols with equal or custom weights.
- **Metrics (`kolibribt.metrics`)** — Sharpe, Sortino, Calmar, max drawdown and duration, CAGR, profit factor, win rate, expectancy, trades/month, monthly returns table, distribution stats (skew/kurtosis, VaR95/CVaR95), alpha/beta; `None` for undefined statistics.
- **Validation (`kolibribt.validation`)** — circular block-bootstrap Monte Carlo, Expected Max Sharpe / Deflated Sharpe Ratio, PBO via CSCV (optional purge/embargo), walk-forward split helper.
- **IO (`kolibribt.io`)** — Rust CSV/Parquet/Feather loaders, bar-frame normalization, CME-style trading-day inference from `ts_event` in a timezone.
- **Reports/plots (`kolibribt.report`, `kolibribt.plotting`)** — dependency-free HTML tearsheet with inline SVG equity/drawdown and monthly table; optional matplotlib helpers (`pip install "kolibribt[plot]"`).

---

## Tick, L2 orderflow and options

KolibriBT handles tick/quote data, L2 depth snapshots and multi-leg options, with native Rust kernels and the same `Result` API (`stats()`, `trades()`, `equity()`, `export()`).

```python
import kolibribt as kbt

# L2 orderflow features (top-of-book or depth-level arrays)
f = kbt.l2_features(
    bid_px, bid_sz, ask_px, ask_sz, tick_size=0.25,
    trade_size=trade_sz, trade_side=trade_side, window=100,
)
# f["microprice_dev"], f["ofi"], f["obi"], f["depth_imbalance"], f["trade_imbalance"], ...

# tick/quote backtest: signals fill at i + 1 + latency_events
res_tick = kbt.simulate_ticks(
    bid, ask, long_entry, long_exit, short_entry, short_exit,
    tick_size=0.25, stop_ticks=16, target_ticks=32, slippage_ticks=1,
    fee_per_side_usd=0.94, multiplier=2.0, day_end=day_end,
)

# L2 backtest: market orders sweep displayed bid/ask levels (VWAP impact)
res_l2 = kbt.simulate_l2(
    bid_px, bid_sz, ask_px, ask_sz,
    long_entry, long_exit, short_entry, short_exit,
    contracts=2.0, fee_per_side_usd=0.94, multiplier=2.0, day_end=day_end,
)

# options: Black-Scholes price/greeks/IV + structures + multi-leg backtest
price = kbt.bs_price(100, 100, 1.0, 0.03, 0.22, "call", 0.01)
iv = kbt.implied_volatility(price, 100, 100, 1.0, 0.03, "call", 0.01)
legs = kbt.iron_condor(85, 95, 105, 115, expiry_idx=59, vol=0.22)
res_opt = kbt.simulate_options(
    legs, spot, entry_signal, exit_signal,
    rate=0.03, default_vol=0.22, periods_per_year=252,
    fee_per_contract=0.75, slippage_frac=0.001, day_end=day_end,
)
```

Data helpers: `ticks_from_dataframe`, `l2_from_dataframe`, `load_ticks`, `load_l2` (per-level `bid_px_0/bid_sz_0/...` or top-of-book Parquet/CSV).

See [`docs/tick_l2.md`](docs/tick_l2.md), [`docs/options.md`](docs/options.md), [`examples/06_ticks_l2.py`](examples/06_ticks_l2.py) and [`examples/07_options.py`](examples/07_options.py).

---

## Rust core

The compute path lives in `rust/` as a C ABI library (`cdylib` + `rlib`), loaded by Python through `ctypes`. There is no PyO3; Rust dependencies are `libm`, `serde_json`, `arrow-array`, `arrow-schema`, `arrow-ipc` and `parquet`.

| Module | Contents |
| --- | --- |
| `rust/src/lib.rs` | C ABI, bar bitset simulator, AVX2/scalar symmetric scans, parallel threshold sweep, advanced bar kernel |
| `rust/src/tick.rs` | microprice, spread, OBI, depth imbalance, OFI, trade-flow imbalance, trade delta, depth VWAP, tick/quote & L2 depth-sweep simulators |
| `rust/src/options.rs` | Black-Scholes price/greeks, bracketed Newton implied volatility, multi-leg options backtester |
| `rust/src/strategy.rs` | single-symbol Strategy runner: rule strings → bitsets → advanced kernel (C ABI, Rust-managed result buffers) |
| `rust/src/rules.rs` | safe rule DSL parser/validator/evaluator (float64 arrays, functions/indicators, bitset output) |
| `rust/src/indicators.rs` | shift/diff/change, rolling mean/std/min/max, zscore, ema/wma/rsi, true range/ATR, VWAP, Bollinger, cross, clip |
| `rust/src/metrics.rs` | daily returns, Sharpe/Sortino/Calmar, drawdown/duration, profit factor, trade & distribution stats, alpha/beta |
| `rust/src/validation.rs` | expected max Sharpe, Deflated Sharpe, PBO/CSCV, block-bootstrap Monte Carlo |
| `rust/src/io_csv.rs`, `io_parquet.rs`, `io_bin.rs` | pure-Rust CSV/Parquet readers and binary table format |
| `rust/src/bin/kolibri_rs.rs` | pure-Rust CLI: `bench`, `run <csv> <spec.json> [out.json]`, `sweep <csv> <spec.json> [out.json]` |

Build and verify:

```bash
bash rust/build.sh
cargo test --release --manifest-path rust/Cargo.toml
cargo run --release --manifest-path rust/Cargo.toml --bin kolibri_rs -- bench
python -m pytest tests -q --no-header
```

The legacy numba JIT backend and dependency were removed in **0.13**. The pure-Python reference simulator in `kolibribt/sim.py` remains for parity tests; it is not a runtime backend. `KOLIBRIBT_BACKEND` accepts `auto` or `rust`; both require the native library.

---

## Benchmarks

Environment: Intel i7-5500U (2 cores / 4 threads), Linux, Python 3.13, native Rust core. Workload: 4,000,000 one-second bars (70 trading days), AR(1) order-flow feature, 10,000 thresholds (avg ~270 trades/config). Synthetic data is used for timing only.

| engine | time | ms/config |
| --- | --- | --- |
| **Rust core (AVX2 scans + Rust thread pool)** | **14.0 s** | **1.40** |
| Rust core, 1 thread | 28.5 s | 2.85 |

Tick/L2/options, Rust-only (0.13, synthetic timing data):

| workload | Rust via Python API | Pure Rust CLI (`kolibri_rs`) |
| --- | ---: | ---: |
| 1M tick features | ~49 ms | ~65 ms |
| 1M tick quote simulation | ~23 ms | ~21 ms |
| 200k × 10 L2 features | ~42 ms | ~11 ms |
| 200k × 10 L2 simulation | ~4.8 ms | ~4.7 ms |
| 1M Black-Scholes prices | ~592 ms | **~109 ms** |
| 1M greeks sets | ~549 ms | **~156 ms** |
| 100k implied volatilities | ~112 ms | **~70 ms** |
| 100k bars × 4-leg iron condor backtest | **~53 ms** | **~2 ms** |

Reproduce:

```bash
bash rust/build.sh
python benchmarks/bench_sweep.py 200 4
python benchmarks/bench_tick_l2.py
python benchmarks/bench_options.py
python benchmarks/bench_kernels.py
cargo run --release --manifest-path rust/Cargo.toml --bin kolibri_rs -- bench
```

See [`docs/benchmarks.md`](docs/benchmarks.md) for the full matrix and benchmark notes. Historical comparison figures from older revisions (for example vectorbt's `Portfolio.from_order_func` at ~720 ms per million bars per config) were measured on different workloads and are not re-run here.

Kernel/IO improvements (same Debian machine, 0.13.1 → current dev build; synthetic timing data):

| workload | before | after | speedup / delta |
| --- | ---: | ---: | ---: |
| rules: 4M bars `(dev > thr) & (d > 0)` bitset | 77.1 ms | 7.1 ms | **~10.8× faster** |
| metrics: 4M daily returns | 11.2 ms | 8.3 ms | ~1.35× faster |
| indicators: 2M `diff(x, 1)` | 8.1 ms | 4.5 ms | ~1.8× faster |
| tick: 1M `microprice` | 3.54 ms | 3.28 ms | ~1.08× faster |
| CSV 1M×6 load (streaming + zero-copy): peak RSS / time | 235 MB / 0.81 s | 78 MB / 0.74 s | **−67% RSS** |
| Parquet 1M×6 load (streaming + zero-copy): peak RSS / time | 176 MB / 0.14 s | 84 MB / 0.06 s | **−52% RSS, ~2.4× faster** |
| walk-forward 500k bars, 20 combos, 7 windows, 4 workers | 0.49 s (Python outer loop) | 0.31 s (Rust outer loop) | ~1.6× faster |

Reproduce kernel timings:

```bash
python benchmarks/bench_kernels.py
```

The multi-symbol/walk-forward native paths are parity-tested against the Python orchestration loop in `tests/test_perf_kernels.py`.

Second optimisation pass (measured against commit `75665ba`, same Debian machine):

| workload | before | after | speedup |
| --- | ---: | ---: | ---: |
| options `bs_price` 1M points with mixed `call`/`put` array right | 412 ms | 51 ms | **~8.1× faster** |
| `prepare_blocks` 4M bars | 76.2 ms | 10.4 ms | **~7.3× faster** |
| `metrics.stats()` per call | 304 µs | 58 µs | **~5.2× faster** |
| dense threshold sweep 100 configs × 1M bars | 828 ms | 597 ms | **~1.39× faster** |
| generic grid sweep 36 combos × 200k bars | 56.9 ms | 43.7 ms | ~1.30× faster |
| options model-priced backtest 100k bars × 4 legs | 27.6 ms | 19.2 ms | ~1.44× faster |
| walk-forward 20 combos × 200k bars | 89.4 ms | 76.8 ms | ~1.16× faster |

This pass adds: Rust right-mask decoding for fixed-width string arrays, Rust
`prepare_blocks`, a fused metrics bundle, generic sweep/random-sweep Rust worker
pool with static rule bitset caching, zero-copy Rust result/sweep arrays,
zero-copy Arrow single-batch Parquet/Feather columns, byte-streaming CSV parsing,
in-place rule arithmetic (Cow column views), Rust Chicago trading-day grouping
(DST/roll-hour parity with pandas), and smaller dense-sweep allocations/copies.
An OFI AVX2 variant was benchmarked but reverted after it measured slower than
the scalar parallel kernel.

Third pass (measured against commit `b0e368f`, same machine):

| workload | before | after | speedup |
| --- | ---: | ---: | ---: |
| multi-symbol sweep (3 symbols × 12 combos × 150k bars) | 76.4 ms | 58.8 ms | ~1.30× |
| options model-priced backtest (200k bars × 4 legs) | 62.4 ms | 36.1 ms | **~1.73× faster** |
| `Result.trades()` on 150k-trade log (pandas DataFrame) | 855 ms | 315 ms | **~2.71× faster** |
| `bits_from_indices` 2M sparse bitset | 3.58 ms | 1.39 ms | **~2.58× faster** |

This pass moves multi-symbol `sweep`/`random_sweep` combo loops into Rust
(`kbt_multi_sweep_run`, parallel combo pool, cached contexts/blocks/static rule
bitsets, zero-copy results), removes dead/duplicate premium copies in
`simulate_options`, vectorises `Result.trades()` into a columnar pandas frame,
and moves boolean-mask bitset packing/indexing into Rust (AVX2 pack, scalar
fallback).

Fourth pass (measured against commit `7cdca9d`, same machine; synthetic timing data):

| workload | before | after | speedup |
| --- | ---: | ---: | ---: |
| L2 feature bundle (200k × 5 levels + trades) | 28.8 ms | 24.1 ms | ~1.19× |
| Parquet load projection (100k × 32 cols → 5 cols) | 25.9 ms | 4.9 ms | **~5.3× faster** |
| CSV load projection (100k × 32 cols → 5 cols) | 261.3 ms | 131.4 ms | **~1.99× faster** |
| Feather projected read (100k × 32 cols → 5 cols) | 20.6 ms | 9.4 ms | **~2.20× faster** |
| options explicit-premiums backtest (200k × 4 legs) | 5.78 ms | 5.16 ms | ~1.12× |
| `TickResult.trades()` 100k trades with timestamps (pandas) | 530.4 ms | 26.4 ms | **~20.1× faster** |
| `TickResult.trades()` 100k trades (list of dicts) | 296.8 ms | 199.9 ms | ~1.48× |
| `Result.trades()` 150k trades (list of dicts) | 271.4 ms | 214.0 ms | ~1.27× |
| `monthly_returns` 50k daily points | 11.7 ms | 5.5 ms | **~2.13× faster** |
| `drawdowns_table` 50k daily points | 23.9 ms | 0.89 ms | **~26.9× faster** |
| `scan_symmetric` 4M bars | 17.2 ms | 12.0 ms | ~1.43× |
| `prepare_signals_fast` 4M bars | 11.6 ms | 4.8 ms | **~2.39× faster** |
| `bitsets_symmetric` 4M bars × 8 thresholds | 31.6 ms | 9.0 ms | **~3.51× faster** |
| boolean-array Strategy run 1M bars | 9.0 ms | 7.6 ms | ~1.19× |
| `from_signals` 1M bars | 8.5 ms | 7.0 ms | ~1.22× |
| `SweepResult.validation_report` 200 configs | 9.2 ms | 4.4 ms | **~2.09× faster** |

This pass moves the remaining hot loops into Rust: single-call `kbt_l2_features`,
Parquet/Feather/CSV column-projection pushdown (`kbt_io_open_proj`), explicit
option-premium preparation/settlement and expiry payoff (`kbt_options_prepare_premiums`,
`kbt_options_expiry_payoff`), lazy columnar options/tick trade tables, Rust
monthly-return aggregation and drawdown-episode extraction, Rust per-trial
Sharpes for sweep validation, and AVX2 two-pass dense index scans + boolean
signal bitset preparation with exact-size output allocation.

Fifth pass (measured against commit `a2e3f49`, same machine; synthetic timing data):

| workload | before | after | speedup |
| --- | ---: | ---: | ---: |
| CSV projected load (100k × 32 cols → 5 cols) | 128.6 ms | 52.3 ms | **~2.46× faster** |
| L2 feature bundle (200k × 5 levels + trades) | 21.2 ms | 9.8 ms | **~2.16× faster** |
| `SweepResult.to_records()` cold stats (300 combos) | 18.5 ms | 11.2 ms | **~1.66× faster** |
| `SweepResult.robustness()` cold stats (300 combos) | 22.1 ms | 15.2 ms | **~1.46× faster** |
| `SweepResult.validation_report()` cold stats (300 combos) | 23.4 ms | 12.4 ms | **~1.89× faster** |
| `SweepResult.validation_report()` warm (300 combos) | 6.4 ms | 2.3 ms | **~2.84× faster** |
| options model-priced / explicit (200k × 4 legs) | 32.6 / 5.2 ms | 34.9 / 5.5 ms | ~unchanged (compute/wrapper floor) |

This pass adds a parallel CSV chunk parser that selects requested fields while
splitting lines (`BufReader` per chunk + ordered merge), splits the fused L2
feature kernel so the row-feature loop optimizes independently, uses a single
contiguous output slab for L2 features, adds Rust batch sweep metrics and
daily-return matrices (`kbt_metric_stats_batch`,
`kbt_metric_daily_returns_matrix`), allocates the exact output size in
`kbt_option_simulate`/`OptionResult` for sparse trade logs, sizes multi-batch
Feather accumulation from actual row counts, and trims a redundant NumPy copy
in `io.to_frame`. Options BS pricing remains compute-bound; the small explicit
path is dominated by premium preparation + simulation at the ~5 ms level.

Sixth pass (measured against commit `6924f15`, same machine; synthetic timing data):

| workload | before | after | speedup |
| --- | ---: | ---: | ---: |
| options model pricing, 1 leg × 200k events | 16.9 ms | 8.8 ms | **~1.92× faster** |
| options model-priced backtest, 1 leg × 200k events | 19.1 ms | 11.2 ms | **~1.71× faster** |
| options model-priced 4 legs / explicit 4 legs (200k) | 30.9 / 4.94 ms | 30.5 / 4.97 ms | ~unchanged (4 cores / floor) |
| `Result.trades()` 150k trades (list of dicts) | 222.2 ms | 167.8 ms | **~1.32× faster** |
| `TickResult.trades()` 100k trades (list of dicts) | 194.6 ms | 146.4 ms | **~1.33× faster** |
| `tearsheet_html` with 150k-trade strategy | 39.1 ms | 1.00 ms | **~39× faster** |
| SVG equity polyline, 5k daily points | 5.28 ms | 1.63 ms | **~3.23× faster** |

This pass adds `rust/src/report.rs` (`kbt_report_svg_polyline` /
`kbt_report_free`) and native SVG path in `report.py`, a trade-preview path
that renders the first 50 tearsheet rows without building a full DataFrame,
fixed-schema literal dict row builders for list trade output, and adaptive
options model pricing: one-leg-per-thread when legs already saturate the cores,
otherwise split each leg over event chunks with shared `t`/`exp` factors
(1-leg model paths ~1.7–1.9× faster; 4-leg runs remain at the same floor).
An on-demand raw-premium simulation path was benchmarked and dropped because
it was slower than the prepared leg-major matrix; options explicit paths stay
at the prepared Rust implementation.

---

## Project structure

```text
kolibribt/
├── .github/workflows/        CI and release workflows
├── benchmarks/               sweep, tick/L2, options and parity benchmarks
├── docs/                     mkdocs documentation site sources
├── examples/                 quickstart, sweep, validation, report, advanced, ticks/L2, options
├── kolibribt/                Python API layer
│   ├── _fast.py              Rust bitset / threshold / sweep wrappers
│   ├── _rust.py              ctypes C ABI binding
│   ├── strategy.py           Strategy, Result, SweepResult, WalkForwardResult
│   ├── sim.py                pure-Python reference simulator (parity only)
│   ├── indicators.py         Rust indicator dispatch
│   ├── rules.py              Rust rule DSL compiler
│   ├── metrics.py            Rust metrics dispatch
│   ├── validation.py         Rust validation dispatch
│   └── _rust.py              ctypes ABI: kernels, zero-copy IO handles, walk-forward/multi
│   ├── tick.py               tick/L2 orderflow features and simulators
│   ├── options.py            Black-Scholes, greeks, IV and multi-leg options
│   ├── io.py                 Rust CSV/Parquet/Feather readers
│   ├── report.py             HTML tearsheet
│   └── plotting.py           optional matplotlib plots
├── rust/                     native Rust core (C ABI + kolibri_rs CLI)
├── tests/                    84 pytest tests (Rust-only + parity/golden checks)
├── pyproject.toml            package metadata, extras, version 0.13.1
├── mkdocs.yml                docs site configuration
└── CHANGELOG.md              release history
```

---

## Testing and CI

```bash
# Python tests (Rust core must be built first)
python -m pytest tests -q --no-header

# Rust tests
cargo test --release --manifest-path rust/Cargo.toml
```

The suite contains 98 pytest tests locally (100 with optional real-data env; 3 external-file tests skip without env) covering API, parity/reference checks, rules, metrics/validation, tick/L2, options/chains/vol surfaces, continuous contract stitching, CME product half-day calendar, financing/margin accounting overlay, CSV error parity, zero-copy multi-batch Arrow chunks, Rust tick/options parity, IO projection/parallel CSV, native Sierra `.scid`/ticks/`.depth`, report rendering, multi-symbol calendar alignment/rebalancing cost/walk-forward, randomized property tests and golden Strategy/sweep snapshots. Optional real-data tests run when `KOLIBRIBT_REAL_SCID` / `KOLIBRIBT_REAL_CME_*` point to matching local files (see `docs/real_data_validation.md`). GitHub Actions (`.github/workflows/ci.yml`) runs the Rust build, Rust tests, pytest and wheel/sdist build on Linux, macOS and Windows with Python 3.10–3.13.

---

## Status and roadmap

- [x] Rust-only compute core for bar, tick/L2, options, indicators, rules, metrics, validation, IO and strategy
- [x] pure-Python reference simulator + independent parity and golden Strategy/sweep tests
- [x] Strategy / Result / SweepResult / WalkForwardResult fluent API, `from_signals`
- [x] parallel sweep, random sweep, walk-forward, multi-symbol portfolios (union-calendar alignment)
- [x] validation: Monte Carlo, Deflated Sharpe, PBO/CSCV
- [x] tick/quote + L2 depth orderflow features and backtesters
- [x] Black-Scholes price/greeks/implied vol + multi-leg options backtester
- [x] Rust CSV/Parquet/Feather IO and binary table transport
- [x] Native Sierra `.scid` bar + raw tick-event loader and `.depth` L2 snapshot loader (`kbt.io.load_scid` / `load_scid_ticks` / `load_depth`)
- [x] Continuous contract stitching/back-adjustment, CME product half-day calendar, financing/borrow/margin accounting overlay
- [x] Zero-copy multi-batch Arrow chunk loader (`kbt.io.load_arrow_chunks`) + CSV structural fail-closed parity
- [x] Option chain parsing/lookup, Lee-Ready trade side, polynomial vol smile + multi-expiry surface calibration, multi-symbol rebalance cost
- [x] Real CME Globex ESZ5 L2 + options validation (`docs/real_data_validation.md`)
- [x] HTML tearsheet (SVG), optional matplotlib plotting
- [x] 98+ pytest tests + Rust unit tests; GitHub Actions CI, quality gate and release workflow
- [x] 0.14.0 wheel/sdist build, clean-venv wheel smoke tests, mkdocs docs site
- [ ] PyPI 0.17.0 publication (trusted publisher setup) and GitHub Release assets
- [x] version-sync test across package, Rust crate, lockfile and changelog
- [x] real-SCID + CME real-data harnesses, property/fuzz tests, clippy/fmt/coverage CI quality gate
- [x] documented limitations/assumptions (`LIMITATIONS.md`)
- [ ] order-book queue-position / MBO replay (out of scope)
- [ ] American-exercise / discrete dividends (out of scope)

---

## Documentation and examples

- Documentation site: <https://666-Quant.github.io/kolibribt/>
- API overview: [`docs/api.md`](docs/api.md)
- Quickstart: [`docs/quickstart.md`](docs/quickstart.md)
- Rule expressions: [`docs/rules.md`](docs/rules.md)
- Tick and L2 orderflow: [`docs/tick_l2.md`](docs/tick_l2.md)
- Options: [`docs/options.md`](docs/options.md)
- Rust core: [`docs/rust-core.md`](docs/rust-core.md)
- Benchmarks: [`docs/benchmarks.md`](docs/benchmarks.md)
- Limitations and assumptions: [`LIMITATIONS.md`](LIMITATIONS.md)
- Changelog: [`CHANGELOG.md`](CHANGELOG.md)
- Examples: [`examples/01_quickstart.py`](examples/01_quickstart.py) through [`examples/07_options.py`](examples/07_options.py)
- Banner and icon: [`assets/banner.png`](assets/banner.png), [`assets/icon.png`](assets/icon.png), [`assets/social-preview.png`](assets/social-preview.png)

---

## Contributing

Contributions are welcome. Open an issue or pull request at <https://github.com/666-Quant/kolibribt>.

1. Fork the repository and create a branch.
2. Build the Rust core with `bash rust/build.sh`.
3. Add or update tests under `tests/` (and Rust unit tests under `rust/`).
4. Run `python -m pytest tests -q --no-header` and `cargo test --release --manifest-path rust/Cargo.toml`.
5. Describe the change, the motivation and the verification commands in the pull request.

---

## License

MIT — see [`LICENSE`](LICENSE).

---

## Acknowledgments

- README scaffold generated with [readme-ai](https://github.com/eli64s/readme-ai) and edited for 0.13.1 accuracy.
- Built with Rust, NumPy, pandas and the Rust `arrow-rs` / `parquet` crates.

<div align="right">

[![Back to top](https://img.shields.io/badge/-BACK_TO_TOP-151515?style=flat-square)](#top)

</div>
