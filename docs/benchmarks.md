# Benchmarks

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

See [`docs/benchmarks.md`](https://github.com/666-Quant/kolibribt/blob/main/docs/benchmarks.md) for the full matrix and benchmark notes. Historical comparison figures from older revisions (for example vectorbt's `Portfolio.from_order_func` at ~720 ms per million bars per config) were measured on different workloads and are not re-run here.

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


## Real-data comparison vs vectorbt (2026-12-28)

Same host (Intel i7-5500U, Linux, Python 3.13), real MNQH27-CME 5s feature
bars, strategy card `2026-12-26-mnq5s-bollinger-mean-reversion`:
identical entry/exit signals, stop 20 ticks / target 40 ticks, fee 0.94 USD/side,
slippage 2 ticks, 1 contract, init cash 100k USD. Data loading and signal
generation are excluded from runtime; engines are warmed up and each timing is
the median of 3 runs. `vectorbt 1.2.3` (Numba 0.68.1) is run two ways:

- `vectorbt (Numba)` — the same Nautilus-like bar order lifecycle compiled as
  a Numba `order_func` (same semantics as the legacy desk path).
- `vectorbt (Python callback)` — the legacy `bar_sim.py` path with
  `use_numba=False` (pure-Python callback per bar).

| Slice | Engine | Trades | Runtime | Speedup vs KolibriBT |
|---|---|---:|---:|---:|
| 20,000 bars | **KolibriBT `from_signals` (Rust core)** | 139 | **0.46 ms** | **1×** |
| 20,000 bars | vectorbt 1.2.3 (Numba order_func) | 140 | 24.9 ms | 54× slower |
| 20,000 bars | vectorbt 1.2.3 (Python callback) | 140 | 1,957 ms | 4,244× slower |
| **304,024 bars (full)** | **KolibriBT `from_signals` (Rust core)** | **5,076** | **2.97 ms** | **1×** |
| **304,024 bars (full)** | vectorbt 1.2.3 (Numba order_func) | 5,317 | 250 ms | **84× slower** |
| **304,024 bars (full)** | vectorbt 1.2.3 (Python callback) | 5,317 | 26,534 ms | **8,938× slower** |

- KolibriBT `from_signals` matches the standalone pure-Python `bar_sim.py`
  replica bit-for-bit on the 20k slice (139 trades, PnL 1657.39 USD); the
  vectorbt 1.2.3 flexible-order path produced slightly different trade records
  under the same signals (140 trades at 20k, 5317 at full), while both vectorbt
  modes agree with each other exactly.
- The workload includes signal-bit preparation and 304,024 bars per run; the
  full-sample KolibriBT median is **2.97 ms** (~102M bars/s), dominated by the
  native bitset state machine rather than Python per-bar callbacks.
- Reproduce from the desk repo with the optional vectorbt environment:
  `PYTHONPATH=<vectorbt site-packages> python3 tools/compare_kolibribt_vbt.py --bars 304024 --vbt-mode both`.
