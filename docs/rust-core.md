# Rust core

KolibriBT's compute path is Rust-first. The Python package is the public API /
reporting / IO layer; all hot loops have a native Rust implementation behind a
C ABI shared library (`kolibribt/_native/libkolibribt_core.so|dylib|dll`).

## What lives in Rust

| Module | Contents |
|---|---|
| `rust/src/lib.rs` | bar bitset scan, fast simulator, parallel threshold sweep, advanced bar kernel (trailing/breakeven/time/partial/sizing/limit-stop) |
| `rust/src/tick.rs` | microprice, spread, OBI, depth imbalance, OFI, trade-flow imbalance, trade delta, depth VWAP, single-call fused `kbt_l2_features` bundle (one row-feature pass + trade kernels), tick/quote & L2 depth-sweep simulators |
| `rust/src/indicators.rs` | technical indicators: shift/diff/change, rolling mean/std/min/max, zscore, ema/wma/rsi, true range/ATR, VWAP, Bollinger, cross, clip |
| `rust/src/metrics.rs` | daily returns, Sharpe/Sortino/Calmar, drawdown/duration, profit factor, trade & distribution stats, alpha/beta, monthly return grouping, drawdown episode extraction, batch stats bundles and daily-return matrices |
| `rust/src/io_parquet.rs` | pure-Rust Parquet reader (arrow-rs; numeric/bool/timestamp columns) |
| `rust/src/io_csv.rs` | streaming/parallel chunked CSV parser with selective field parsing and column projection |
| `rust/src/validation.rs` | expected max Sharpe, Deflated Sharpe, PBO/CSCV, block-bootstrap Monte Carlo, per-trial column Sharpes |
| `rust/src/strategy.rs` | single-symbol, multi-symbol portfolio and parallel walk-forward orchestration: rule strings -> bitsets -> advanced kernel (C ABI, Rust-managed result buffers) |
| `rust/src/simd.rs` | runtime-dispatched AVX2 kernels (rules, metrics, indicators, tick, options marks) with scalar fallbacks |
| `rust/src/trading.rs` | CME/Chicago DST-aware trading-day grouping from epoch-ns timestamps (parity-tested against pandas) |
| `rust/src/io_csv.rs`, `io_parquet.rs`, `io_bin.rs` | streaming CSV/Parquet/Feather readers, column-projection pushdown (`kbt_io_open_proj`) and Rust-owned column handles for zero-copy NumPy views |
| `rust/src/rules.rs` | safe rule DSL parser/validator/evaluator (float64 arrays, functions/indicators, bitset output) |
| `rust/src/options.rs` | Black-Scholes price/greeks (cancellation-safe OTM/parity), bracketed Newton implied volatility, explicit premium preparation/settlement, expiry payoff, adaptive chunk/leg-parallel model premium pricing, multi-leg options backtester |
| `rust/src/report.rs` | native SVG polyline/drawdown chart helper for HTML tearsheets |
| `rust/src/bin/kolibri_rs.rs` | pure-Rust CLI: `bench`, `run <csv> <spec.json>`, `sweep <csv> <spec.json>` |

The Rust core is the only backend (`KOLIBRIBT_BACKEND=rust` or `auto`). The
legacy Python/JIT fallback was removed in 0.13; if the native library is missing
building with `bash rust/build.sh` is required.

## Build and verify

```bash
bash rust/build.sh
cargo test --release --manifest-path rust/Cargo.toml
cargo run --release --manifest-path rust/Cargo.toml --bin kolibri_rs -- bench
python -m pytest tests -q --no-header
```

Regression gates:

- `tests/test_rust.py`: Rust bar engines, sweep vs single-run parity, advanced
  kernels and Strategy orchestration.
- `tests/test_rust_tick_options_parity.py`: tick/L2 features and simulations,
  indicators, rules, metrics/validation and options against independent NumPy/
  Black-Scholes checks.
- Rust unit tests: quote simulation basics, BS known values + put-call parity,
  IV round-trip, options backtest.

## Migration workflow (Rust Anything)

`rust-anything` (v6.4.0) was run on the repository with
`rust-anything analyze . --lang python`. It flagged the dynamic rule
expression layer (`eval`/rule DSL) as a manual port and numpy array parameters
as needing explicit array contracts; the numeric kernels were ported manually
against recorded/golden expected values (the same fixture outputs as the Python
tests) and verified with the parity tests above. `rust-anything analyze` output
can be reproduced with the command in the repo root.

## Zero-copy IO and orchestration

- `kbt_io_open` returns an opaque Rust table handle with typed `Vec<f64>`/`Vec<i64>`
  columns; Python wraps each column as a NumPy view whose `ctypes` base keeps the
  Rust handle alive (`_IoOwner`), avoiding the previous packed-buffer + `.copy()`
  path.
- CSV parsing streams through `BufReader` line-by-line instead of loading the whole
  file into a `String`; Parquet/Feather readers stream record batches directly into
  typed column buffers.
- `kbt_multi_run` runs symbols in Rust scoped threads and combines the weighted
  daily-return portfolio in Rust. `kbt_walk_forward_run` runs the window loop in
  Rust with a scoped parallel combo pool, selecting the best combo by rounded
  objective metric and assembling the combined equity curve in Rust.
- `kbt_strategy_sweep_run` runs generic (non-threshold-template) sweeps in a Rust
  worker pool with cached static rule bitsets; result, sweep and threshold-sweep
  buffers are exposed as zero-copy NumPy views owned by a Rust handle.
- `kbt_multi_sweep_run` moves multi-symbol `sweep`/`random_sweep` combo loops
  into a Rust worker pool (cached per-symbol blocks/static rule bitsets,
  zero-copy result handle).
- `kbt_prepare_blocks`, `kbt_metric_stats_bundle`, `kbt_right_mask_s`,
  `kbt_options_model_prices`, `kbt_options_prepare_premiums`,
  `kbt_options_expiry_payoff`, `kbt_trading_day_chicago`,
  `kbt_metric_monthly_returns`, `kbt_metric_drawdown_episodes`,
  `kbt_val_column_sharpes`, `kbt_pack_bits`, `kbt_bits_from_indices` and
  `kbt_count_bits` remove remaining hot Python loops while preserving
  parity-tested semantics.
- `kbt_io_open_proj` pushes column selection into Parquet/Feather readers and
  the CSV parser; large CSV files are split at line boundaries and parsed in
  parallel chunks with an ordered merge. `kbt_l2_features` computes the whole
  L2 feature bundle in one call.
- `kbt_metric_stats_batch` computes ragged sweep stats bundles in one call and
  `kbt_metric_daily_returns_matrix` builds the validation return matrix in Rust;
  `SweepResult` analysis paths compute uncached stats through the batch API.
- AVX2 two-pass dense index scans (`kbt_scan_indices_count_*` /
  `kbt_scan_indices_fill_*`), `kbt_bitsets_symmetric_f64/f32` and
  `kbt_prepare_signal_bits` / `_indices_*` use exact-size output allocation;
  `Result.trades()`, `TickResult.trades()` and `OptionResult.trades()` build
  columnar pandas frames (and fast list rows) directly from result arrays, with
  lazy option-trade row materialisation.
- `kbt_options_model_prices` uses leg-per-thread when legs saturate the cores
  and event-chunk parallelism with shared `t`/`exp` factors for fewer legs;
  `kbt_report_svg_polyline` moves SVG point formatting to Rust and tearsheet
  trade previews only materialise the first 50 rows.

## Native benchmark snapshot

Local Debian, Python 3.13, release Rust:

- 100k bars × 4-leg iron condor: Rust Python API ~53 ms, pure Rust 2.0 ms.
- 1M BS prices: Python API ~0.6 s, pure Rust 109 ms; 100k IV pure Rust 70 ms.
- 1M tick events: features ~49–65 ms, quote sim ~18–23 ms; 200k ×10 L2 sim
  ~3–5 ms.

All hot paths now share one dependency-free Rust core; legacy JIT/Python fallback
code was removed in 0.13.
