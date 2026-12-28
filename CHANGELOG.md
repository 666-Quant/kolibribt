## 0.17.0
- **Continuous futures stitching**: `kbt.stitch_contracts` /
  `kbt.io.load_scid_continuous` stitch ordered contract frames sliced by CME
  trading-day roll dates with `ratio`, `difference` or `none` back-adjustment;
  validates monotonic timestamps, non-empty active ranges and aligned columns.
- **CME product-group half-day calendar**: `cme_holiday_schedule`,
  `cme_early_closes`, `cme_session_close_ct` (equity index, rates, energy,
  metals, FX, grains, livestock) cover full holidays, early halts, Good Friday
  short sessions and early closes (day after Thanksgiving / Christmas Eve).
- **Financing, borrow and margin overlay**: `Strategy.accounting(...)` applies
  annual financing on excess gross leverage, short borrow cost and optional
  initial/maintenance margin checks with deterministic margin-call liquidation
  and flattened equity afterwards; default-off paths stay bit-identical.
- **CSV parity & structural validation**: Rust CSV reader now fails closed on
  ragged-too-long rows, unterminated quotes, duplicate/empty headers and
  invalid UTF-8, pads missing trailing fields with NaN like pandas, and handles
  UTF-8 BOM/escaped quotes.
- **Zero-copy multi-batch Arrow**: `kbt.io.load_arrow_chunks` /
  `kbt_io_open_chunks` keep native Parquet/Feather record batches as separate
  zero-copy NumPy views instead of concatenating them into one copied column.
- Tests: 98 passed / 3 skipped without optional real-data env; docs/limits
  updated.

## 0.16.0
- **Raw Sierra `.scid` tick-event loader**: `kbt.io.load_scid_ticks(path,
  start=0, limit=None, columns=None)` / `kbt_scid_ticks_to_table` exposes one
  row per raw record (`ts_event`, raw OHLC, `num_trades`, `volume`, `bid_vol`,
  `ask_vol`, signed `delta`, `flow`) with the same fail-closed validation and
  projection as the bar loader.
- **Option chains and volatility surfaces**:
  - `parse_option_symbol` parses CME-style (`ESZ5 C6700`) and OCC-style
    symbols.
  - `OptionChain` provides point-in-time quote lookup/filtering, per-contract
    mid/last handling, implied vols and multi-expiry surface calibration.
  - `fit_vol_smile` (polynomial in log-moneyness) and `fit_vol_surface`
    (linear total-variance interpolation across expiries) calibrate deterministic
    smiles/surfaces; futures-style options use Black-76 via Black-Scholes with
    `spot=forward`, `dividend=rate`.
- **Trade-side inference**: `kbt.infer_trade_side(price, bid, ask)` implements
  Lee-Ready quote-rule + tick-rule classification.
- **Portfolio rebalancing costs**: `Strategy.rebalance_cost(frac=...)` /
  `.rebalance_cost(bps=...)` charges one-way turnover on drifted weights for
  multi-symbol portfolios; zero-cost paths stay bit-identical.
- **US market calendar helpers**: `us_market_holidays(year)`,
  `is_us_market_holiday`, `is_us_trading_day` (rule-based full holidays;
  product-specific CME half-days remain out of scope).
- **Real CME Globex validation**: optional env-gated tests and
  `benchmarks/cme_real_data.py` validate the native `.depth` loader on real
  ESZ5 MBP-10 snapshots and options/greeks/smiles on real ESZ5 option quotes;
  see `docs/real_data_validation.md`.
- Tests: 94 pytest tests total (91 pass / 3 skipped without optional real-data
  env; 93 pass / 1 skipped with CME real-data env locally), Rust unit tests,
  and updated docs/limits.

## 0.15.0
- **Native Sierra `.scid` and `.depth` readers** in the Rust core:
  - `kbt.io.load_scid(path, timeframe="1s", start=0, limit=None, columns=None)`
    aggregates real `.scid` records into OHLC/orderflow bars (`ts_event`, OHLC,
    volume, buy_vol, sell_vol, num_trades, delta, flow) and matches the existing
    real-data golden harness bit-for-bit (verified on real GCH27-COMEX.scid).
  - `kbt.io.load_depth(path, levels=10, timeframe=None, price_multiplier=1.0,
    start=0, limit=None)` replays real Sierra `.depth` commands (`clear/add/
    modify/delete`) into best-first L2 snapshot arrays compatible with
    `simulate_l2` / `l2_features`; `kbt.load_l2` dispatches `.depth` files natively.
  - C ABI: `kbt_scid_to_table`, `kbt_depth_to_table`; fail-closed on malformed/
    truncated files, unknown commands, invalid prices, non-monotonic timestamps.
- Tests: new synthetic parser/L2 integration tests + real-SCID golden test now
  also runs through the native loader.
- Docs/limitations updated (native readers now included; raw tick/MBO replay and
  queue position remain out of scope).

# Changelog

## 0.14.0
- **Multi-symbol correctness:** calendars are aligned by the ordered union of
  `day_labels`; missing symbol days carry equity forward with zero return.
  Different-calendar runs use the aligned portfolio combination path; equal
  calendars keep the native Rust same-calendar fast path.
- **Multi-symbol walk-forward:** `strategy.walk_forward({symbol: frame}, ...)`
  with per-window portfolio parameter selection, optional `weights`, aligned
  train/test windows and optional flat handling when a symbol has no bars in a
  window. Works alongside `run`/`sweep`/`random_sweep` multi-symbol APIs.
- **Real-data golden test harness:** `benchmarks/real_data_golden.py` extracts
  deterministic 1-second OHLC/orderflow bars from a real Sierra Chart `.scid`
  file; `tests/test_real_data_golden.py` + `tests/real_data_golden.json`
  validate engine stats, equity/trade hashes when `KOLIBRIBT_REAL_SCID` is set
  to the matching local file (auto-skips without file/CI).
- **Documented boundaries:** new root `LIMITATIONS.md` and
  `docs/limitations.md` (linked in docs nav) cover bar/tick/L2/options,
  portfolio, IO, rule DSL and synthetic-benchmark limitations.
- **Quality gates and property tests:** randomized differential tests for bar
  engine vs Python reference, rule expressions/bitsets, Black-Scholes/IV and
  projected CSV loads; CI adds a quality job running `cargo fmt --check`,
  `cargo clippy --all-targets -- -D warnings` and `pytest --cov` coverage XML.
- **API reference:** expanded `docs/api.md` for all public Strategy/Result/
  sweep/walk-forward, metrics, validation, IO, tick, options, rules/indicators,
  reporting and low-level fast APIs.
- **Performance (4th/5th/6th passes):** single-call Rust L2 feature bundle,
  Parquet/Feather/CSV projection pushdown + parallel selective CSV parser,
  Rust explicit option-premium prep/expiry payoff, vectorised/lazy trade
  tables, Rust monthly-return/drawdown kernels, Rust per-trial validation
  Sharpes, AVX2 exact-size dense scans/bitset prep, Rust batch sweep stats/
  daily-return matrix, exact-size options buffers, Rust SVG tearsheet helper,
  50-row trade preview, literal list trade rows and adaptive options model
  pricing.
- **Tests:** 84 pytest tests (83 pass locally without a real-data file, the
  optional real-SCID golden test skips unless configured) and 11 Rust unit
  tests; CI on Linux/Windows/macOS plus quality and wheel-smoke jobs.

## 0.13.1
- Performance: cache-blocked parameter sweeps, precomputed advanced blocks,
  cached rule bitsets, O(n) rolling indicators, faster CSV/Parquet/binary IO
  and parallel tick/options kernels (parity preserved).
- CI/release: wheel smoke tests in Linux/Windows/macOS jobs and a dedicated
  clean-venv wheel test; macOS matrix constrained to available runner images;
  automated GitHub Release assets alongside PyPI Trusted Publishing.
- Added a version-sync test across `pyproject.toml`, package `__version__`,
  `rust/Cargo.toml`, `rust/Cargo.lock` and `CHANGELOG.md`.
- Documentation: rebuilt gh-pages site, current benchmark tables, PyPI install
  instructions, release/CI badges and project URLs for the 666-Quant account.

## 0.13.0
- **Legacy JIT/Python backend removed**; the native Rust core is the only
  execution engine for bars, tick/L2 orderflow, indicators, rules, metrics,
  validation and options. `KOLIBRIBT_BACKEND` accepts `auto` or `rust`.
- Removed the legacy JIT dependency/extra from `pyproject.toml`; package size
  and import RSS are lower and CI only needs NumPy/pandas/arrow Rust crates.
- Public low-level API cleaned up: `simulate_sparse`, `simulate_fast_bits`,
  `run_threshold` replace the old `*_nb` names.
- Test suite rewritten for Rust-only kernels (46 tests) including independent
  NumPy/Black-Scholes checks and golden Strategy snapshots.
- CI template builds the Rust core (`bash rust/build.sh`), runs `cargo test`,
  pytest and builds wheel/sdist; release template publishes on tag.
- Version bump to 0.13.0. Historical entries below describe earlier releases
  that still had an optional JIT fallback.

## 0.12.0
- Pure-Rust CLI strategy execution: `kolibri_rs run <bars.csv> <strategy.json> [out.json]`
  and `kolibri_rs sweep <bars.csv> <strategy.json> [out.json]` (rule strings,
  params, risk/fees/slippage, day-end equity, trades summary, JSON output).
  Python API is now optional compatibility layer; server can run Rust binary only.
- Rust strategy runner (`kbt_strategy_run`) is the shared engine for CLI and
  thin Python bindings; full pipeline can run without Python.

## 0.11.13
- Binary IO format (`io_bin.rs`): header JSON (tiny) + raw contiguous f64/i64
  column bytes; CSV / Parquet / Feather Rust readers now return binary tables
  via C ABI instead of huge JSON strings. Python `_rust.io_table_to_arrays`
  parses only the tiny header, copies column views directly into numpy arrays,
  then frees the Rust buffer. Eliminates large JSON parse/list memory spikes.
- Existing CSV/Parquet/Feather parity tests pass through the binary path.

## 0.11.12
- Remove numba from default import/runtime path: `_lazy_numba.njit` shim uses
  real numba only when `KOLIBRIBT_BACKEND=numba`; default Rust backend never
  imports numba. `import kolibribt` RSS measured 93 MB -> 36 MB (~57 MB saved
  per Python worker); numba moved to optional extra `[numba]`.
- Late NumPy-only Python fallback functions remain plain Python if invoked.
- Binary/streaming IO replacement for JSON reader remains next step.

## 0.11.11
- RAM: IO table conversion pops raw JSON columns as it converts them (avoids
  retaining all Python lists + final arrays simultaneously); Stage2 signal cache
  LRU reduced to 2 and finalize avoids extra eq copy (orderflow repo).
- 47 tests pass.

## 0.11.10
- Rust `kbt_walk_forward_splits` (rolling/anchored window indices) + Python
  validation.walk_forward_splits dispatch.
- Strategy single-run + sweep/WF per-run are Rust; remaining outer loops are
  thin Python wrappers (kept for API object creation and pandas/NumPy glue).

## 0.11.9
- Rust strategy runner (`rust/src/strategy.rs`): single-symbol rule-string ->
  bitset -> advanced kernel orchestration via C ABI (`kbt_strategy_run`),
  Rust-managed output buffers + free functions. `Strategy._run_one` dispatches
  here when backend=rust (rules strings, full advanced/sizing/trade-log config);
  Python fallback retained. Sweep/walk-forward/multi-symbol now execute their
  per-config/per-symbol runs through the Rust strategy core; outer loops remain
  thin Python for now.
- Rust-vs-Python parity: golden snapshots and full 47-test suite pass on Rust
  and numba fallback.

## 0.11.8
- Strategy `from_signals` dispatches its fast bit kernel to the Rust core
  (`kbt_simulate_fast_bits`) when backend=rust; numba fallback retained.
- Phase 0 golden baseline + strategy migration plan committed; next phases port
  StrategySpec/Run/Sweep/WalkForward orchestration to Rust.

## 0.11.7
- Feather/Arrow-IPC Rust reader enabled with arrow-ipc lz4 feature; `io._read_table`
  dispatches parquet/feather/arrow/ipc to Rust with pandas fallback; parity test
  added. Remaining non-visual Python: Strategy/sweep/walk-forward orchestration.

## 0.11.6
- Pure-Rust Parquet reader (`rust/src/io_parquet.rs`, apache/arrow-rs 60.2):
  numeric/boolean/timestamp columns -> JSON arrays; `io.load_parquet` dispatches
  to Rust with pandas fallback. Feather/Arrow-IPC remains pandas fallback
  (FileReader integration needs a follow-up). Snappy support; zstd disabled due
  local cc-rs toolchain issue on this machine.
- Rust-vs-pandas Parquet parity check; remaining non-visual Python: Feather/Arrow
  IPC, Strategy/sweep/walk-forward orchestration.

## 0.11.5
- Pure-Rust CSV reader (`rust/src/io_csv.rs`) returning column arrays as JSON;
  `io.load_csv` dispatches to Rust (Parquet/Arrow still pandas). Rust-vs-pandas
  CSV parity test. Rust unit tests 10 passed.
- Remaining non-visual Python: Parquet/Arrow IO and Strategy/sweep/walk-forward
  orchestration.

## 0.11.4
- Pure-Rust validation core (`rust/src/validation.rs`): expected max Sharpe,
  deflated Sharpe ratio, PBO/CSCV, circular block-bootstrap Monte Carlo.
  Rust C ABI + Python dispatch in `validation.py` with NumPy fallback.
- Parity test for deterministic validation functions (expected max Sharpe + DSR).
  `walk_forward_splits` helper remains a tiny Python generator (index slicing).
- Tests: 43 passed Rust; Numba fallback; Rust unit tests 9 passed.

## 0.11.3
- Pure-Rust metrics core (`rust/src/metrics.rs`): daily returns, Sharpe, Sortino,
  max drawdown/duration, Calmar, total return, CAGR, profit factor, trade stats,
  distribution stats (VaR/CVaR) and alpha/beta. Python `kolibribt.metrics`
  dispatches to Rust when available; NumPy fallback retained.
- Rust-vs-Python metrics parity test (all values within 1e-9 / 1e-10).
- Tests: 42 passed on Rust and Numba fallback; Rust unit tests 8 passed.

## 0.11.2
- Pure-Rust rule DSL (`rust/src/rules.rs`): tokenizer, recursive-descent parser,
  name validation (columns/params/function whitelist), arithmetic/comparison/
  boolean/conditional expressions, chained comparisons, indicator/helper calls,
  evaluation to bool mask and fused bitset output.
- Python `compile_expression` dispatches to Rust when available; Numba/AST
  compiler retained as fallback. Rust-vs-Numba parity test covers 20 rule cases
  including indicators, if/else, clip, where, eval and eval_bits; error handling
  (unknown names/functions/unsafe syntax) preserved.
- Tests: 41 passed on Rust, Numba fallback verified; Rust unit tests 7 passed.

## 0.11.1
- Pure-Rust technical indicators (`rust/src/indicators.rs`): shift, diff, change,
  rolling mean/std/min/max, zscore, ema, wma, rsi, true_range, atr, vwap,
  Bollinger bands, cross_above/cross_below, clip. Python indicator API dispatches
  to Rust automatically (`KOLIBRIBT_BACKEND=auto`), Numba fallback retained.
- Rust vs Numba parity test for all indicators (NaN semantics included); all
  `true_range`/`atr` NaN propagation fixed to match NumPy.
- Tests: 40 passed on both Rust and Numba backends; Rust unit tests 6 passed.

## 0.11.0
- **Full Rust compute core**: the native crate now implements every hot engine:
  bar bitset/advanced/sweep (existing), tick/quote and L2 orderflow features,
  depth-sweep quote/L2 backtesters, Black-Scholes price/greeks, implied
  volatility, and the multi-leg options backtester. Python API (`kolibribt.tick`,
  `kolibribt.options`, `Strategy`) keeps the same signatures and dispatches to
  Rust automatically (`KOLIBRIBT_BACKEND=auto`); Numba remains an optional
  fallback (`KOLIBRIBT_BACKEND=numba`).
- New pure-Rust CLI binary `kolibri_rs` (`cargo run --release --bin kolibri_rs -- bench`)
  for standalone native benchmarks of tick/L2/options kernels.
- Golden-trace / parity tests: `tests/test_rust_tick_options_parity.py` compares
  Rust vs Numba tick/L2 features, simulations, BS/greeks/IV and option backtest;
  Rust unit tests cover quote simulation, BS parity, IV round-trip and options
  backtest.
- Rust Anything (v6.4.0) analysis workflow used for migration triage
  (`analyze --lang python`); PyO3-less C ABI bridge is already in place for the
  Python package. RAM/startup profile and deterministic parity remain the gates.
- Benchmarks (local Debian, Python 3.13): Rust options backtest 100k bars x 4
  legs 53 ms via Python API (Numba 244 ms, ~4.6x) and 2.0 ms pure Rust; pure
  Rust 1M BS prices 109 ms, 1M greeks 156 ms, 100k IV 70 ms; tick/L2 Rust and
  Numba are within ~1.2x (tick sim ~21 ms vs 18 ms per 1M events). Tests: 39 passed
  on both Rust and Numba backends.

## 0.10.0
- Tick/quote and L2 orderflow support (`kolibribt.tick`): numba microprice,
  spread, order-book / depth imbalance, best-level OFI, rolling trade-flow
  imbalance and cumulative delta; tick/quote backtester and L2 depth-sweep
  backtester with latency in events, slippage ticks, gap-aware stop/target,
  fixed per-contract fees, daily equity/trade log (`TickResult`).
- Options support (`kolibribt.options`): Numba Black-Scholes price/greeks with
  dividend yield (cancellation-safe OTM/parity evaluation), bracketed Newton
  implied volatility, payoff/diagram helpers, `OptionLeg` + straddles,
  strangles, vertical spreads, iron condor and collar factories, and a
  multi-leg cash-settled options backtester (`simulate_options`) using observed
  premiums or Black-Scholes marks with expiry settlement, fees and slippage.
- Data helpers: `ticks_from_dataframe`, `l2_from_dataframe`, `load_ticks`,
  `load_l2` (per-level or top-of-book Parquet/CSV snapshots).
- Benchmarks: `benchmarks/bench_tick_l2.py` (1M tick events: ~10 ms simulate,
  ~58 ms features; 200k x10 L2 snapshots: ~3 ms simulate, ~41 ms features) and
  `benchmarks/bench_options.py` (1M BS prices ~0.6 s, 100k IVs ~0.1 s,
  100k bars x4-leg iron condor ~0.2 s).
- Productization: proper PyPI metadata/URLs/keywords/classifiers, docs pages
  for tick/L2 and options, examples 06/07, expanded tests (37 passed).
- Tests: tick/L2 features, quote/L2 execution, latency/brackets/shorts,
  DataFrame/Parquet loaders; BS known values/parity/greeks/IV, structures,
  premium exactness, expiry/end-of-data, multi-leg model backtest.

## 0.9.0
- Strategy.sweep fast template path: detects `long: col > p, short: col < -p`
  with param-free exits and no advanced features; runs the batch threshold sweep
  (numba or Rust backend) instead of per-config rule eval + kernel. Parity with
  per-config path verified (including negative thresholds).
- Rust advanced kernel fast mode: when trailing/breakeven are disabled, the
  in-market loop jumps between events (block barrier summaries, time exit and
  exit-signal events) instead of bar-by-bar; parity across limit/stop/time/
  partial/sizing combinations verified.
- Docs site built with mkdocs-material and deployed to GitHub Pages
  (https://666-Quant.github.io/kolibribt/); docs/: index, quickstart,
  rules, api, benchmarks; mkdocs.yml; PyPI build (python -m build) checked with
  twine; release workflow template in ci/release-pypi.yml.
- Tests: 25 passed; parity 200/200.

## 0.8.0
- Fused rule -> bitset compilation (`CompiledExpression.eval_bits`): pure
  element-wise boolean rules (comparisons / `& | ~ and or not` / if-expressions
  without function calls) are JIT-compiled into a single numba loop that sets
  bitset words directly (no dense boolean array, no separate packbits pass).
  `Strategy._bits_for_rule` uses it for param-dependent rules. Bit-exact with
  `to_bits(eval(...))` (tests/test_rules.py).
- Bench (4M bars): `dev > thr` rule -> bitset 3.17 ms -> 2.69 ms; advanced
  Strategy.run (rust backend) ~46 ms vs ~56 ms numba; sweep still dominated by
  the advanced kernel + rule evaluation.

## 0.7.0
- Full Rust coverage of the advanced kernel: `kbt_simulate_advanced` in
  `rust/src/lib.rs` (trade log, trailing stop, breakeven, time exit, sizing
  modes, limit/stop entry orders, partial take-profit) with exact parity to the
  numba implementation across all feature combinations.
- `_rust.simulate_advanced` + dispatch in `_adv.simulate_advanced` (backend
  auto/rust/numba); `Strategy.run` with advanced features now uses Rust when
  available.
- Tests: `test_rust_advanced_matches_numba` (trades/day_eq/PnLs/trade-log
  fields). 22 passed; parity 200/200.
- Bench: fast batch sweep still 14.0 s vs 22.3 s numba (10k x 4M bars, 4
  threads). Advanced kernel parity timing is equal (~14.8 ms/run); advanced
  sweep 100 cfgs 13.5 s vs 15.3 s (rule evaluation dominates).

## 0.6.0
- Native Rust core (`rust/`, ctypes C ABI, no pyo3/wgpu deps): bitset simulator,
  AVX2 symmetric feature scans (f32/f64), parallel batch threshold sweep with
  Rust-side thread pool, parity with the numba kernels (tests/test_rust.py).
- Backend selection: `KOLIBRIBT_BACKEND=auto|rust|numba` (default auto: Rust when
  `kolibribt/_native/libkolibribt_core.so|dylib|dll` exists, else numba);
  build with `bash rust/build.sh`.
- `sweep_thresholds(..., on_result=callback)` streaming callback (exact, both
  backends).
- Bench (i7-5500U, 4 threads, 10k configs x 4M 1s bars): numba 22.3 s,
  Rust 14.0 s (~1.6x faster; ~1.40 ms/config). Parity first 20 exact.

## 0.5.0
- Limit/stop entry orders: `Strategy.entry_orders("limit"|"stop", pct=/ticks=/fraction=, ttl_bars=)`
  (gap-aware fills, limit without slippage, stop with slippage, order TTL in bars).
- Partial take-profit: `Strategy.partial_take_profit(fraction, second_target_...)`
  closes part of the position at TP1 (trade log reason `take_profit_partial`) and
  keeps the remainder with the same stop and optional second target.
- Advanced kernel defaults remain bit-identical to the fast bitset kernel
  (parity 200/200); trade log reasons extended with `take_profit_partial`.

## 0.4.0
- Trade log in `Result.trades()` (entry/exit idx, prices, side, reason, bars held, PnL).
- Advanced kernel: trailing stop, breakeven trigger, time exit (`exit_after_bars`),
  sizing modes (`fixed`, `risk`, `notional`, `leverage`); default behaviour is
  bit-identical to the fast bitset kernel (parity tested).
- Multi-symbol `Strategy.run` / `sweep` / `random_sweep` (equal or custom weights).
- Result helpers: `returns()`, `drawdown()`, `monthly_returns()`, `drawdowns_table()`,
  `summary()`, `validation_report()`, `export(dir)`; HTML report includes trades.
- Sweeps: `random_sweep`, `SweepResult.robustness()` (plateau score),
  `top_configs()`, `validation_report()` (PBO + DSR), `to_parquet()`, `save()`.
- Metrics: `drawdowns_table`, `distribution_stats` (skew/kurtosis/VaR/CVaR),
  `alpha_beta`; `stats()` now also reports distribution stats.

## 0.3.0
- Rule DSL compiled with numba, indicator library, Strategy/Result/Sweep/WF API,
  metrics, validation (MC/DSR/PBO), IO, HTML report, plotting, docs, examples, tests.

## 0.2.3
- Exact-only micro-optimisations: fixed `to_bits` buffer size/copy, scalar
  day-end tracking, inline helpers, chunk size 16.

## 0.2.2
- Rank-bucket threshold scans (searchsorted), cached next-exit bit cursor.

## 0.2.1
- Bitset signals + chunked vectorised threshold scans.

## 0.2.0
- Fast path: fused sparse scans, block-summary barrier jumps, in-kernel drawdown,
  parallel threshold sweep.

## 0.1.0
- Initial event-sparse numba simulator + parity benchmark.
