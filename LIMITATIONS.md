# KolibriBT limitations and modelling assumptions

KolibriBT is a deterministic research/backtesting engine. It is not a live
execution system, and a passing backtest is not evidence of future returns.
This page records the deliberate boundaries so results are interpreted
correctly.

## Bar engine

- Signals are evaluated at bar close and market entries/exits fill at the
  **next bar open** (plus configured slippage/fees). There is no intrabar
  signal/order sequencing beyond the documented stop-first rule.
- When a bar touches both stop and target, the **stop is assumed first**
  (conservative). Gap-aware stop/target prices and synthetic end-of-data close
  follow `kolibribt/sim.py`; parity tests gate these semantics.
- Entry limit/stop orders, trailing/breakeven/time exits, partial take-profit
  and sizing modes are supported in the advanced kernel, but execution is still
  bar-based: no queue position, partial bar fills, tick-by-tick stop movement,
  exchange rejections, or order-book impact.
- Fees/slippage are scalar fraction/per-side/ticks assumptions.
  `Strategy.accounting(...)` adds optional daily financing on excess gross
  leverage, short-borrow cost and initial/maintenance margin checks with
  deterministic margin-call liquidation. Currency conversion and taxes are not
  modelled.
- `price_multiplier` scales prices only; it is not a full contract
  specification (tick value, margin, calendar spreads, rolls).

## Portfolio / multi-symbol

- `Strategy.rebalance_cost(frac=.../bps=...)` adds deterministic one-way
  turnover cost on drifted weights at the implicit daily rebalance; shared cash
  is still not modelled. `Strategy.accounting(...)` adds financing, short
  borrow and margin-call liquidation on top of the daily return stream.
- `run({"A": data_a, "B": data_b}, ...)` and multi-symbol `sweep`/`walk_forward`
  combine per-symbol daily returns with configured constant weights and the
  optional `Strategy.accounting(...)` financing/borrow/margin overlay. They do
  **not** model shared cash, position limits or cross-symbol netting.
- Calendars with different trading days are aligned to the ordered union of
  `day_labels`; missing symbol days contribute zero return (equity is carried
  forward). Equal calendars take the native Rust same-calendar fast path.
- If no `day_labels`/`ts_event`/`day_ids` are supplied, symbols must share the
  same number of trading days; positional alignment is used.
- Walk-forward re-selects parameters on a portfolio objective and reports
  test-window metrics. Any hyperparameter chosen using test-window outcomes is
  selection bias; use walk-forward/validation conservatively.

## Tick / L2 orderflow

- Tick/quote simulator executes at `i + 1 + latency_events` with deterministic
  event latency, top-of-book or L2 depth VWAP fills, tick slippage and scalar
  fees. It does not model queue position, cancellations, MBO order-by-order
  replay, hidden liquidity, exchange latency jitter or partial fills beyond the
  supplied depth (remaining quantity fills at the worst supplied level).
- L2 features (microprice, OBI, depth imbalance, OFI, trade flow) follow the
  documented formulas in `kolibribt/tick.py` / Rust kernels. Trade side is an
  input; `infer_trade_side` provides Lee-Ready quote/tick-rule inference, while
  exchange-provided aggressor flags are still not parsed.
- Native Sierra readers cover `.scid` bars (`kbt.io.load_scid`), raw `.scid`
  tick records (`kbt.io.load_scid_ticks`) and `.depth` L2 book snapshots
  (`kbt.io.load_depth` / `kbt.load_l2` dispatch); MBO order-by-order replay and
  `price_raw` conversion metadata must still be supplied by the caller (use
  `price_multiplier` from real instrument config). Malformed/truncated files, unknown commands,
  invalid prices/timestamps and empty books fail closed; missing depth levels
  are 0.0; `start`/`limit` slice raw records (book replay starts empty at
  `start`). The real-data golden harness (`benchmarks/real_data_golden.py`)
  remains as an independent Python converter for regression testing.

## Options

- Prices/greeks/IV use European Black-Scholes with continuous dividend yield.
  `OptionChain` + polynomial `VolSmile`/`VolSurface` calibration cover
  point-in-time quote lookup and multi-expiry total-variance interpolation
  (futures-style Black-76 via `spot=forward`, `dividend=rate`). There is no
  American exercise/early assignment, discrete dividends, free-arbitrage SVI
  smoothing or exchange symbology/calendar integration.
- Backtests use either observed premium paths or model-priced paths (constant
  or per-leg vol). Slippage is an adverse fraction of premium; spreads/stale
  quotes/auction settlement and early-exercise risk are not modelled. Expiry
  settlement is cash intrinsic at the configured `expiry_idx`.

## Data and IO

- Rust readers cover CSV, Parquet, Feather, native Sierra `.scid` (bar/tick)
  and `.depth` (book snapshot replay) with column projection and zero-copy
  single-batch Arrow columns. Multi-batch Arrow files can be read zero-copy as
  native chunks via `load_arrow_chunks`; `load_parquet`/`load_feather` still
  concatenate into one contiguous NumPy array (a copy is unavoidable for a
  single contiguous view).
- `stitch_contracts` / `load_scid_continuous` provide explicit roll-date
  continuous stitching with ratio/difference back-adjustment; automatic
  volume/open-interest roll detection and calendar spreads are not modelled.
- Trading-day grouping auto-detects `America/Chicago` CME-style roll hours with
  DST handling; other timezones and pre-2007 timestamps fall back to pandas.
  `us_market_holidays`/`is_us_trading_day` cover regular full-day US market
  holidays and `cme_holiday_schedule`/`cme_early_closes` cover CME product-group
  early closes/halts using the published 2026 pattern; intraday session breaks
  are not a live exchange feed.
- CSV parsing is fail-closed on structural errors (too many fields, ragged
  extra fields, unterminated quotes, duplicate/empty headers), pads missing
  trailing fields with NaN like pandas, and drops mixed-type columns like
  pandas object inference; exact exception messages differ and pandas'
  extra-field index-shift behavior is not emulated (Rust rejects it).

## Rule DSL and API

- The rule DSL supports the documented arithmetic/comparison/boolean/`if`
  expressions and whitelisted helpers only. There is no arbitrary Python
  execution, user-defined function, assignment or stateful expression.
- Strategy/Result/SweepResult/WalkForwardResult are Python API objects; pandas,
  plotting and HTML report assembly remain Python-side. Native Rust arrays are
  exposed zero-copy where noted; list-of-dicts trade tables necessarily create
  Python objects.
- `sim.py` is a pure-Python reference intentionally kept independent of the
  Rust engine for parity tests; it is not a supported fast runtime backend.

## Benchmarks and testing

- Benchmark numbers in `README.md` and `docs/benchmarks.md` use synthetic data
  for deterministic timing only; they are not strategy-performance or
  profitability claims.
- Real-market-data testing requires an external file. The optional golden test
  (`tests/test_real_data_golden.py`) runs only when `KOLIBRIBT_REAL_SCID` points
  to a matching local `.scid`; CI without that file skips it. Synthetic fixtures
  remain useful for logic/parity and are not presented as market evidence.
- No guarantee is made that a strategy validated here will remain profitable
  after real execution costs, latency, market impact or regime changes.
