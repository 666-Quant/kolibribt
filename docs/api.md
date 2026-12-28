# API reference

All public APIs live in the `kolibribt` package. The Rust native core is
required (`bash rust/build.sh`); Python modules are thin builders, validation
and reporting glue. See [`LIMITATIONS.md`](limitations.md) for modelling
assumptions and boundaries.

## Conventions

A **bar frame** is a dict of 1-D NumPy arrays (or a pandas DataFrame) with
required `open`, `high`, `low`, `close` and optional feature columns and
`ts_event` (epoch nanoseconds). `day_end` is an inclusive, strictly increasing
int64 array of trading-day end bar indices. If omitted, `day_ids` or
`ts_event` (America/Chicago CME roll-hour grouping by default) can provide
day boundaries. `day_labels` are ISO date strings aligned to `day_end`.

Signals are evaluated at bar close and filled at the next bar open with the
configured fees/slippage. A stop and target touched in the same bar assume the
stop first. Open positions at the last bar close at the last close/end-of-data
convention. See `kolibribt/sim.py` and `docs/quickstart.md` for exact semantics.

---

## Strategy builder (`kbt.Strategy`)

Create with `Strategy.create(name="strategy")` or `Strategy(name)`.

| method | arguments | meaning |
|---|---|---|
| `long_entry(rule)` / `short_entry(rule)` | rule expression string, bool array, or `None` | entry condition |
| `long_exit(rule)` / `short_exit(rule)` | same | signal exit condition |
| `params(**grid)` / `param(name, values)` | lists/arrays/scalars | declare sweep grid; keys are usable as rule parameters |
| `stop_loss(...)` / `take_profit(...)` | `ticks=`, `tick_size=`, `pct=`, `fraction=` | protective brackets; `pct` is percent (`0.5` = 0.5%), `fraction` is raw fraction |
| `trailing_stop(...)` | same distance arguments | trailing stop from best price since entry |
| `breakeven(trigger=..., ticks=..., tick_size=..., pct=..., fraction=...)` | trigger/distance | move stop to entry once favourable move reaches trigger |
| `exit_after_bars(n)` | positive int | time exit at open of entry bar + `n` |
| `entry_orders(type="market"|"limit"|"stop", ticks=, tick_size=, pct=, fraction=, ttl_bars=1)` | offset from signal bar close | limit/stop entries with validity TTL |
| `partial_take_profit(fraction, second_target_ticks=, second_target_pct=, second_target_fraction=, tick_size=)` | `0 < fraction < 1` | close part at take-profit and keep remainder |
| `sizing(mode="fixed"|"risk"|"notional"|"leverage", value=None)` | mode/value | position sizing; risk mode requires stop |
| `fees(frac=None, per_side=None)` | fraction or USD/side | transaction costs |
| `slippage(frac=None, ticks=None, tick_size=None)` | fraction or ticks | adverse fill slippage |
| `size(contracts)` / `initial_cash(value)` / `price_multiplier(value)` | positive scalars | contract count, starting capital, price scaling |
| `rebalance_cost(frac=..., bps=...)` | one of `frac`/`bps` | multi-symbol daily rebalancing cost on drifted-weight turnover (0 by default; single-symbol unaffected) |
| `accounting(annual_financing_rate=0.0, short_borrow_rate=0.0, initial_margin_pct=None, maintenance_margin_pct=None, gross_exposure=None, short_exposure=None)` | annual decimal rates / margin fractions | optional daily financing, short borrow and deterministic margin-call liquidation overlay; default-off preserves bit-identical outputs |

> `price_multiplier` scales bar prices; it does not change tick value, margin
> or contract fees (use `fees(per_side=...)` for dollar fees).

### Running a strategy

#### `strategy.run(data, *, params=None, day_end=None, day_ids=None, day_labels=None, tz="America/Chicago", roll_hour=17, record_trades=True, weights=None) -> Result`

`data` may be a single bar frame or `{symbol: frame}` for a multi-symbol
portfolio. Multi-symbol returns combine daily returns with constant normalized
weights (`weights` optionally `{symbol: weight}`); missing calendar days are
aligned to the ordered union with zero return carry-forward. `record_trades=False`
skips trade-log arrays when only statistics/equity are needed.

#### `strategy.sweep(data, params_grid=None, *, day_end=None, day_ids=None, day_labels=None, workers=None, day_slice=None, tz="America/Chicago", roll_hour=17, weights=None) -> SweepResult`

Runs the Cartesian product of `params_grid` (default: declared `params_spec`).
`day_slice=(d0, d1)` slices the single-symbol day range. Single-symbol and
same-calendar multi-symbol sweeps use Rust worker pools and static rule bitset
caching; the common threshold template uses the batch Rust threshold sweep.

#### `strategy.random_sweep(data, param_space, n_samples=100, *, seed=42, day_end=None, day_ids=None, day_labels=None, workers=None, tz="America/Chicago", roll_hour=17) -> SweepResult`

`param_space` values are discrete lists/tuples or `(low, high)` numeric ranges
for uniform continuous sampling. Returned `grid` contains sorted unique numeric
values or first-seen discrete values.

#### `strategy.walk_forward(data, params_grid=None, *, train_days, test_days, anchored=False, objective="net_sharpe", workers=None, day_end=None, day_ids=None, day_labels=None, weights=None) -> WalkForwardResult`

Rolling/anchored parameter selection per window. `train_days`/`test_days` are
day counts; `objective` is a stats key (`net_sharpe`, `net_return_pct`,
`profit_factor`, `calmar`, `sortino`, `max_drawdown_pct`, `trades`, ...).
Single-symbol same-calendar/supported-objective runs use the Rust window/worker
orchestrator; boolean-rule or multi-symbol runs use the aligned portfolio
window loop. `weights` applies to multi-symbol portfolios.

#### `kbt.from_signals(*, open_, high, low, close, long_entry, long_exit, short_entry, short_exit, day_end, contracts=1.0, sl_stop=0.0, tp_stop=0.0, fees_frac=0.0, slip_frac=0.0, init_cash=100000.0, name="signals", day_labels=None) -> Result`

Vectorised fast entry point from four boolean signal arrays. Boolean entry
overlap is neutral (neither side enters on that bar). Native bitset packing and
the Rust bar kernel are used.

---

## Result (`kbt.Result`)

Attributes: `name`, `params`, `day_eq` (normalized daily-end equity), `pnls`
(per-trade USD PnL), `n_trades`, `max_drawdown_pct`,
`max_drawdown_duration_bars`, `init_cash`, `day_labels`, `n_bars`, `extra`,
`trade_arrays` (embedded `entry_idx`, `exit_idx`, `entry_price`,
`exit_price`, `side`, `reason`, optional `symbol`), `symbol`.

| method | returns |
|---|---|
| `stats()` | cached dict: `trades`, `trades_per_month`, `net_return_pct`, `cagr_pct`, `net_sharpe`, `sortino`, `calmar`, `profit_factor`, `max_drawdown_pct`, `max_drawdown_duration_bars`, `win_rate`, `avg_trade_usd`, `avg_win_usd`, `avg_loss_usd`, `expectancy_usd`, `gross_win_usd`, `gross_loss_usd`, `net_trade_pnl_usd`, `top_trade_pnl_frac`, `n_days`, `skew`, `kurtosis`, `var95_pct`, `cvar95_pct`, `best_day_pct`, `worst_day_pct`, `params` |
| `summary()` | one-line formatted summary |
| `equity(pandas=True)` | normalized equity Series/array |
| `returns(pandas=True)` | simple daily returns |
| `drawdown(pandas=True)` | drawdown percent Series/array |
| `trades(pandas=True)` | DataFrame/list of dicts: `trade`, `symbol`, `side`, `entry_idx`, `exit_idx`, `entry_price`, `exit_price`, `reason`, `bars_held`, `pnl` |
| `monthly_returns()` | monthly compounded return % table (DataFrame/list) |
| `drawdowns_table()` | drawdown episodes sorted by depth |
| `validation_report(*, n_trials=1, var_sr=0.0, n_paths=1000, block_days=None, seed=42, benchmark_returns=None)` | summary + Monte Carlo + DSR (+ optional alpha/beta) |
| `to_dict()` | JSON-friendly dict (arrays converted to lists) |
| `to_html(path=None)` | HTML tearsheet (native SVG chart, 50-row trade preview) |
| `export(directory, include_html=True)` | writes stats.json, equity/trades parquet (optional pandas/pyarrow), tearsheet.html |
| `plot(**kwargs)` | optional matplotlib tearsheet (`pip install "kolibribt[plot]"`) |

`OptionResult` overrides `trades()` with option fields (`entry_reason`, values,
fees); `TickResult` adds `entry_ts`, `exit_ts`, `duration_ns` when timestamps
are supplied. Both inherit all `Result` statistics methods.

---

## SweepResult (`kbt.SweepResult`)

Attributes: `results` (list of `Result`), `param_names`, `grid`.

| method | purpose |
|---|---|
| `best(metric="net_sharpe", minimize=False)` | best Result by metric (cached/batched stats) |
| `top(n=10, metric="net_sharpe", minimize=False)` | sorted Results |
| `to_records()` / `to_dataframe()` | flat records/DataFrame (`param_*` + stats) |
| `heatmap(x, y, metric="net_sharpe")` | 2-D metric grid/DataFrame |
| `robustness(metric="net_sharpe")` | plateau score = mean of self + immediate grid neighbours |
| `top_configs(n=10, metric="net_sharpe", by="metric"|"plateau")` | top configs/plateau rows |
| `validation_report(*, metric="net_sharpe", n_splits=10, max_combos=256, purge_days=0, embargo_days=0, seed=42)` | PBO/CSCV, per-trial variance and DSR of best |
| `to_parquet(path)` / `save(directory, metric="net_sharpe")` | persist sweep/best/robustness |

Uncached result statistics are computed in one Rust batch call where possible;
`validation_report` builds the daily-return matrix in Rust.

## WalkForwardResult (`kbt.WalkForwardResult`)

Attributes: `windows` (list of dicts: `window`, `train_days`, `test_days`,
`selected_params`, `train_objective`, `test_return_pct`, `test_sharpe`,
`test_trades`), `combined_equity` (chained test equity), `param_names`.
Properties/methods: `positive_frac`, `summary()`, `to_dataframe()`.

---

## Metrics (`kbt.metrics`)

`daily_returns(day_eq, base=1.0)`, `sharpe(returns, periods_per_year=252,
rf=0.0)`, `sortino`, `calmar(day_eq)`, `max_drawdown(day_eq)`,
`drawdown_duration(day_eq)`, `total_return`, `cagr`, `profit_factor(pnls)`,
`trade_stats(pnls)`, `monthly_returns(day_eq, day_labels)`,
`drawdowns_table(day_eq, day_labels=None)`, `distribution_stats(returns)`,
`alpha_beta(returns, benchmark_returns, periods_per_year=252)`,
`stats(day_eq, pnls=(), ..., trading_days_per_year=252,
trading_days_per_month=21, max_drawdown_pct=None,
max_drawdown_duration_bars=None)`. Undefined statistics return `None` rather
than invented boundary values. `TRADING_DAYS_PER_YEAR = 252`,
`TRADING_DAYS_PER_MONTH = 21`.

## Validation (`kbt.validation`)

- `expected_max_sharpe(var_sr, n_trials, mean_sharpe=0.0)`
- `deflated_sharpe_ratio(returns, *, n_trials, var_sr, skew=None, kurtosis=None)`
- `pbo_cscv(returns_matrix, *, n_splits=10, purge_days=0, embargo_days=0, max_combos=512, seed=42)` — T×N daily returns matrix; returns PBO and logit summary.
- `monte_carlo(day_eq_or_returns, *, is_returns=False, n_paths=1000, block_days=None, seed=42, sample_paths=0)` — circular block bootstrap percentiles; optional sample equity curves.
- `walk_forward_splits(n_days, train_days, test_days, anchored=False)` — yields `(train_idx, test_idx)` numpy arrays.

## IO (`kbt.io`)

- `to_frame(data) -> dict[str, np.ndarray]` — normalizes dict/DataFrame to contiguous float64 columns; aliases timestamp names to `ts_event` (int64 ns); validates required columns and equal lengths.
- `load_csv(path, columns=None)`, `load_parquet(path, columns=None)` — Rust streaming readers with projection pushdown and zero-copy NumPy views where possible. CSV uses a parallel chunk parser for large files.
- `load_scid(path, timeframe="1s", start=0, limit=None, columns=None)` — native Rust Sierra `.scid` bar loader; returns OHLCV/orderflow bar frame (`ts_event`, `open/high/low/close`, `volume`, `buy_vol`, `sell_vol`, `num_trades`, `delta`, `flow`). `start`/`limit` slice raw records; malformed files fail closed.
- `load_scid_ticks(path, start=0, limit=None, columns=None)` — native Rust raw Sierra `.scid` tick-event table (`ts_event`, raw OHLC, `num_trades`, `volume`, `bid_vol`, `ask_vol`, `delta`, `flow`); same fail-closed validation and record slicing as `load_scid`.
- `load_scid_continuous(paths, roll_dates, timeframe="1s", roll_hour=17, adjust="ratio", roll_ref="open")` — load `.scid` contracts and stitch them into a continuous frame; `kbt.stitch_contracts(frames, roll_dates, ...)` works on in-memory frames (`adjust="ratio"|"difference"|"none"`).
- `load_arrow_chunks(path, format=None, columns=None)` — zero-copy per-batch Parquet/Feather chunks as a list of dict frames (each NumPy array is backed by the Rust Arrow table; no concatenation copy).
- `load_depth(path, levels=10, timeframe=None, price_multiplier=1.0, start=0, limit=None)` — native Rust Sierra `.depth` replay into best-first L2 snapshot arrays `{bid_px, bid_sz, ask_px, ask_sz, timestamps}` compatible with `simulate_l2`/`l2_features`; `kbt.load_l2` also accepts `.depth` files directly.
- `kbt.us_market_holidays(year)`, `kbt.is_us_market_holiday(day)`, `kbt.is_us_trading_day(day)` — rule-based full US market holiday calendar helpers.
- `kbt.cme_holiday_schedule(year, product_group="equity_index")`, `kbt.cme_early_closes(year, product_group="equity_index")`, `kbt.cme_session_close_ct(day, product_group="equity_index")` — CME product-group holiday/early-close schedule (`equity_index`, `interest_rates`, `energy`, `metals`, `fx`, `grains`, `livestock`) including early halts, short Good Friday sessions and early closes (published 2026 pattern).
- `_read_table(path, format=None, columns=None)` — raw typed columns before `to_frame` validation.
- `trading_day_arrays(ts_event, tz="America/Chicago", roll_hour=17)` — `(day_ids, day_end_idx, day_labels)`; native Chicago DST/roll-hour grouping, pandas fallback for other timezones/pre-2007.
- `day_end_from_day_ids(day_ids)` — `(day_end_idx, day_labels)`.

## Tick / L2 orderflow (`kbt.tick`)

Features: `microprice(bid, ask, bid_size, ask_size)`,
`order_book_imbalance(bid_size, ask_size)`,
`depth_imbalance(bid_sizes, ask_sizes)` (2-D `(n, levels)`),
`order_flow_imbalance(bid, ask, bid_size, ask_size)`,
`trade_flow_imbalance(trade_size, trade_side, window=100)`,
`trade_delta(trade_size, trade_side)`,
`infer_trade_side(price, bid, ask, *, default_side=1.0)` (Lee-Ready), `spread_ticks(bid, ask, tick_size=0.25)`,
`depth_vwap(bid_px, bid_sz, ask_px, ask_sz, *, side="buy", contracts=1.0)`,
`l2_features(bid_px, bid_sz, ask_px, ask_sz, *, tick_size=0.25, trade_size=None, trade_side=None, window=100)`
returning `mid`, `microprice`, `microprice_dev`, `spread`, `spread_ticks`,
`obi`, `depth_imbalance`, `ofi` and optional `trade_imbalance`, `cum_delta`.

Simulators: `simulate_ticks(bid, ask, long_entry, long_exit, short_entry,
short_exit, *, bid_size=None, ask_size=None, timestamps=None, day_end=None,
tick_size=0.25, contracts=1.0, stop_ticks=None, target_ticks=None,
slippage_ticks=1, latency_events=0, fee_per_side_usd=0.0, multiplier=1.0,
init_cash=100000.0, name="ticks")` and `simulate_l2(bid_px, bid_sz, ask_px,
ask_sz, ...)` with market-order depth sweeping. Signals fill at
`i + 1 + latency_events`. Data helpers: `ticks_from_dataframe`,
`l2_from_dataframe`, `load_ticks`, `load_l2`.

## Options (`kbt.options`)

Pricing wrappers broadcast over array inputs: `bs_price(spot, strike, t, rate,
vol, right="call", dividend=0.0)`, `bs_greeks(...) -> {delta, gamma, vega,
theta, rho}`, `implied_volatility(price, spot, strike, t, rate, right="call",
dividend=0.0)` (NaN when no no-arbitrage solution). `expiry_payoff(legs, spot,
premiums=None)` (alias `option_payoff`) returns expiry intrinsic or net PnL.

Chains and volatility surfaces: `parse_option_symbol(symbol)` (CME/OCC),
`OptionChain.from_quotes(quotes)` with `expiries()`, `strikes(...)`,
`lookup(expiry, strike, right)`, `filter(...)`, `implied_vols(spot, rate=,
dividend=)`, `fit_surface(spot, rate=, dividend=, degree=2)`; `fit_vol_smile`
(polynomial in log-moneyness), `VolSmile`, `fit_vol_surface` (per-expiry smiles
with linear total-variance time interpolation), `VolSurface`. Futures-style
Black-76 options use `bs_price(forward, ..., dividend=rate)`.

`OptionLeg(right, strike, quantity=1.0, expiry_idx=None, multiplier=100.0,
vol=None)` validates positive strike/multiplier, non-zero finite quantity and
positive vol. Factories: `long_call`, `short_call`, `long_put`, `short_put`,
`long_straddle`, `short_straddle`, `long_strangle`, `short_strangle`,
`bull_call_spread`, `bear_call_spread`, `bull_put_spread`, `bear_put_spread`,
`iron_condor`, `collar`.

`simulate_options(legs, spot, entry_signal=None, exit_signal=None, *,
timestamps=None, day_end=None, premiums=None, rate=0.0, dividend=0.0,
default_vol=0.20, time_to_expiry=None, periods_per_year=252.0, contracts=1.0,
fee_per_contract=0.0, slippage_frac=0.0, init_cash=100000.0, latency_events=0,
name="options") -> OptionResult`. Signal at `i` fills at
`i + 1 + latency_events`; expiry settles at intrinsic; end-of-data marks at last
premium. Premium paths may be observed (`premiums`: one series per leg, scalar
or length-n) or Black-Scholes model-priced.

## Rules and indicators

- `kbt.compile_expression(expr, column_names, param_names=()) -> CompiledExpression`; `ce.eval(columns, params=None, n=None)` returns bool array; `ce.eval_bits(...)` returns little-endian uint64 bitset. Supported syntax: constants, columns/params, `+ - * / % **`, comparisons (chained), `& | ~ and or not`, `x if cond else y`, whitelisted helpers (`abs`, `clip`, `shift`, `diff`, `change`, rolling mean/std/min/max, `sma`, `ema`, `wma`, `rsi`, `atr`, `vwap`, `zscore`, `cross_above/below`, `sqrt`, `exp`, `log`, `floor`, `ceil`, `round`, `isnan`, `where`, `min`, `max`, `bb_upper/lower`). Unknown names/invalid syntax raise `RuleError`.
- `kbt.indicators`: `shift`, `diff`, `change`, `sma`, `ema`, `wma`, `rsi`, `atr`, `true_range`, `vwap`, `rolling_mean`, `rolling_std`, `rolling_min`, `rolling_max`, `zscore`, `bollinger_bands`, `bb_upper`, `bb_lower`, `cross_above`, `cross_below`, `clip`, `abs_`.

## Reporting and plotting

- `kbt.report.tearsheet_html(result, title=None)` / `svg_equity(day_eq)` — standalone dark HTML page with native SVG equity/drawdown charts, stats table, monthly returns and first-50 trade preview.
- `kbt.plotting`: optional matplotlib wrappers `plot_equity`, `plot_drawdown`, `plot_tearsheet`, `plot_param_heatmap`, `plot_mc` (`pip install "kolibribt[plot]"`).

## Low-level fast primitives

Exported from `kolibribt`: `prepare_signals`, `simulate`, `simulate_sparse`
(pure-Python reference), `scan_gt`, `scan_lt`, `scan_symmetric`,
`prepare_signals_fast`, `prepare_blocks`, `simulate_fast`,
`simulate_fast_bits`, `run_threshold`, `sweep_thresholds`, `to_bits`,
`bits_from_indices`, `bitsets_symmetric`, `simulate_advanced`. Dense scans use
AVX2 two-pass exact-size Rust kernels with NumPy fallbacks.

## Errors

Input validation errors raise `ValueError`/`TypeError` with the offending
argument; rule compile/eval errors raise `RuleError`. Missing optional pandas/
pyarrow/matplotlib raises `ImportError` with an install hint. The native core
is mandatory; missing `libkolibribt_core` raises `RuntimeError` asking for
`bash rust/build.sh`.
