# Tick, quote and L2 orderflow

`kolibribt.tick` adds native tick/quote and L2 depth support to KolibriBT while
keeping the same `Result`-style API (`stats()`, `trades()`, `equity()`, export).

## Orderflow features (Rust kernels)

```python
import numpy as np
import kolibribt as kbt

# 1-D top-of-book quotes/trades or 2-D L2 snapshots (events x levels)
features = kbt.l2_features(
    bid_px, bid_sz, ask_px, ask_sz,
    tick_size=0.25,
    trade_size=trade_size, trade_side=trade_side,  # optional
    window=100,
)
features["microprice"], features["microprice_dev"]
features["spread_ticks"], features["obi"], features["depth_imbalance"]
features["ofi"], features["trade_imbalance"], features["cum_delta"]
```

Individual kernels: `microprice`, `spread_ticks`, `order_book_imbalance`,
`depth_imbalance`, `order_flow_imbalance`, `trade_flow_imbalance`,
`trade_delta`, `depth_vwap`.

## Tick/quote backtest

```python
res = kbt.simulate_ticks(
    bid, ask, long_entry, long_exit, short_entry, short_exit,
    bid_size=bid_size, ask_size=ask_size,      # optional
    timestamps=ts, day_end=day_end,
    tick_size=0.25, contracts=1,
    stop_ticks=16, target_ticks=32,
    slippage_ticks=1, latency_events=0,
    fee_per_side_usd=0.94, multiplier=2.0,
    init_cash=100_000.0,
)
print(res.summary())
res.trades()   # entry_idx, exit_idx, entry_ts, exit_ts, side, reason, prices, pnl
```

Semantics: signals at event `i` fill at `i + 1 + latency_events`; buys at ask,
sells at bid; stops are gap-aware (fill at quote +/- slippage ticks);
take-profit limits fill at the target without slippage; brackets start on the
event after the fill; an open position at the last event closes at the last mid
with exit fee only.

## L2 depth backtest

```python
res = kbt.simulate_l2(
    bid_px, bid_sz, ask_px, ask_sz,        # shape (n_events, levels)
    long_entry, long_exit, short_entry, short_exit,
    tick_size=0.25, contracts=2.0,         # market orders sweep levels
    stop_ticks=16, target_ticks=32,
    slippage_ticks=0,
    fee_per_side_usd=0.94, multiplier=2.0,
)
```

Market orders sweep the displayed ask/bid levels; fill price is the
volume-weighted price across consumed levels (remaining quantity beyond shown
depth uses the worst displayed level). `depth_vwap(..., side="buy", contracts=q)`
exposes the same calculation directly.

## Trade side inference and native Sierra data

```python
side = kbt.infer_trade_side(price, bid, ask)   # Lee-Ready: +1 buy, -1 sell

bars = kbt.io.load_scid("ESZ5.scid", timeframe="1s")   # aggregated bars
ticks = kbt.io.load_scid_ticks("ESZ5.scid")             # raw tick-event rows
l2 = kbt.io.load_depth("ESZ5.depth", levels=10,
                       price_multiplier=0.01)           # L2 snapshots
```

`load_scid_ticks` returns `ts_event`, raw OHLC, `num_trades`, `volume`,
`bid_vol`, `ask_vol`, signed `delta = ask_vol - bid_vol` and `flow`.
`infer_trade_side` uses the quote rule (`price >= ask` buy, `price <= bid`
sell) with tick-rule fallback inside the spread and repeats the last side on
zero ticks. Native `.depth` loaders were validated on real CME Globex ESZ5
MBP-10 snapshots; see [real-data validation](real_data_validation.md).

## Data frames / Parquet

```python
t = kbt.ticks_from_dataframe(df)   # bid_price, ask_price, bid_size, ask_size, ts_event
d = kbt.l2_from_dataframe(df)      # bid_px_0/bid_sz_0/ask_px_0/ask_sz_0, ...
# or read directly:
ticks = kbt.load_ticks("ticks.parquet")
l2 = kbt.load_l2("l2_snapshots.parquet")
```
