"""Options pricing, payoff structures and multi-leg options backtesting.

Native Rust pricing/simulation kernels (no SciPy dependency):

* Black-Scholes price and greeks for European calls/puts, with continuous
  dividend yield;
* robust implied-volatility solver (bracketed Newton with bisection fallback);
* dataclass ``OptionLeg`` plus ready-made multi-leg structures (straddles,
  strangles, vertical/credit spreads, iron condor, collar);
* expiry payoff computation and a cash-settled multi-leg backtester on an
  underlying price series (bar or tick/L2 mid), using either observed option
  premiums or Black-Scholes marks;
* fees, adverse premium slippage, per-leg expiry settlement, next-event
  entry/exit fills (no same-event lookahead) and standard KolibriBT Result
  statistics/export.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from .strategy import Result
from . import _rust

__all__ = [
    "OptionLeg",
    "OptionResult",
    "bs_price",
    "bs_greeks",
    "implied_volatility",
    "option_payoff",
    "expiry_payoff",
    "simulate_options",
    "long_call",
    "short_call",
    "long_put",
    "short_put",
    "long_straddle",
    "short_straddle",
    "long_strangle",
    "short_strangle",
    "bull_call_spread",
    "bear_call_spread",
    "bull_put_spread",
    "bear_put_spread",
    "iron_condor",
    "collar",
]

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)


# --------------------------------------------------------------------------- #
# Wrappers
# --------------------------------------------------------------------------- #
def _normalize_right_scalar(right: str) -> str:
    if not isinstance(right, str):
        raise ValueError("right must be 'call'/'put' (or 'c'/'p')")
    r = right.strip().lower()
    if r in ("call", "c"):
        return "call"
    if r in ("put", "p"):
        return "put"
    raise ValueError(f"invalid option right: {right!r}")


def _right_mask(right: Any, shape: tuple[int, ...]) -> np.ndarray:
    if isinstance(right, str):
        return np.full(shape, _normalize_right_scalar(right) == "call", dtype=np.bool_)
    arr = np.asarray(right)
    if arr.dtype.kind in ("U", "S"):
        if hasattr(_rust.load_library(), "kbt_right_mask_s"):
            is_call = _rust.right_mask_s(arr).reshape(arr.shape)
            return np.broadcast_to(is_call, shape).copy()
        low = np.char.lower(np.char.strip(arr.astype(str)))
        is_call = (low == "call") | (low == "c")
        is_put = (low == "put") | (low == "p")
        if not np.all(is_call | is_put):
            raise ValueError("right array must contain only call/put (or c/p)")
        return np.broadcast_to(is_call, shape).copy()
    if arr.dtype.kind == "O":
        mapped = np.empty(arr.shape, dtype=np.bool_)
        flat = arr.reshape(-1)
        out_flat = mapped.reshape(-1)
        for i, v in enumerate(flat):
            out_flat[i] = _normalize_right_scalar(str(v)) == "call"
        return np.broadcast_to(mapped, shape).copy()
    return np.broadcast_to(arr.astype(np.bool_), shape).copy()


def _broadcast_bs(spot, strike, t, rate, vol, right, dividend):
    arrays = np.broadcast_arrays(
        np.asarray(spot, dtype=np.float64),
        np.asarray(strike, dtype=np.float64),
        np.asarray(t, dtype=np.float64),
        np.asarray(rate, dtype=np.float64),
        np.asarray(vol, dtype=np.float64),
        np.asarray(dividend, dtype=np.float64),
    )
    shape = arrays[0].shape
    scalar = shape == ()
    S, K, T, R, V, Q = (np.ascontiguousarray(a.reshape(-1)) for a in arrays)
    is_call = np.ascontiguousarray(_right_mask(right, shape).reshape(-1))
    return S, K, T, R, V, Q, is_call, shape, scalar


def _bs_return(out: np.ndarray, shape: tuple[int, ...], scalar: bool):
    out = out.reshape(shape)
    return float(out) if scalar else out


def bs_price(spot: Any, strike: Any, t: Any, rate: Any, vol: Any, right: str = "call", dividend: Any = 0.0):
    """Black-Scholes European option price (broadcasts over all inputs)."""
    S, K, T, R, V, Q, is_call, shape, scalar = _broadcast_bs(spot, strike, t, rate, vol, right, dividend)
    out = _rust.options_bs_price(S, K, T, R, V, Q, is_call)
    return _bs_return(out, shape, scalar)


def bs_greeks(spot: Any, strike: Any, t: Any, rate: Any, vol: Any, right: str = "call", dividend: Any = 0.0) -> dict[str, Any]:
    """Greek letters per 1 unit of spot / vol / rate (theta per year)."""
    S, K, T, R, V, Q, is_call, shape, scalar = _broadcast_bs(spot, strike, t, rate, vol, right, dividend)
    g = _rust.options_bs_greeks(S, K, T, R, V, Q, is_call)
    out = {}
    for name in ("delta", "gamma", "vega", "theta", "rho"):
        arr = g[name].reshape(shape)
        out[name] = float(arr) if scalar else arr
    return out


def implied_volatility(
    price: Any,
    spot: Any,
    strike: Any,
    t: Any,
    rate: Any,
    right: str = "call",
    dividend: Any = 0.0,
):
    """Implied volatility from option price (NaN if no no-arbitrage solution)."""
    arrays = np.broadcast_arrays(
        np.asarray(price, dtype=np.float64),
        np.asarray(spot, dtype=np.float64),
        np.asarray(strike, dtype=np.float64),
        np.asarray(t, dtype=np.float64),
        np.asarray(rate, dtype=np.float64),
        np.asarray(dividend, dtype=np.float64),
    )
    shape = arrays[0].shape
    scalar = shape == ()
    P, S, K, T, R, Q = (np.ascontiguousarray(a.reshape(-1)) for a in arrays)
    is_call = np.ascontiguousarray(_right_mask(right, shape).reshape(-1))
    out = _rust.options_implied_vol(P, S, K, T, R, Q, is_call)
    return _bs_return(out, shape, scalar)


# --------------------------------------------------------------------------- #
# Option legs and structures
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class OptionLeg:
    """One option leg of a structure.

    ``quantity`` is signed: positive = long option, negative = short option.
    ``multiplier`` is the contract multiplier (100 for standard equity options,
    e.g. 50 for ES options). ``expiry_idx`` is the event index where the option
    expires (defaults to the last event in :func:`simulate_options`). ``vol``
    optionally overrides the Black-Scholes volatility for model-priced legs.
    """

    right: str
    strike: float
    quantity: float = 1.0
    expiry_idx: int | None = None
    multiplier: float = 100.0
    vol: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "right", _normalize_right_scalar(self.right))
        k = float(self.strike)
        if not (math.isfinite(k) and k > 0.0):
            raise ValueError("strike must be a positive finite number")
        q = float(self.quantity)
        if not math.isfinite(q) or q == 0.0:
            raise ValueError("quantity must be non-zero and finite")
        m = float(self.multiplier)
        if not (math.isfinite(m) and m > 0.0):
            raise ValueError("multiplier must be positive")
        if self.vol is not None:
            v = float(self.vol)
            if not (math.isfinite(v) and v > 0.0):
                raise ValueError("vol must be positive")
            object.__setattr__(self, "vol", v)
        object.__setattr__(self, "strike", k)
        object.__setattr__(self, "quantity", q)
        object.__setattr__(self, "multiplier", m)

    @property
    def sign(self) -> int:
        return 1 if self.quantity > 0 else -1


def _mk_legs(specs: Sequence[tuple[str, float, float]], *, expiry_idx=None, multiplier=100.0, vol=None) -> list[OptionLeg]:
    return [
        OptionLeg(right=r, strike=float(k), quantity=float(q), expiry_idx=expiry_idx, multiplier=multiplier, vol=vol)
        for r, k, q in specs
    ]


def long_call(strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("call", strike, 1.0)], **kw)


def short_call(strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("call", strike, -1.0)], **kw)


def long_put(strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("put", strike, 1.0)], **kw)


def short_put(strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("put", strike, -1.0)], **kw)


def long_straddle(strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("call", strike, 1.0), ("put", strike, 1.0)], **kw)


def short_straddle(strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("call", strike, -1.0), ("put", strike, -1.0)], **kw)


def long_strangle(put_strike: float, call_strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("put", put_strike, 1.0), ("call", call_strike, 1.0)], **kw)


def short_strangle(put_strike: float, call_strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("put", put_strike, -1.0), ("call", call_strike, -1.0)], **kw)


def bull_call_spread(long_strike: float, short_strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("call", long_strike, 1.0), ("call", short_strike, -1.0)], **kw)


def bear_call_spread(long_strike: float, short_strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("call", long_strike, -1.0), ("call", short_strike, 1.0)], **kw)


def bull_put_spread(long_strike: float, short_strike: float, **kw: Any) -> list[OptionLeg]:
    # long lower-strike put, short higher-strike put (credit spread)
    return _mk_legs([("put", long_strike, 1.0), ("put", short_strike, -1.0)], **kw)


def bear_put_spread(long_strike: float, short_strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("put", long_strike, -1.0), ("put", short_strike, 1.0)], **kw)


def iron_condor(put_long: float, put_short: float, call_short: float, call_long: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs(
        [
            ("put", put_long, 1.0),
            ("put", put_short, -1.0),
            ("call", call_short, -1.0),
            ("call", call_long, 1.0),
        ],
        **kw,
    )


def collar(long_put_strike: float, short_call_strike: float, **kw: Any) -> list[OptionLeg]:
    return _mk_legs([("put", long_put_strike, 1.0), ("call", short_call_strike, -1.0)], **kw)


def _normalize_legs(legs: Sequence[OptionLeg | dict[str, Any]]) -> list[OptionLeg]:
    out: list[OptionLeg] = []
    for leg in legs:
        if isinstance(leg, OptionLeg):
            out.append(leg)
        elif isinstance(leg, dict):
            out.append(OptionLeg(**leg))
        else:
            raise TypeError(f"invalid option leg: {leg!r}")
    if not out:
        raise ValueError("at least one option leg is required")
    return out


def _intrinsic_scalar(spot: float, strike: float, right: str) -> float:
    if right == "call":
        return max(spot - strike, 0.0)
    return max(strike - spot, 0.0)


def expiry_payoff(
    legs: Sequence[OptionLeg | dict[str, Any]],
    spot: Any,
    *,
    premiums: Sequence[Any] | None = None,
) -> Any:
    """Expiry payoff (or net PnL when ``premiums`` are given) of a leg set.

    Returns ``sum(quantity * multiplier * (intrinsic - premium))`` over legs.
    ``spot`` may be a scalar or array; ``premiums`` is a sequence of scalars or
    arrays matching ``legs``.
    """
    legs_n = _normalize_legs(legs)
    s = np.asarray(spot, dtype=np.float64)
    scalar = s.shape == ()
    s_arr = np.atleast_1d(s)
    prem_seq = None if premiums is None else list(premiums)
    if prem_seq is not None and len(prem_seq) != len(legs_n):
        raise ValueError("premiums length must match legs length")
    if _rust.backend() == "rust" and hasattr(_rust, "options_expiry_payoff"):
        native = _rust.options_expiry_payoff(
            s_arr,
            [leg.strike for leg in legs_n],
            [leg.right == "call" for leg in legs_n],
            [leg.quantity for leg in legs_n],
            [leg.multiplier for leg in legs_n],
            prem_seq,
        )
        if native is not None:
            out_arr = native.reshape(s.shape if scalar else s.shape)
            return float(out_arr.reshape(-1)[0]) if scalar else out_arr
    total = np.zeros_like(s_arr)
    for i, leg in enumerate(legs_n):
        if leg.right == "call":
            intrinsic = np.maximum(s_arr - leg.strike, 0.0)
        else:
            intrinsic = np.maximum(leg.strike - s_arr, 0.0)
        val = intrinsic
        if prem_seq is not None:
            p = np.asarray(prem_seq[i], dtype=np.float64)
            val = intrinsic - p
        total = total + val * leg.quantity * leg.multiplier
    return float(total[0]) if scalar else total.reshape(s.shape)


# Backwards-friendly alias
option_payoff = expiry_payoff


# --------------------------------------------------------------------------- #
# Backtester
# --------------------------------------------------------------------------- #
@dataclass
class _OptionTrade:
    entry_idx: int
    exit_idx: int
    exit_reason: str
    entry_value: float
    exit_value: float
    fees: float
    pnl: float


class OptionResult(Result):
    """Result of an options backtest (standard Result + options trade log)."""

    _REASON_MAP = {1: "signal", 2: "expiry", 3: "end_of_data"}

    def __init__(self, *args: Any, option_trades: list[dict[str, Any]] | None = None,
                 option_arrays: dict[str, Any] | None = None,
                 timestamps: np.ndarray | None = None, legs: list[OptionLeg] | None = None,
                 **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._option_arrays = dict(option_arrays) if option_arrays is not None else None
        self._option_trades_cache: list[dict[str, Any]] | None = (
            list(option_trades) if option_trades is not None else None
        )
        self.timestamps = timestamps
        self.legs = list(legs or [])

    @property
    def option_trades(self) -> list[dict[str, Any]]:
        if self._option_trades_cache is None:
            cols = self._option_columns()
            self._option_trades_cache = self._columns_to_rows(cols) if cols is not None else []
        return self._option_trades_cache

    @option_trades.setter
    def option_trades(self, value: list[dict[str, Any]] | None) -> None:
        self._option_trades_cache = list(value) if value is not None else None

    def _option_columns(self) -> dict[str, np.ndarray] | None:
        oa = self._option_arrays
        if oa is None:
            return None
        entry_idx = np.asarray(oa["entry_idx"], dtype=np.int64)
        exit_idx = np.asarray(oa["exit_idx"], dtype=np.int64)
        n_tr = int(entry_idx.shape[0])
        reason = np.asarray(oa["reason"], dtype=np.int64)
        if n_tr == 0:
            reason_arr = np.empty(0, dtype=object)
        elif int(reason.min()) >= 1 and int(reason.max()) <= 3:
            lut = np.array([None, "signal", "expiry", "end_of_data"], dtype=object)
            reason_arr = lut[reason]
        else:
            reason_arr = np.array([self._REASON_MAP.get(int(r), str(int(r))) for r in reason], dtype=object)
        cols: dict[str, np.ndarray] = {
            "trade": np.arange(1, n_tr + 1, dtype=np.int64),
            "entry_idx": entry_idx,
            "exit_idx": exit_idx,
            "exit_reason": reason_arr,
            "entry_value": np.asarray(oa["entry_value"], dtype=np.float64),
            "exit_value": np.asarray(oa["exit_value"], dtype=np.float64),
            "fees": np.asarray(oa["fees"], dtype=np.float64),
            "pnl": np.asarray(oa["pnls"], dtype=np.float64),
        }
        ts = self.timestamps
        if ts is not None:
            ts_a = np.asarray(ts, dtype=np.int64).reshape(-1)
            if n_tr == 0:
                cols["entry_ts"] = np.empty(0, dtype=np.int64)
                cols["exit_ts"] = np.empty(0, dtype=np.int64)
                cols["duration_ns"] = np.empty(0, dtype=np.int64)
            elif (int(entry_idx.min()) >= 0 and int(entry_idx.max()) < len(ts_a)
                  and int(exit_idx.min()) >= 0 and int(exit_idx.max()) < len(ts_a)):
                ets = ts_a[entry_idx]
                xrs = ts_a[exit_idx]
                cols["entry_ts"] = ets
                cols["exit_ts"] = xrs
                cols["duration_ns"] = xrs - ets
        return cols

    def trades(self, *, pandas: bool = True):
        cols = self._option_columns()
        if cols is not None:
            if pandas:
                try:
                    import pandas as pd

                    return pd.DataFrame(cols)
                except ImportError:  # pragma: no cover
                    pass
            return self._columns_to_rows(cols)
        rows = [dict(r) for r in self.option_trades]
        if pandas:
            try:
                import pandas as pd

                return pd.DataFrame(rows)
            except ImportError:  # pragma: no cover
                pass
        return rows


def simulate_options(
    legs: Sequence[OptionLeg | dict[str, Any]],
    spot: Any,
    entry_signal: Any = None,
    exit_signal: Any = None,
    *,
    timestamps: Any = None,
    day_end: Any = None,
    premiums: Sequence[Any] | np.ndarray | None = None,
    rate: float = 0.0,
    dividend: float = 0.0,
    default_vol: float | None = 0.20,
    time_to_expiry: Any = None,
    periods_per_year: float = 252.0,
    contracts: float = 1.0,
    fee_per_contract: float = 0.0,
    slippage_frac: float = 0.0,
    init_cash: float = 100_000.0,
    latency_events: int = 0,
    name: str = "options",
) -> OptionResult:
    """Backtest a multi-leg option structure over an underlying price series.

    Entry/exit signals at event ``i`` execute at ``i + 1 + latency_events``
    (no same-event lookahead). A structure auto-settles at expiry (intrinsic,
    no premium slippage, exit fee applied); an open position at the end of data
    is marked out at the last modelled premium (``end_of_data``). Equity is
    marked to market using the raw option premiums; entry/exit fills apply
    adverse ``slippage_frac`` and ``fee_per_contract`` per leg side.
    """
    legs_n = _normalize_legs(legs)
    s = np.asarray(spot, dtype=np.float64).reshape(-1)
    n = len(s)
    if n == 0:
        raise ValueError("spot must contain at least one price")
    if not np.all(np.isfinite(s)) or np.any(s <= 0.0):
        raise ValueError("spot prices must be finite and positive")
    if not (math.isfinite(float(contracts)) and float(contracts) > 0.0):
        raise ValueError("contracts must be positive")
    if not (math.isfinite(float(init_cash)) and float(init_cash) > 0.0):
        raise ValueError("init_cash must be positive")
    if float(periods_per_year) <= 0.0:
        raise ValueError("periods_per_year must be positive")
    if float(slippage_frac) < 0.0 or float(fee_per_contract) < 0.0:
        raise ValueError("slippage_frac and fee_per_contract must be non-negative")
    if int(latency_events) < 0:
        raise ValueError("latency_events must be >= 0")

    # normalize signals
    if entry_signal is None:
        ent = np.zeros(n, dtype=np.bool_)
        ent[0] = True
    else:
        ent = np.asarray(entry_signal, dtype=np.bool_).reshape(-1)
        if len(ent) != n:
            raise ValueError("entry_signal length must match spot")
    if exit_signal is None:
        ext = np.zeros(n, dtype=np.bool_)
    else:
        ext = np.asarray(exit_signal, dtype=np.bool_).reshape(-1)
        if len(ext) != n:
            raise ValueError("exit_signal length must match spot")

    # resolve per-leg expiry
    expiries = []
    for leg in legs_n:
        e = (n - 1) if leg.expiry_idx is None else int(leg.expiry_idx)
        if e < 0 or e >= n:
            raise ValueError(f"expiry_idx {e} out of range [0, {n})")
        expiries.append(e)
    max_expiry = max(expiries)

    # resolve per-leg premium paths
    prem_list: list[np.ndarray] = []
    prem_arr_model = None
    if premiums is not None:
        if isinstance(premiums, np.ndarray) and premiums.ndim == 1 and len(legs_n) == 1:
            prem_arr = [premiums]
        elif isinstance(premiums, np.ndarray) and premiums.ndim == 2:
            if premiums.shape[0] != len(legs_n) or premiums.shape[1] != n:
                raise ValueError("premiums must have shape (n_legs, n_events)")
            prem_arr = [premiums[k] for k in range(len(legs_n))]
        else:
            prem_list_input = list(premiums)
            if len(prem_list_input) != len(legs_n):
                raise ValueError("premiums must have one series per leg")
            prem_arr = prem_list_input
        prepared = None
        if hasattr(_rust, "options_prepare_premiums") and hasattr(_rust.load_library(), "kbt_options_prepare_premiums"):
            prepared = _rust.options_prepare_premiums(
                [prem_arr[k] for k in range(len(legs_n))], s,
                [leg.strike for leg in legs_n],
                [leg.right == "call" for leg in legs_n], expiries,
            )
        if prepared is not None:
            prem_arr_model = prepared
        else:
            for k, leg in enumerate(legs_n):
                arr = np.broadcast_to(np.asarray(prem_arr[k], dtype=np.float64), (n,)).copy()
                if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
                    raise ValueError("premiums must be finite and non-negative")
                e = expiries[k]
                iv = _intrinsic_scalar(float(s[e]), leg.strike, leg.right)
                arr[e:] = iv
                prem_list.append(arr)
    else:
        t_arr = None
        if time_to_expiry is not None:
            t_arr = np.broadcast_to(np.asarray(time_to_expiry, dtype=np.float64), (n,)).copy()
        vols = []
        for k, leg in enumerate(legs_n):
            vol = leg.vol if leg.vol is not None else default_vol
            if vol is None:
                raise ValueError(f"leg {k}: vol is None and default_vol is None and no premiums given")
            vols.append(float(vol))
        prem_arr_model = None
        if hasattr(_rust.load_library(), "kbt_options_model_prices"):
            is_call_legs = [leg.right == "call" for leg in legs_n]
            model = _rust.options_model_prices(
                s, [leg.strike for leg in legs_n], is_call_legs, vols,
                expiries, float(rate), float(dividend), float(periods_per_year),
                t_arr,
            )
            prem_arr_model = np.ascontiguousarray(model, dtype=np.float64)
        else:
            for k, leg in enumerate(legs_n):
                vol = vols[k]
                if t_arr is None:
                    t_leg = np.maximum((float(expiries[k]) - np.arange(n, dtype=np.float64)) / float(periods_per_year), 0.0)
                else:
                    t_leg = t_arr
                arr = np.asarray(
                    bs_price(s, leg.strike, t_leg, float(rate), float(vol), leg.right, float(dividend)),
                    dtype=np.float64,
                ).reshape(n)
                e = expiries[k]
                iv = _intrinsic_scalar(float(s[e]), leg.strike, leg.right)
                arr[e:] = iv
                prem_list.append(arr)

    # fee per leg side (per structure instance)
    leg_fee = [float(fee_per_contract) * abs(float(leg.quantity)) * float(contracts) for leg in legs_n]
    total_fee_one_side = float(sum(leg_fee))
    signs = [leg.sign for leg in legs_n]
    qty_abs = [abs(float(leg.quantity)) * float(contracts) for leg in legs_n]
    mults = [float(leg.multiplier) for leg in legs_n]

    # day boundaries
    if day_end is not None:
        de = np.asarray(day_end, dtype=np.int64).reshape(-1)
        if len(de) == 0:
            de = np.array([n - 1], dtype=np.int64)
        if np.any(de < 0) or np.any(de >= n) or np.any(np.diff(de) <= 0):
            raise ValueError("day_end must be strictly increasing indices in [0, n)")
        if de[-1] != n - 1:
            de = np.append(de, n - 1)
        de = np.ascontiguousarray(de, dtype=np.int64)
    elif timestamps is not None:
        ts = np.asarray(timestamps, dtype=np.int64).reshape(-1)
        if len(ts) != n:
            raise ValueError("timestamps length must match spot")
        days = ts // 86_400_000_000_000
        changes = np.flatnonzero(days[1:] != days[:-1]) + 1
        de = np.append(changes, n - 1).astype(np.int64)
    else:
        de = np.array([n - 1], dtype=np.int64)

    ts_arr = np.asarray(timestamps, dtype=np.int64).reshape(-1) if timestamps is not None else None
    if ts_arr is not None and len(ts_arr) != n:
        raise ValueError("timestamps length must match spot")

    if prem_arr_model is not None:
        prem_arr = prem_arr_model
    else:
        prem_arr = np.ascontiguousarray(np.stack(prem_list, axis=0))
    outs = _rust.options_simulate(
        prem_arr, signs, qty_abs, mults, np.asarray(expiries, dtype=np.int64),
        ent.astype(np.uint8), ext.astype(np.uint8), de,
        float(init_cash), float(total_fee_one_side), float(slippage_frac),
        int(latency_events),
    )
    n_trades = int(outs["n_trades"])
    option_arrays = {
        "entry_idx": np.asarray(outs["entry_idx"], dtype=np.int64),
        "exit_idx": np.asarray(outs["exit_idx"], dtype=np.int64),
        "reason": np.asarray(outs["reason"], dtype=np.int64),
        "entry_value": np.round(np.asarray(outs["entry_value"], dtype=np.float64), 6),
        "exit_value": np.round(np.asarray(outs["exit_value"], dtype=np.float64), 6),
        "fees": np.round(np.asarray(outs["fees"], dtype=np.float64), 6),
        "pnls": np.round(np.asarray(outs["pnls"], dtype=np.float64), 6),
    }
    pnls = option_arrays["pnls"]
    return OptionResult(
        name=name,
        params={"legs": len(legs_n), "contracts": float(contracts)},
        day_eq=outs["day_eq"],
        pnls=pnls,
        n_trades=n_trades,
        max_drawdown_pct=float(outs["max_drawdown_pct"]),
        max_drawdown_duration_bars=int(outs["max_drawdown_duration_bars"]),
        init_cash=float(init_cash),
        day_labels=None,
        n_bars=n,
        option_arrays=option_arrays,
        timestamps=ts_arr,
        legs=legs_n,
    )

