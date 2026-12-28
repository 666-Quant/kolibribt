"""Strategy builder, results and sweeps for KolibriBT."""

from __future__ import annotations

import ast
import itertools
import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable, Sequence

import numpy as np

import kolibribt as kbt
from . import io as _io
from . import metrics as _metrics
from . import validation as _val
from .rules import CompiledExpression, RuleError, compile_expression
from ._adv import simulate_advanced
from . import _rust

REASON_LABELS = {1: "stop", 2: "take_profit", 3: "signal", 4: "time", 5: "end_of_data", 6: "take_profit_partial"}

__all__ = ["Strategy", "Result", "SweepResult", "WalkForwardResult", "from_signals"]


def _to_bits(mask: np.ndarray) -> np.ndarray:
    return kbt.to_bits(mask)


def _n_params_for_rule(expr: str, columns: Iterable[str], param_names: Iterable[str]) -> CompiledExpression:
    return compile_expression(expr, columns, param_names)


class Result:
    """Output of a single backtest run."""

    def __init__(
        self,
        *,
        name: str,
        params: dict[str, Any],
        day_eq: np.ndarray,
        pnls: np.ndarray,
        n_trades: int,
        max_drawdown_pct: float,
        max_drawdown_duration_bars: int,
        init_cash: float,
        day_labels: Sequence[str] | None = None,
        n_bars: int = 0,
        extra: dict[str, Any] | None = None,
        trade_arrays: dict[str, np.ndarray] | None = None,
        symbol: str | None = None,
    ) -> None:
        self.name = name
        self.params = dict(params)
        self.day_eq = np.asarray(day_eq, dtype=np.float64).reshape(-1)
        self.pnls = np.asarray(pnls, dtype=np.float64).reshape(-1)
        self.n_trades = int(n_trades)
        self.max_drawdown_pct = float(max_drawdown_pct)
        self.max_drawdown_duration_bars = int(max_drawdown_duration_bars)
        self.init_cash = float(init_cash)
        self.day_labels = list(day_labels) if day_labels is not None else None
        self.n_bars = int(n_bars)
        self.extra = dict(extra or {})
        self.trade_arrays = trade_arrays
        self.symbol = symbol
        self._stats: dict[str, Any] | None = None

    def stats(self) -> dict[str, Any]:
        if self._stats is None:
            st = _metrics.stats(
                self.day_eq,
                self.pnls,
                day_labels=self.day_labels,
                max_drawdown_pct=self.max_drawdown_pct,
                max_drawdown_duration_bars=self.max_drawdown_duration_bars,
            )
            st["params"] = dict(self.params)
            self._stats = st
        return self._stats

    def equity(self, *, pandas: bool = True):
        """Normalised equity curve (pandas Series if pandas is installed)."""
        if pandas:
            try:
                import pandas as pd

                idx = self.day_labels if self.day_labels and len(self.day_labels) == len(self.day_eq) else None
                return pd.Series(self.day_eq, index=idx, name="equity")
            except ImportError:  # pragma: no cover
                pass
        return self.day_eq.copy()

    def returns(self, *, pandas: bool = True):
        """Daily simple returns of the equity curve."""
        r = _metrics.daily_returns(self.day_eq, base=1.0)
        if pandas:
            try:
                import pandas as pd

                idx = self.day_labels if self.day_labels and len(self.day_labels) == len(r) else None
                return pd.Series(r, index=idx, name="return")
            except ImportError:  # pragma: no cover
                pass
        return r

    def drawdown(self, *, pandas: bool = True):
        """Drawdown percentage series of the day-end equity curve."""
        eq = self.day_eq
        peak = np.maximum.accumulate(eq) if len(eq) else eq
        dd = (eq / peak - 1.0) * 100.0 if len(eq) else eq
        if pandas:
            try:
                import pandas as pd

                idx = self.day_labels if self.day_labels and len(self.day_labels) == len(dd) else None
                return pd.Series(dd, index=idx, name="drawdown_pct")
            except ImportError:  # pragma: no cover
                pass
        return dd

    def _trade_columns(self) -> dict[str, np.ndarray] | None:
        """Columnar embedded trade log, or ``None`` when not recorded."""
        ta = self.trade_arrays
        n_tr = len(self.pnls)
        if ta is None or n_tr != len(ta.get("entry_idx", ())):
            return None
        side = np.asarray(ta["side"])
        reason = np.asarray(ta["reason"])
        entry_idx = np.asarray(ta["entry_idx"], dtype=np.int64)
        exit_idx = np.asarray(ta["exit_idx"], dtype=np.int64)
        if n_tr == 0:
            reason_arr = np.empty(0, dtype=object)
        elif int(reason.min()) >= 0 and int(reason.max()) <= 6:
            lut = np.array([REASON_LABELS.get(i, str(i)) for i in range(7)], dtype=object)
            reason_arr = lut[reason]
        else:
            reason_arr = np.array([REASON_LABELS.get(int(r), str(int(r))) for r in reason], dtype=object)
        if ta.get("symbol") is not None:
            syms = np.asarray(ta["symbol"], dtype=object)
        else:
            syms = np.full(n_tr, self.symbol, dtype=object)
        return {
            "trade": np.arange(1, n_tr + 1, dtype=np.int64),
            "symbol": syms,
            "side": np.where(side > 0, "long", "short"),
            "entry_idx": entry_idx,
            "exit_idx": exit_idx,
            "entry_price": np.asarray(ta["entry_price"], dtype=np.float64),
            "exit_price": np.asarray(ta["exit_price"], dtype=np.float64),
            "reason": reason_arr,
            "bars_held": exit_idx - entry_idx,
            "pnl": np.asarray(self.pnls, dtype=np.float64),
        }

    @staticmethod
    def _columns_to_rows(cols: dict[str, np.ndarray]) -> list[dict[str, Any]]:
        keys = list(cols.keys())
        if keys == ["trade", "symbol", "side", "entry_idx", "exit_idx", "entry_price",
                    "exit_price", "reason", "bars_held", "pnl"]:
            a, b, c, d, e, f, g, h, i, j = (np.asarray(cols[k]).tolist() for k in keys)
            return [
                {"trade": t, "symbol": sy, "side": sd, "entry_idx": ei, "exit_idx": xi,
                 "entry_price": ep, "exit_price": xp, "reason": rs, "bars_held": bh, "pnl": p}
                for t, sy, sd, ei, xi, ep, xp, rs, bh, p in zip(a, b, c, d, e, f, g, h, i, j)
            ]
        if keys == ["trade", "symbol", "side", "entry_idx", "exit_idx", "entry_price",
                    "exit_price", "reason", "bars_held", "pnl", "entry_ts", "exit_ts", "duration_ns"]:
            a, b, c, d, e, f, g, h, i, j, k1, l1, m1 = (np.asarray(cols[k]).tolist() for k in keys)
            return [
                {"trade": t, "symbol": sy, "side": sd, "entry_idx": ei, "exit_idx": xi,
                 "entry_price": ep, "exit_price": xp, "reason": rs, "bars_held": bh, "pnl": p,
                 "entry_ts": ets, "exit_ts": xts, "duration_ns": dur}
                for t, sy, sd, ei, xi, ep, xp, rs, bh, p, ets, xts, dur in zip(
                    a, b, c, d, e, f, g, h, i, j, k1, l1, m1)
            ]
        if keys == ["trade", "entry_idx", "exit_idx", "exit_reason", "entry_value",
                    "exit_value", "fees", "pnl"]:
            a, b, c, d, e, f, g, h = (np.asarray(cols[k]).tolist() for k in keys)
            return [
                {"trade": t, "entry_idx": ei, "exit_idx": xi, "exit_reason": er,
                 "entry_value": ev, "exit_value": xv, "fees": fe, "pnl": p}
                for t, ei, xi, er, ev, xv, fe, p in zip(a, b, c, d, e, f, g, h)
            ]
        if keys == ["trade", "entry_idx", "exit_idx", "exit_reason", "entry_value",
                    "exit_value", "fees", "pnl", "entry_ts", "exit_ts", "duration_ns"]:
            a, b, c, d, e, f, g, h, i, j, k1 = (np.asarray(cols[k]).tolist() for k in keys)
            return [
                {"trade": t, "entry_idx": ei, "exit_idx": xi, "exit_reason": er,
                 "entry_value": ev, "exit_value": xv, "fees": fe, "pnl": p,
                 "entry_ts": ets, "exit_ts": xts, "duration_ns": dur}
                for t, ei, xi, er, ev, xv, fe, p, ets, xts, dur in zip(
                    a, b, c, d, e, f, g, h, i, j, k1)
            ]
        vals = [np.asarray(cols[k]).tolist() for k in keys]
        return [dict(zip(keys, row)) for row in zip(*vals)]

    def _trade_preview_rows(self, limit: int = 50) -> list[dict[str, Any]]:
        """First ``limit`` trade rows without materialising a huge full table."""
        limit = max(0, int(limit))
        ta = self.trade_arrays
        n_tr = len(self.pnls)
        if ta is None or n_tr != len(ta.get("entry_idx", ())) or limit >= n_tr:
            return self.trades(pandas=False)[:limit]
        m = limit
        side = np.asarray(ta["side"][:m])
        reason = np.asarray(ta["reason"][:m])
        entry_idx = np.asarray(ta["entry_idx"][:m], dtype=np.int64).tolist()
        exit_idx = np.asarray(ta["exit_idx"][:m], dtype=np.int64).tolist()
        entry_price = np.asarray(ta["entry_price"][:m], dtype=np.float64).tolist()
        exit_price = np.asarray(ta["exit_price"][:m], dtype=np.float64).tolist()
        pnls = np.asarray(self.pnls[:m], dtype=np.float64).tolist()
        if ta.get("symbol") is not None:
            syms = np.asarray(ta["symbol"], dtype=object)[:m].tolist()
        else:
            syms = [self.symbol] * m
        ts = getattr(self, "timestamps", None)
        rows: list[dict[str, Any]] = []
        for i in range(m):
            si = int(side[i])
            ri = int(reason[i])
            ei = int(entry_idx[i])
            xi = int(exit_idx[i])
            row: dict[str, Any] = {
                "trade": i + 1,
                "symbol": syms[i],
                "side": "long" if si > 0 else "short",
                "entry_idx": ei,
                "exit_idx": xi,
                "entry_price": float(entry_price[i]),
                "exit_price": float(exit_price[i]),
                "reason": REASON_LABELS.get(ri, str(ri)),
                "bars_held": xi - ei,
                "pnl": float(pnls[i]),
            }
            if ts is not None:
                ts_a = np.asarray(ts, dtype=np.int64).reshape(-1)
                if 0 <= ei < len(ts_a):
                    row["entry_ts"] = int(ts_a[ei])
                if 0 <= xi < len(ts_a):
                    row["exit_ts"] = int(ts_a[xi])
                if "entry_ts" in row and "exit_ts" in row:
                    row["duration_ns"] = int(row["exit_ts"] - row["entry_ts"])
            rows.append(row)
        return rows

    def trades(self, *, pandas: bool = True):
        """Closed trades as a DataFrame (or list of dicts).

        When the run recorded a trade log the frame contains entry/exit bar
        indices, prices, side, exit reason and bars held; otherwise only PnLs.
        """
        cols = self._trade_columns()
        if cols is not None:
            if pandas:
                try:
                    import pandas as pd

                    return pd.DataFrame(cols)
                except ImportError:  # pragma: no cover - optional pandas
                    pass
            return self._columns_to_rows(cols)
        rows = [{"trade": i + 1, "pnl": float(p)} for i, p in enumerate(self.pnls)]
        if pandas:
            try:
                import pandas as pd

                return pd.DataFrame(rows)
            except ImportError:  # pragma: no cover
                pass
        return rows

    def summary(self) -> str:
        """One-line formatted summary of the main statistics."""
        st = self.stats()
        return (
            f"{self.name} | trades={st.get('trades')} | sharpe={st.get('net_sharpe')} | "
            f"return%={st.get('net_return_pct')} | PF={st.get('profit_factor')} | "
            f"DD%={st.get('max_drawdown_pct')} | win%={(st.get('win_rate') or 0) * 100:.1f}"
        )

    def export(self, directory: str, *, include_html: bool = True) -> dict[str, str]:
        """Export equity/trades/stats (parquet/json/csv) and tearsheet to a folder."""
        import json
        import os

        os.makedirs(directory, exist_ok=True)
        out: dict[str, str] = {}
        stats_path = os.path.join(directory, "stats.json")
        with open(stats_path, "w", encoding="utf-8") as fh:
            json.dump({"name": self.name, "params": self.params, "stats": self.stats()}, fh, indent=2, default=str)
        out["stats"] = stats_path
        try:
            eq_df = self.equity(pandas=True)
            if hasattr(eq_df, "to_frame"):
                eq_path = os.path.join(directory, "equity.parquet")
                eq_df.to_frame("equity").to_parquet(eq_path)
                out["equity"] = eq_path
            tr_df = self.trades(pandas=True)
            if hasattr(tr_df, "to_parquet"):
                tr_path = os.path.join(directory, "trades.parquet")
                tr_df.to_parquet(tr_path)
                out["trades"] = tr_path
        except Exception:  # pragma: no cover - optional pandas/pyarrow
            pass
        if include_html:
            html_path = os.path.join(directory, "tearsheet.html")
            with open(html_path, "w", encoding="utf-8") as fh:
                fh.write(self.to_html())
            out["html"] = html_path
        return out

    def monthly_returns(self):
        return _metrics.monthly_returns(self.day_eq, self.day_labels)

    def drawdowns_table(self):
        """Drawdown episodes sorted by depth (list of dicts, or DataFrame)."""
        rows = _metrics.drawdowns_table(self.day_eq, self.day_labels)
        try:
            import pandas as pd

            return pd.DataFrame(rows)
        except ImportError:  # pragma: no cover
            return rows

    def validation_report(
        self,
        *,
        n_trials: int = 1,
        var_sr: float = 0.0,
        n_paths: int = 1000,
        block_days: int | None = None,
        seed: int = 42,
        benchmark_returns: Any = None,
    ) -> dict[str, Any]:
        """Monte Carlo + Deflated Sharpe + optional benchmark alpha/beta."""
        rets = _metrics.daily_returns(self.day_eq, base=1.0)
        rep: dict[str, Any] = {
            "summary": self.stats(),
            "monte_carlo": _val.monte_carlo(
                rets, is_returns=True, n_paths=n_paths, block_days=block_days, seed=seed
            ),
            "dsr": _val.deflated_sharpe_ratio(rets, n_trials=n_trials, var_sr=var_sr),
        }
        if benchmark_returns is not None:
            rep["benchmark"] = _metrics.alpha_beta(rets, benchmark_returns)
        return rep

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "params": dict(self.params),
            "stats": self.stats(),
            "n_bars": self.n_bars,
            "day_eq": self.day_eq.tolist(),
            "day_labels": self.day_labels,
            "pnls": self.pnls.tolist(),
        }

    def plot(self, **kwargs):
        from . import plotting

        return plotting.plot_tearsheet(self, **kwargs)

    def to_html(self, path: str | None = None) -> str:
        from . import report

        html = report.tearsheet_html(self)
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(html)
        return html

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        st = self.stats()
        return (
            f"Result({self.name!r}, trades={self.n_trades}, "
            f"net_sharpe={st.get('net_sharpe')}, net_return_pct={st.get('net_return_pct')}, "
            f"max_drawdown_pct={st.get('max_drawdown_pct')})"
        )


class SweepResult:
    """Collection of results for a parameter grid."""

    def __init__(self, results: list[Result], param_names: Sequence[str], grid: dict[str, list[Any]]):
        self.results = results
        self.param_names = list(param_names)
        self.grid = {k: list(v) for k, v in grid.items()}

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self):
        return iter(self.results)

    def _ensure_stats(self) -> None:
        """Compute uncached Result.stats() dicts, batching through Rust when possible."""
        missing = [r for r in self.results if r._stats is None]
        if not missing:
            return
        if len(missing) > 1 and hasattr(_rust, "metric_stats_batch") and hasattr(_rust.load_library(), "kbt_metric_stats_batch"):
            eligible = []
            eqs = []
            pnls = []
            for r in missing:
                eq = np.asarray(r.day_eq, dtype=np.float64)
                if eq.ndim == 1 and eq.flags.c_contiguous and eq.size > 0 and r.pnls.flags.c_contiguous:
                    eligible.append(r)
                    eqs.append(eq)
                    pnls.append(np.asarray(r.pnls, dtype=np.float64))
            if eligible:
                raw = _rust.metric_stats_batch(eqs, pnls)
                if raw is not None:
                    for r, row in zip(eligible, raw):
                        st = _metrics._stats_from_bundle(
                            row, int(len(r.day_eq)),
                            max_drawdown_pct=r.max_drawdown_pct,
                            max_drawdown_duration_bars=r.max_drawdown_duration_bars,
                        )
                        st["params"] = dict(r.params)
                        r._stats = st
        for r in missing:
            if r._stats is None:
                r.stats()

    def to_records(self) -> list[dict[str, Any]]:
        self._ensure_stats()
        rows = []
        for r in self.results:
            st = r.stats()
            row: dict[str, Any] = {
                "name": r.name,
                **{f"param_{k}": v for k, v in r.params.items()},
                **{k: v for k, v in st.items() if k != "params"},
            }
            rows.append(row)
        return rows

    def to_dataframe(self):
        try:
            import pandas as pd

            return pd.DataFrame(self.to_records())
        except ImportError:  # pragma: no cover
            return self.to_records()

    def best(self, metric: str = "net_sharpe", *, minimize: bool = False) -> Result | None:
        if not self.results:
            return None
        self._ensure_stats()
        def key(r: Result):
            v = r.stats().get(metric)
            if v is None:
                return float("inf") if minimize else float("-inf")
            return float(v)
        return min(self.results, key=key) if minimize else max(self.results, key=key)

    def heatmap(self, x: str, y: str, metric: str = "net_sharpe"):
        self._ensure_stats()
        xs = self.grid.get(x, [])
        ys = self.grid.get(y, [])
        grid = {xv: {} for xv in xs}
        for r in self.results:
            xv = r.params.get(x)
            yv = r.params.get(y)
            if xv is None or yv is None:
                continue
            grid.setdefault(xv, {})[yv] = r.stats().get(metric)
        try:
            import pandas as pd

            return pd.DataFrame([[grid[xv].get(yv) for xv in xs] for yv in ys], index=ys, columns=xs)
        except ImportError:  # pragma: no cover
            return grid

    def top(self, n: int = 10, metric: str = "net_sharpe", *, minimize: bool = False) -> list[Result]:
        self._ensure_stats()
        return sorted(
            self.results,
            key=lambda r: (
                float(r.stats().get(metric) if r.stats().get(metric) is not None else (-1e18 if minimize else -1e18))
            ),
            reverse=not minimize,
        )[: int(n)]


    def _row_key(self, r: Result) -> tuple:
        return tuple(r.params.get(k) for k in self.param_names)

    def robustness(self, metric: str = "net_sharpe") -> list[dict[str, Any]]:
        """Plateau score: mean metric of self + immediate grid neighbours."""
        if not self.results:
            return []
        self._ensure_stats()
        results = self.results
        keys = [self._row_key(r) for r in results]
        idx_map: dict[tuple, int] = {k: i for i, k in enumerate(keys)}
        vals = [r.stats().get(metric) for r in results]
        grid_pos = {
            name: {v: pos for pos, v in enumerate(self.grid.get(name, []))}
            for name in self.param_names
        }
        rows: list[dict[str, Any]] = []
        for i, r in enumerate(results):
            v = vals[i]
            key = keys[i]
            nb_vals: list[float] = []
            for dim, name in enumerate(self.param_names):
                gpos = grid_pos[name]
                if key[dim] not in gpos:
                    continue
                pos = gpos[key[dim]]
                gvals = self.grid.get(name, [])
                for delta in (-1, 1):
                    nj = pos + delta
                    if 0 <= nj < len(gvals):
                        nk = list(key)
                        nk[dim] = gvals[nj]
                        j = idx_map.get(tuple(nk))
                        if j is not None and vals[j] is not None:
                            nb_vals.append(float(vals[j]))
            self_v = float(v) if v is not None else None
            nb_mean = float(np.mean(nb_vals)) if nb_vals else None
            pool = ([self_v] if self_v is not None else []) + nb_vals
            score = float(np.mean(pool)) if pool else None
            rows.append(
                {
                    "params": dict(r.params),
                    **{f"param_{k}": r.params.get(k) for k in self.param_names},
                    "metric": self_v,
                    "neighbor_mean": nb_mean,
                    "plateau_score": score,
                    "n_neighbors": len(nb_vals),
                }
            )
        rows.sort(key=lambda x: (x["plateau_score"] is not None, x["plateau_score"] or float("-inf")), reverse=True)
        return rows

    def top_configs(self, n: int = 10, metric: str = "net_sharpe", *, by: str = "metric") -> list[dict[str, Any]]:
        """Top parameter combos by metric or plateau score (``by='plateau'``)."""
        if self.results:
            self._ensure_stats()
        if by == "plateau":
            rows = self.robustness(metric)
        else:
            rows = []
            for r in self.results:
                mv = r.stats().get(metric)
                rows.append({
                    "params": dict(r.params),
                    **{f"param_{k}": r.params.get(k) for k in self.param_names},
                    "metric": mv,
                })
            rows.sort(key=lambda x: (x["metric"] is not None, x["metric"] if x["metric"] is not None else float("-inf")), reverse=True)
        return rows[: int(n)]

    def validation_report(
        self,
        *,
        metric: str = "net_sharpe",
        n_splits: int = 10,
        max_combos: int = 256,
        purge_days: int = 0,
        embargo_days: int = 0,
        seed: int = 42,
    ) -> dict[str, Any]:
        """PBO (CSCV) across the sweep's daily return matrix + DSR of the best result."""
        if not self.results:
            return {"pbo": None, "note": "empty sweep"}
        self._ensure_stats()
        ln = min(len(r.day_eq) for r in self.results)
        mat = None
        if (hasattr(_rust, "metric_daily_returns_matrix")
                and hasattr(_rust.load_library(), "kbt_metric_daily_returns_matrix")
                and all(np.asarray(r.day_eq, dtype=np.float64).flags.c_contiguous for r in self.results)):
            mat = _rust.metric_daily_returns_matrix([r.day_eq for r in self.results], ln, 1.0)
        if mat is None:
            rets = [_metrics.daily_returns(r.day_eq, base=1.0) for r in self.results]
            mat = np.stack([x[:ln] for x in rets], axis=1)
        pbo = _val.pbo_cscv(
            mat, n_splits=n_splits, purge_days=purge_days,
            embargo_days=embargo_days, max_combos=max_combos, seed=seed,
        )
        per_trial = None
        if hasattr(_rust, "val_column_sharpes") and hasattr(_rust.load_library(), "kbt_val_column_sharpes"):
            per_trial = _rust.val_column_sharpes(mat)
        if per_trial is None:
            per_trial = []
            for j in range(mat.shape[1]):
                col = mat[:, j]
                col = col[np.isfinite(col)]
                sd = float(np.std(col, ddof=1)) if len(col) > 1 else 0.0
                per_trial.append(float(np.mean(col) / sd) if sd > 0 else 0.0)
        var_sr = float(np.var(per_trial, ddof=1)) if len(per_trial) > 1 else 0.0
        best = self.best(metric)
        dsr = None
        if best is not None:
            dsr = _val.deflated_sharpe_ratio(
                _metrics.daily_returns(best.day_eq, base=1.0),
                n_trials=max(1, len(self.results)), var_sr=var_sr,
            )
        return {
            "pbo": pbo,
            "dsr": dsr,
            "var_sr": var_sr,
            "n_trials": len(self.results),
            "best_params": dict(best.params) if best is not None else None,
        }

    def to_parquet(self, path: str) -> None:
        df = self.to_dataframe()
        if hasattr(df, "to_parquet"):
            df.to_parquet(path)
        else:  # pragma: no cover
            import pandas as pd

            pd.DataFrame(df).to_parquet(path)

    def save(self, directory: str, *, metric: str = "net_sharpe") -> dict[str, str]:
        import json
        import os

        os.makedirs(directory, exist_ok=True)
        out: dict[str, str] = {}
        try:
            pth = os.path.join(directory, "sweep.parquet")
            self.to_parquet(pth)
            out["sweep"] = pth
        except Exception:  # pragma: no cover
            pass
        best = self.best(metric)
        if best is not None:
            out.update(best.export(os.path.join(directory, "best")))
        rob_path = os.path.join(directory, "robustness.json")
        with open(rob_path, "w", encoding="utf-8") as fh:
            json.dump(self.robustness(metric), fh, indent=2, default=str)
        out["robustness"] = rob_path
        return out


class WalkForwardResult:
    def __init__(self, windows: list[dict[str, Any]], combined_equity: np.ndarray, params: Sequence[str]):
        self.windows = windows
        self.combined_equity = np.asarray(combined_equity, dtype=np.float64)
        self.param_names = list(params)

    @property
    def positive_frac(self) -> float | None:
        if not self.windows:
            return None
        return float(sum(1 for w in self.windows if w.get("test_return_pct", 0.0) > 0.0) / len(self.windows))

    def to_dataframe(self):
        try:
            import pandas as pd

            return pd.DataFrame(self.windows)
        except ImportError:  # pragma: no cover
            return self.windows

    def summary(self) -> dict[str, Any]:
        return {
            "n_windows": len(self.windows),
            "positive_frac": self.positive_frac,
            "mean_test_return_pct": (
                float(np.mean([w["test_return_pct"] for w in self.windows])) if self.windows else None
            ),
            "combined_return_pct": float((self.combined_equity[-1] - 1.0) * 100.0) if len(self.combined_equity) else None,
        }


class Strategy:
    """Fluent strategy definition for KolibriBT."""

    def __init__(self, name: str = "strategy") -> None:
        self.name = str(name)
        self._rules: dict[str, Any] = {
            "long_entry": None,
            "short_entry": None,
            "long_exit": None,
            "short_exit": None,
        }
        self.params_spec: dict[str, list[Any]] = {}
        self.stop_spec: dict[str, Any] = {}
        self.tp_spec: dict[str, Any] = {}
        self.contracts: float = 1.0
        self.fee_spec: dict[str, Any] = {}
        self.slip_spec: dict[str, Any] = {}
        self.init_cash: float = 100_000.0
        self.multiplier: float = 1.0
        self.trail_spec: dict[str, Any] = {}
        self.be_spec: dict[str, Any] = {}
        self.max_bars: int = 0
        self.sizing_mode: str = "fixed"
        self.sizing_value: float | None = None
        self.entry_order_spec: dict[str, Any] = {"type": "market"}
        self.partial_spec: dict[str, Any] = {}
        self.rebalance_cost_frac: float = 0.0
        self.accounting_spec: dict[str, Any] = {
            "annual_financing_rate": 0.0,
            "short_borrow_rate": 0.0,
            "initial_margin_pct": None,
            "maintenance_margin_pct": None,
            "gross_exposure": None,
            "short_exposure": None,
        }
        self._compiled: dict[tuple, CompiledExpression] = {}

    @classmethod
    def create(cls, name: str = "strategy") -> "Strategy":
        return cls(name)

    # ---- rule builders ----
    def long_entry(self, rule: Any) -> "Strategy":
        self._rules["long_entry"] = rule
        return self

    def short_entry(self, rule: Any) -> "Strategy":
        self._rules["short_entry"] = rule
        return self

    def long_exit(self, rule: Any) -> "Strategy":
        self._rules["long_exit"] = rule
        return self

    def short_exit(self, rule: Any) -> "Strategy":
        self._rules["short_exit"] = rule
        return self

    def params(self, **grid: Any) -> "Strategy":
        for k, v in grid.items():
            if isinstance(v, (list, tuple, np.ndarray)):
                vals = list(v)
            else:
                vals = [v]
            self.params_spec[str(k)] = vals
        return self

    def param(self, name: str, values: Any) -> "Strategy":
        return self.params(**{name: values})

    # ---- risk & costs ----
    def stop_loss(self, *, ticks: float | None = None, tick_size: float | None = None, pct: float | None = None, fraction: float | None = None) -> "Strategy":
        self.stop_spec = {"ticks": ticks, "tick_size": tick_size, "pct": pct, "fraction": fraction}
        return self

    def take_profit(self, *, ticks: float | None = None, tick_size: float | None = None, pct: float | None = None, fraction: float | None = None) -> "Strategy":
        self.tp_spec = {"ticks": ticks, "tick_size": tick_size, "pct": pct, "fraction": fraction}
        return self

    def size(self, contracts: float = 1.0) -> "Strategy":
        if contracts <= 0:
            raise ValueError("contracts must be positive")
        self.contracts = float(contracts)
        return self

    def fees(self, *, frac: float | None = None, per_side: float | None = None) -> "Strategy":
        self.fee_spec = {"frac": frac, "per_side": per_side}
        return self

    def slippage(self, *, frac: float | None = None, ticks: float | None = None, tick_size: float | None = None) -> "Strategy":
        self.slip_spec = {"frac": frac, "ticks": ticks, "tick_size": tick_size}
        return self

    def trailing_stop(
        self,
        *,
        ticks: float | None = None,
        tick_size: float | None = None,
        pct: float | None = None,
        fraction: float | None = None,
    ) -> "Strategy":
        """Trailing stop distance (from the best price since entry)."""
        self.trail_spec = {"ticks": ticks, "tick_size": tick_size, "pct": pct, "fraction": fraction}
        return self

    def breakeven(
        self,
        *,
        trigger: float | None = None,
        ticks: float | None = None,
        tick_size: float | None = None,
        pct: float | None = None,
        fraction: float | None = None,
    ) -> "Strategy":
        """Move the stop to entry once price moves ``trigger`` (fraction) in favour."""
        self.be_spec = {"trigger": trigger, "ticks": ticks, "tick_size": tick_size, "pct": pct, "fraction": fraction}
        return self

    def exit_after_bars(self, n: int) -> "Strategy":
        """Time exit at the open of entry_bar + ``n`` bars."""
        if int(n) <= 0:
            raise ValueError("n must be >= 1")
        self.max_bars = int(n)
        return self

    def sizing(self, mode: str = "fixed", value: float | None = None) -> "Strategy":
        """Position sizing: fixed contracts, risk fraction (needs stop), notional, leverage."""
        if mode not in ("fixed", "risk", "notional", "leverage"):
            raise ValueError(f"unknown sizing mode {mode!r}")
        self.sizing_mode = mode
        self.sizing_value = None if value is None else float(value)
        return self

    def entry_orders(
        self,
        type: str = "market",
        *,
        ticks: float | None = None,
        tick_size: float | None = None,
        pct: float | None = None,
        fraction: float | None = None,
        ttl_bars: int = 1,
    ) -> "Strategy":
        """Entry order type: ``market`` (next open), ``limit`` or ``stop``.

        For limit/stop the order level is offset from the signal bar's close by
        ``ticks``/``pct``/``fraction`` (default 0). ``ttl_bars`` = validity in
        bars (0 = until the end of data).
        """
        if type not in ("market", "limit", "stop"):
            raise ValueError(f"unknown entry order type {type!r}")
        self.entry_order_spec = {
            "type": type, "ticks": ticks, "tick_size": tick_size,
            "pct": pct, "fraction": fraction, "ttl_bars": int(ttl_bars),
        }
        return self

    def partial_take_profit(
        self,
        fraction: float = 0.5,
        *,
        second_target_ticks: float | None = None,
        second_target_pct: float | None = None,
        second_target_fraction: float | None = None,
        tick_size: float | None = None,
    ) -> "Strategy":
        """Close ``fraction`` of the position at the take-profit and keep the rest.

        The remainder keeps the same stop; if a second target is given it is
        used for the remainder, otherwise the remainder has no take-profit.
        """
        if not (0.0 < float(fraction) < 1.0):
            raise ValueError("fraction must be in (0, 1)")
        self.partial_spec = {
            "fraction": float(fraction),
            "second_target_ticks": second_target_ticks,
            "second_target_pct": second_target_pct,
            "second_target_fraction": second_target_fraction,
            "tick_size": tick_size,
        }
        return self

    def initial_cash(self, value: float) -> "Strategy":
        if value <= 0:
            raise ValueError("initial_cash must be positive")
        self.init_cash = float(value)
        return self

    def price_multiplier(self, value: float) -> "Strategy":
        if value <= 0:
            raise ValueError("price_multiplier must be positive")
        self.multiplier = float(value)
        return self

    def accounting(
        self,
        *,
        annual_financing_rate: float = 0.0,
        short_borrow_rate: float = 0.0,
        initial_margin_pct: float | None = None,
        maintenance_margin_pct: float | None = None,
        gross_exposure: float | None = None,
        short_exposure: float | None = None,
    ) -> "Strategy":
        """Optional deterministic financing / borrow / margin-call overlay.

        ``annual_financing_rate`` and ``short_borrow_rate`` are annual decimal
        rates (0.05 = 5%) charged daily on excess gross leverage
        ``max(0, gross_exposure - 1)`` and short exposure respectively, using a
        365.25-day year. ``initial_margin_pct`` / ``maintenance_margin_pct`` are
        fractions of gross notional (0.1 = 10%): if portfolio equity falls to
        the maintenance requirement, positions are liquidated at that day's
        close and the portfolio stays in cash (equity frozen) for later days.
        For multi-symbol runs exposures default to ``sum(|weights|)`` and
        ``sum(max(0, -weights))``; for single-symbol runs they default to 1.0
        and 0.0 unless overridden. Defaults disable the overlay and preserve
        existing bit-identical results.
        """
        rate = float(annual_financing_rate)
        borrow = float(short_borrow_rate)
        if not (math.isfinite(rate) and rate >= 0.0):
            raise ValueError("annual_financing_rate must be finite and >= 0")
        if not (math.isfinite(borrow) and borrow >= 0.0):
            raise ValueError("short_borrow_rate must be finite and >= 0")
        for name, val in (("initial_margin_pct", initial_margin_pct), ("maintenance_margin_pct", maintenance_margin_pct)):
            if val is not None:
                fv = float(val)
                if not (math.isfinite(fv) and 0.0 < fv < 1.0):
                    raise ValueError(f"{name} must be in (0, 1)")
        for name, val in (("gross_exposure", gross_exposure), ("short_exposure", short_exposure)):
            if val is not None:
                fv = float(val)
                if not (math.isfinite(fv) and fv >= 0.0):
                    raise ValueError(f"{name} must be finite and >= 0")
        self.accounting_spec = {
            "annual_financing_rate": rate,
            "short_borrow_rate": borrow,
            "initial_margin_pct": None if initial_margin_pct is None else float(initial_margin_pct),
            "maintenance_margin_pct": None if maintenance_margin_pct is None else float(maintenance_margin_pct),
            "gross_exposure": None if gross_exposure is None else float(gross_exposure),
            "short_exposure": None if short_exposure is None else float(short_exposure),
        }
        return self

    def _accounting_active(self) -> bool:
        s = self.accounting_spec
        return bool(
            s.get("annual_financing_rate", 0.0) != 0.0
            or s.get("short_borrow_rate", 0.0) != 0.0
            or s.get("initial_margin_pct") is not None
            or s.get("maintenance_margin_pct") is not None
        )

    def _apply_accounting(
        self, eq: Any, *, gross_exposure: float, short_exposure: float
    ) -> tuple[np.ndarray, list[int]]:
        arr = np.asarray(eq, dtype=np.float64).reshape(-1)
        if len(arr) == 0 or not self._accounting_active():
            return arr.copy(), []
        s = self.accounting_spec
        gross = max(0.0, float(gross_exposure))
        short = max(0.0, float(short_exposure))
        annual_cost = (
            max(0.0, gross - 1.0) * float(s["annual_financing_rate"])
            + short * float(s["short_borrow_rate"])
        ) / 365.25
        maint = s.get("maintenance_margin_pct")
        init = s.get("initial_margin_pct")
        out = np.empty_like(arr)
        out[0] = arr[0]
        level = float(arr[0])
        active = True
        calls: list[int] = []
        if (init is not None and level < gross * float(init)) or (
            maint is not None and level <= gross * float(maint)
        ):
            active = False
            calls.append(0)
        for t in range(1, len(arr)):
            if active:
                prev = float(arr[t - 1])
                r = float(arr[t]) / prev - 1.0 if prev != 0.0 and math.isfinite(prev) else 0.0
                r_net = (1.0 + r) * (1.0 - annual_cost) - 1.0 if annual_cost else r
                level *= 1.0 + r_net
                if maint is not None and level <= gross * float(maint):
                    active = False
                    calls.append(t)
            out[t] = level
        return out, calls

    def _single_accounting(self, eq: Any) -> tuple[np.ndarray, dict[str, Any]]:
        if not self._accounting_active():
            return np.asarray(eq, dtype=np.float64), {}
        s = self.accounting_spec
        gross = float(s["gross_exposure"]) if s.get("gross_exposure") is not None else 1.0
        short = float(s["short_exposure"]) if s.get("short_exposure") is not None else 0.0
        out, calls = self._apply_accounting(eq, gross_exposure=gross, short_exposure=short)
        info = dict(self.accounting_spec)
        info["margin_call_days"] = calls
        return out, {"accounting": info}

    def rebalance_cost(self, *, frac: float | None = None, bps: float | None = None) -> "Strategy":
        """Per-unit turnover cost for daily multi-symbol portfolio rebalancing.

        Applies to the aligned multi-symbol/portfolio path: after each day's
        weighted returns, weights drift with relative performance and are
        rebalanced back to the target weights; the cost is ``frac`` (or
        ``bps / 10_000``) times one-way turnover ``0.5 * sum|w_drift - w_target|``.
        Single-symbol runs are unaffected. Default is 0 (free rebalancing).
        """
        if frac is not None and bps is not None:
            raise ValueError("provide only one of frac or bps")
        value = float(frac) if frac is not None else (float(bps) / 10_000.0 if bps is not None else 0.0)
        if not (math.isfinite(value) and 0.0 <= value < 1.0):
            raise ValueError("rebalance cost must be finite and in [0, 1)")
        self.rebalance_cost_frac = value
        return self

    # ---- context ----
    def _param_names(self, extra: Iterable[str] = ()) -> list[str]:
        names = list(self.params_spec.keys())
        for n in extra:
            if n not in names:
                names.append(n)
        return names

    def _compile_rule(self, key: str, columns: Sequence[str], param_names: Sequence[str]) -> CompiledExpression | None:
        rule = self._rules.get(key)
        if rule is None:
            return None
        if not isinstance(rule, str):
            return None  # precomputed boolean array
        ck = (key, rule, tuple(columns), tuple(param_names))
        ce = self._compiled.get(ck)
        if ce is None:
            ce = compile_expression(rule, columns, param_names)
            self._compiled[ck] = ce
        return ce

    def _context(
        self,
        data: Any,
        *,
        day_end: np.ndarray | None = None,
        day_ids: np.ndarray | None = None,
        day_labels: Sequence[str] | None = None,
        tz: str = "America/Chicago",
        roll_hour: int = 17,
        blocks: tuple | None = None,
    ) -> dict[str, Any]:
        frame = _io.to_frame(data)
        n = frame["close"].shape[0]
        mult = float(self.multiplier)
        if mult != 1.0:
            frame = dict(frame)
            for k in ("open", "high", "low", "close"):
                frame[k] = np.ascontiguousarray(frame[k] * mult, dtype=np.float64)
        if day_end is None:
            if day_ids is not None:
                ids = np.asarray(day_ids).reshape(-1)
                if ids.shape[0] != n:
                    raise ValueError("day_ids must match number of bars")
                change = np.flatnonzero(ids[1:] != ids[:-1])
                day_end = np.concatenate((change, [n - 1])).astype(np.int64)
                if day_labels is None:
                    day_labels = [str(ids[i]) for i in day_end]
            elif "ts_event" in frame:
                _, de, lab = _io.trading_day_arrays(frame["ts_event"], tz=tz, roll_hour=roll_hour)
                day_end = de
                if day_labels is None:
                    day_labels = lab
            else:
                day_end = np.array([n - 1], dtype=np.int64)
                if day_labels is None:
                    day_labels = ["day-1"]
        de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64).reshape(-1))
        if de.shape[0] and (int(de.min()) < 0 or int(de.max()) >= n):
            raise ValueError("day_end indices out of range")
        if de.shape[0] > 1 and np.any(np.diff(de) <= 0):
            raise ValueError("day_end must be strictly increasing")
        if blocks is None:
            blocks = kbt.prepare_blocks(frame["high"], frame["low"])
        med_close = float(np.median(frame["close"][: max(1, int(de[0]) + 1)])) if de.shape[0] else float(np.median(frame["close"]))
        if not math.isfinite(med_close) or med_close <= 0:
            med_close = float(np.median(frame["close"]))
        return {
            "frame": frame,
            "n": n,
            "day_end": de,
            "day_labels": list(day_labels) if day_labels is not None else None,
            "blocks": blocks,
            "med_close": med_close,
            "columns": {k: v for k, v in frame.items() if k != "ts_event"},
            "static_bits": {},
        }

    def _fractions(self, ctx: dict[str, Any], params: dict[str, Any]) -> tuple[float, float, float, float, float, float]:
        med = float(ctx["med_close"])
        mult = float(self.multiplier)

        def _frac(spec: dict[str, Any], param_name: str, default_key: str = "ticks") -> float:
            if not spec:
                return 0.0
            for key in ("fraction", "pct", "trigger"):
                if spec.get(key) is not None:
                    v = float(spec[key])
                    return v / 100.0 if key == "pct" else v
            ticks = spec.get("ticks")
            if ticks is None and param_name in params:
                ticks = params.get(param_name)
            if ticks is None:
                return 0.0
            ts = spec.get("tick_size")
            ts = float(ts) if ts is not None else 1.0
            return float(ticks) * ts * mult / med

        sl = _frac(self.stop_spec, "stop_ticks")
        tp = _frac(self.tp_spec, "target_ticks")
        trail = _frac(self.trail_spec, "trail_ticks")
        be = _frac(self.be_spec, "be_trigger", default_key="trigger")
        if self.fee_spec.get("frac") is not None:
            fee_frac = float(self.fee_spec["frac"])
        elif self.fee_spec.get("per_side") is not None:
            fee_frac = float(self.fee_spec["per_side"]) / med
        else:
            fee_frac = 0.0
        if self.slip_spec.get("frac") is not None:
            slip_frac = float(self.slip_spec["frac"])
        elif self.slip_spec.get("ticks") is not None:
            ts = self.slip_spec.get("tick_size")
            ts = float(ts) if ts is not None else 1.0
            slip_frac = float(self.slip_spec["ticks"]) * ts * mult / med
        else:
            slip_frac = 0.0
        return float(sl), float(tp), float(fee_frac), float(slip_frac), float(trail), float(be)

    def _bits_for_rule(
        self,
        key: str,
        ctx: dict[str, Any],
        params: dict[str, Any],
        param_names: Sequence[str],
    ) -> np.ndarray:
        rule = self._rules.get(key)
        n = int(ctx["n"])
        if rule is None:
            return _to_bits(np.zeros(n, dtype=np.bool_))
        if not isinstance(rule, str):
            arr = np.asarray(rule, dtype=np.bool_).reshape(-1)
            if arr.shape[0] != n:
                raise ValueError(f"rule {key!r} array length {arr.shape[0]} != {n}")
            return _to_bits(arr)
        ce = self._compile_rule(key, tuple(ctx["columns"].keys()), param_names)
        assert ce is not None
        if not ce.params:
            cache = ctx["static_bits"]
            b = cache.get((key, ce.expr))
            if b is None:
                b = ce.eval_bits(ctx["columns"], params, n)
                cache[(key, ce.expr)] = b
            return b
        return ce.eval_bits(ctx["columns"], params, n)

    def _use_advanced(self, trail: float, be: float) -> bool:
        return (
            trail > 0.0
            or be > 0.0
            or self.max_bars > 0
            or self.sizing_mode != "fixed"
            or self.entry_order_spec.get("type", "market") != "market"
            or bool(self.partial_spec)
        )

    def _order_and_partial(self, ctx: dict[str, Any]) -> tuple[str, float, int, float, float]:
        med = float(ctx["med_close"])
        mult = float(self.multiplier)
        spec = self.entry_order_spec or {"type": "market"}
        otype = str(spec.get("type", "market"))
        off = 0.0
        if spec.get("fraction") is not None:
            off = float(spec["fraction"])
        elif spec.get("pct") is not None:
            off = float(spec["pct"]) / 100.0
        elif spec.get("ticks") is not None:
            ts = spec.get("tick_size")
            ts = float(ts) if ts is not None else 1.0
            off = float(spec["ticks"]) * ts * mult / med
        ttl = int(spec.get("ttl_bars", 1)) if otype != "market" else 1
        ps = self.partial_spec or {}
        pfrac = float(ps.get("fraction", 0.0)) if ps else 0.0
        tp2 = 0.0
        if ps:
            if ps.get("second_target_fraction") is not None:
                tp2 = float(ps["second_target_fraction"])
            elif ps.get("second_target_pct") is not None:
                tp2 = float(ps["second_target_pct"]) / 100.0
            elif ps.get("second_target_ticks") is not None:
                ts = ps.get("tick_size")
                ts = float(ts) if ts is not None else 1.0
                tp2 = float(ps["second_target_ticks"]) * ts * mult / med
        return otype, float(off), ttl, pfrac, float(tp2)

    def _fraction_components(self, params: dict[str, Any]) -> tuple[float, ...]:
        """Decompose strategy fractions into (constant, scale) pairs: value = c + s / med_close."""
        mult = float(self.multiplier)

        def frac_comp(spec: dict[str, Any], param_name: str) -> tuple[float, float]:
            if not spec:
                return (0.0, 0.0)
            for key in ("fraction", "pct", "trigger"):
                if spec.get(key) is not None:
                    v = float(spec[key])
                    return (v / 100.0 if key == "pct" else v, 0.0)
            ticks = spec.get("ticks")
            if ticks is None and param_name in params:
                ticks = params.get(param_name)
            if ticks is None:
                return (0.0, 0.0)
            ts = float(spec["tick_size"]) if spec.get("tick_size") is not None else 1.0
            return (0.0, float(ticks) * ts * mult)

        sl = frac_comp(self.stop_spec, "stop_ticks")
        tp = frac_comp(self.tp_spec, "target_ticks")
        trail = frac_comp(self.trail_spec, "trail_ticks")
        be = frac_comp(self.be_spec, "be_trigger")
        if self.fee_spec.get("frac") is not None:
            fee = (float(self.fee_spec["frac"]), 0.0)
        elif self.fee_spec.get("per_side") is not None:
            fee = (0.0, float(self.fee_spec["per_side"]))
        else:
            fee = (0.0, 0.0)
        if self.slip_spec.get("frac") is not None:
            slip = (float(self.slip_spec["frac"]), 0.0)
        elif self.slip_spec.get("ticks") is not None:
            ts = float(self.slip_spec["tick_size"]) if self.slip_spec.get("tick_size") is not None else 1.0
            slip = (0.0, float(self.slip_spec["ticks"]) * ts * mult)
        else:
            slip = (0.0, 0.0)
        spec = self.entry_order_spec or {"type": "market"}
        if spec.get("fraction") is not None:
            off = (float(spec["fraction"]), 0.0)
        elif spec.get("pct") is not None:
            off = (float(spec["pct"]) / 100.0, 0.0)
        elif spec.get("ticks") is not None:
            ts = float(spec["tick_size"]) if spec.get("tick_size") is not None else 1.0
            off = (0.0, float(spec["ticks"]) * ts * mult)
        else:
            off = (0.0, 0.0)
        ps = self.partial_spec or {}
        if ps.get("second_target_fraction") is not None:
            tp2 = (float(ps["second_target_fraction"]), 0.0)
        elif ps.get("second_target_pct") is not None:
            tp2 = (float(ps["second_target_pct"]) / 100.0, 0.0)
        elif ps.get("second_target_ticks") is not None:
            ts = float(ps["tick_size"]) if ps.get("tick_size") is not None else 1.0
            tp2 = (0.0, float(ps["second_target_ticks"]) * ts * mult)
        else:
            tp2 = (0.0, 0.0)
        return (*sl, *tp, *fee, *slip, *trail, *be, *off, *tp2)

    def _run_one(
        self,
        ctx: dict[str, Any],
        params: dict[str, Any],
        param_names: Sequence[str],
        *,
        name: str | None = None,
        record_trades: bool = True,
        symbol: str | None = None,
    ) -> Result:
        n = int(ctx["n"])
        if _rust.backend() == "rust" and _rust.strategy_available() and all(
            self._rules.get(k) is None or isinstance(self._rules.get(k), str)
            for k in ("long_entry", "short_entry", "long_exit", "short_exit")
        ):
            sl_r, tp_r, fee_r, slip_r, trail_r, be_r = self._fractions(ctx, params)
            otype_r, off_r, ttl_r, pfrac_r, tp2_r = self._order_and_partial(ctx)
            size_val_r = self.sizing_value if self.sizing_value is not None else float(self.contracts)
            size_mode_map = {"fixed": 0, "risk": 1, "notional": 2, "leverage": 3}
            order_map = {"market": 0, "limit": 1, "stop": 2}
            rule_strings = [self._rules.get(k) or "" for k in ("long_entry", "long_exit", "short_entry", "short_exit")]
            p_values = []
            missing = None
            for pn in param_names:
                if pn not in params:
                    missing = pn
                    break
                p_values.append(float(params[pn]))
            if missing is None:
                try:
                    out_r = _rust.strategy_run(
                        ctx["frame"], ctx["columns"], rule_strings, param_names, p_values, ctx["day_end"],
                        float(self.contracts), float(sl_r), float(tp_r), float(fee_r), float(slip_r), float(self.init_cash),
                        float(trail_r), float(be_r), int(self.max_bars),
                        size_mode_map.get(self.sizing_mode, 0), float(size_val_r),
                        order_map.get(otype_r, 0), float(off_r), int(ttl_r),
                        float(pfrac_r), float(tp2_r), bool(record_trades),
                        blocks=ctx.get("blocks"),
                    )
                    trade_arrays = None
                    if record_trades:
                        trade_arrays = {k2: out_r[k2] for k2 in ("entry_idx", "exit_idx", "entry_price", "exit_price", "side", "reason")}
                    eq_norm = out_r["day_eq"] / float(self.init_cash)
                    eq_norm, acct_extra = self._single_accounting(eq_norm)
                    return Result(
                        name=name or self.name, params=params,
                        day_eq=eq_norm, pnls=out_r["pnls"],
                        n_trades=out_r["n_trades"], max_drawdown_pct=float(out_r["max_drawdown_pct"]),
                        max_drawdown_duration_bars=int(out_r["max_drawdown_duration_bars"]),
                        init_cash=float(self.init_cash), day_labels=ctx.get("day_labels"),
                        n_bars=n,
                        extra={"sl_stop": sl_r, "tp_stop": tp_r, "fee_frac": fee_r, "slip_frac": slip_r, "trail_frac": trail_r, "be_trigger_frac": be_r, **acct_extra},
                        trade_arrays=trade_arrays, symbol=symbol,
                    )
                except Exception as exc:
                    if "RuleError" in type(exc).__name__ or "missing" in str(exc):
                        raise
        rule_keys = ("long_entry", "short_entry", "long_exit", "short_exit")
        raw_rules = [self._rules.get(k) for k in rule_keys]
        native_bits = None
        prep_fn = getattr(_rust, "prepare_signal_bits", None)
        if all(r is None or not isinstance(r, str) for r in raw_rules) and prep_fn is not None:
            arr_by_key: dict[str, np.ndarray] = {}
            for k, r in zip(rule_keys, raw_rules):
                if r is None:
                    arr_by_key[k] = np.zeros(n, dtype=np.bool_)
                else:
                    arr = np.asarray(r, dtype=np.bool_).reshape(-1)
                    if arr.shape[0] != n:
                        raise ValueError(f"rule {k!r} array length {arr.shape[0]} != {n}")
                    arr_by_key[k] = arr
            native_bits = prep_fn(
                arr_by_key["long_entry"], arr_by_key["long_exit"],
                arr_by_key["short_entry"], arr_by_key["short_exit"],
            )
        if native_bits is not None:
            e_long, e_short, xl_native, xs_native = native_bits
            bits = {"long_entry": e_long, "short_entry": e_short,
                    "long_exit": xl_native, "short_exit": xs_native}
        else:
            bits = {k: self._bits_for_rule(k, ctx, params, param_names) for k in rule_keys}
            le = bits["long_entry"]
            se = bits["short_entry"]
            e_long = le & ~se
            e_short = se & ~le
        sl, tp, fee_frac, slip_frac, trail, be = self._fractions(ctx, params)
        otype, off, ttl, pfrac, tp2 = self._order_and_partial(ctx)
        fr = ctx["frame"]
        adv = self._use_advanced(trail, be)
        if adv or record_trades:
            size_value = self.sizing_value if self.sizing_value is not None else float(self.contracts)
            out = simulate_advanced(
                open_=fr["open"],
                high=fr["high"],
                low=fr["low"],
                close=fr["close"],
                long_bits=e_long,
                short_bits=e_short,
                exit_long_bits=bits["long_exit"],
                exit_short_bits=bits["short_exit"],
                day_end=ctx["day_end"],
                contracts=float(self.contracts),
                sl_stop=sl,
                tp_stop=tp,
                fees_frac=fee_frac,
                slip_frac=slip_frac,
                init_cash=float(self.init_cash),
                trail_frac=trail,
                be_trigger_frac=be,
                max_bars=int(self.max_bars),
                sizing_mode=self.sizing_mode,
                size_value=float(size_value),
                entry_order_type=otype,
                entry_offset_frac=off,
                entry_ttl_bars=ttl,
                partial_frac=pfrac,
                tp2_frac=tp2,
                record_trades=bool(record_trades),
            )
            day_eq_usd = out["day_eq"]
            pnls = out["pnls"]
            nt = out["n_trades"]
            mdd = out["max_drawdown_pct"]
            mdur = out["max_drawdown_duration_bars"]
            trade_arrays = None
            if record_trades:
                trade_arrays = {
                    "entry_idx": out["entry_idx"],
                    "exit_idx": out["exit_idx"],
                    "entry_price": out["entry_price"],
                    "exit_price": out["exit_price"],
                    "side": out["side"],
                    "reason": out["reason"],
                }
        else:
            hi, lo, bs = ctx["blocks"]
            rr = _rust.simulate_fast_bits(
                open_=fr["open"], high=fr["high"], low=fr["low"], close=fr["close"],
                long_bits=e_long, short_bits=e_short,
                exit_long_bits=bits["long_exit"], exit_short_bits=bits["short_exit"],
                day_end=ctx["day_end"], blocks=(hi, lo, bs),
                contracts=float(self.contracts), sl_stop=float(sl), tp_stop=float(tp),
                fees_frac=float(fee_frac), slip_frac=float(slip_frac),
                init_cash=float(self.init_cash),
            )
            day_eq_usd = rr["day_eq"]
            pnls = rr["pnls"]
            nt = rr["n_trades"]
            mdd = rr["max_drawdown_pct"]
            mdur = rr["max_drawdown_duration_bars"]
            trade_arrays = None
        eq_norm, acct_extra = self._single_accounting(day_eq_usd / float(self.init_cash))
        return Result(
            name=name or self.name,
            params=params,
            day_eq=eq_norm,
            pnls=pnls,
            n_trades=nt,
            max_drawdown_pct=float(mdd),
            max_drawdown_duration_bars=int(mdur),
            init_cash=float(self.init_cash),
            day_labels=ctx.get("day_labels"),
            n_bars=n,
            extra={"sl_stop": sl, "tp_stop": tp, "fee_frac": fee_frac, "slip_frac": slip_frac, "trail_frac": trail, "be_trigger_frac": be, **acct_extra},
            trade_arrays=trade_arrays,
            symbol=symbol,
        )

    def _native_sweep_results(
        self,
        ctx: dict[str, Any],
        combos: list[dict[str, Any]],
        param_names: Sequence[str],
        workers: int,
    ) -> list[Result] | None:
        if not combos:
            return []
        if _rust.backend() != "rust" or self._accounting_active():
            return None
        if not all(self._rules.get(k) is None or isinstance(self._rules.get(k), str)
                   for k in ("long_entry", "short_entry", "long_exit", "short_exit")):
            return None
        lib = _rust.load_library()
        if lib is None or not hasattr(lib, "kbt_strategy_sweep_run") or not hasattr(_rust, "strategy_sweep_run"):
            return None
        comps = [self._fraction_components(p) for p in combos]
        if param_names:
            p_vals = np.array([[float(p.get(nm, 0.0)) for nm in param_names] for p in combos], dtype=np.float64)
        else:
            p_vals = np.zeros((len(combos), 0), dtype=np.float64)
        comp_arrs = [[c[j] for c in comps] for j in range(16)]
        rule_strings = [self._rules.get(k) or "" for k in ("long_entry", "long_exit", "short_entry", "short_exit")]
        order_type_name, _, ttl_val, pfrac_val, _ = self._order_and_partial(ctx)
        size_val = self.sizing_value if self.sizing_value is not None else float(self.contracts)
        size_mode = {"fixed": 0, "risk": 1, "notional": 2, "leverage": 3}.get(self.sizing_mode, 0)
        order_mode = {"market": 0, "limit": 1, "stop": 2}.get(order_type_name, 0)
        raw = _rust.strategy_sweep_run(
            ctx["frame"], ctx["columns"], rule_strings, ctx["day_end"],
            param_names, p_vals,
            float(self.contracts), float(self.init_cash), int(self.max_bars),
            size_mode, float(size_val), order_mode, int(ttl_val), float(pfrac_val),
            *comp_arrs, float(ctx["med_close"]), int(workers),
        )
        out: list[Result] = []
        for p, r in zip(combos, raw):
            sl, tp, fee_frac, slip_frac, trail, be = self._fractions(ctx, p)
            out.append(Result(
                name=self.name,
                params=dict(p),
                day_eq=r["day_eq"],
                pnls=r["pnls"],
                n_trades=int(r["n_trades"]),
                max_drawdown_pct=float(r["max_drawdown_pct"]),
                max_drawdown_duration_bars=int(r["max_drawdown_duration_bars"]),
                init_cash=float(self.init_cash),
                day_labels=ctx.get("day_labels"),
                n_bars=int(ctx["n"]),
                extra={"sl_stop": sl, "tp_stop": tp, "fee_frac": fee_frac, "slip_frac": slip_frac,
                       "trail_frac": trail, "be_trigger_frac": be},
                trade_arrays=None,
                symbol=None,
            ))
        return out

    def _native_multi_sweep_results(
        self,
        symbols: list[str],
        ctxs: list[dict[str, Any]],
        combos: list[dict[str, Any]],
        param_names: Sequence[str],
        workers: int,
        weights: dict[str, float] | None = None,
    ) -> list[Result] | None:
        if not combos:
            return []
        if (
            _rust.backend() != "rust"
            or self.rebalance_cost_frac != 0.0
            or self._accounting_active()
        ):
            return None
        if not all(self._rules.get(k) is None or isinstance(self._rules.get(k), str)
                   for k in ("long_entry", "short_entry", "long_exit", "short_exit")):
            return None
        lib = _rust.load_library()
        if lib is None or not hasattr(lib, "kbt_multi_sweep_run") or not hasattr(_rust, "multi_sweep_run"):
            return None
        if weights is None:
            w = {sym: 1.0 / len(symbols) for sym in symbols}
        else:
            tot = float(sum(float(weights.get(sym, 0.0)) for sym in symbols))
            if tot <= 0:
                raise ValueError("weights must sum to a positive value")
            w = {sym: float(weights.get(sym, 0.0)) / tot for sym in symbols}
        frames_in = []
        for ctx in ctxs:
            base = ["open", "high", "low", "close"]
            names_s = base + [k for k in ctx["columns"] if k not in base]
            frames_in.append({"names": names_s, "frame": ctx["frame"], "columns": ctx["columns"], "day_end": ctx["day_end"]})
        union_labels, _aligns, identity = self._multi_alignment(ctxs, symbols)
        if not identity:
            return None
        comps = [self._fraction_components(p) for p in combos]
        if param_names:
            p_vals = np.array([[float(p.get(nm, 0.0)) for nm in param_names] for p in combos], dtype=np.float64)
        else:
            p_vals = np.zeros((len(combos), 0), dtype=np.float64)
        comp_arrs = [[c[j] for c in comps] for j in range(16)]
        rule_strings = [self._rules.get(k) or "" for k in ("long_entry", "long_exit", "short_entry", "short_exit")]
        order_type_name, _, ttl_val, pfrac_val, _ = self._order_and_partial(ctxs[0])
        size_val = self.sizing_value if self.sizing_value is not None else float(self.contracts)
        size_mode = {"fixed": 0, "risk": 1, "notional": 2, "leverage": 3}.get(self.sizing_mode, 0)
        order_mode = {"market": 0, "limit": 1, "stop": 2}.get(order_type_name, 0)
        raw = _rust.multi_sweep_run(
            frames_in, rule_strings, param_names, p_vals,
            [w[sym] for sym in symbols], [float(ctx["med_close"]) for ctx in ctxs],
            float(self.contracts), float(self.init_cash), int(self.max_bars),
            size_mode, float(size_val), order_mode, int(ttl_val), float(pfrac_val),
            *comp_arrs, int(workers),
        )
        out: list[Result] = []
        for p, r in zip(combos, raw):
            out.append(Result(
                name=self.name,
                params=dict(p),
                day_eq=r["day_eq"],
                pnls=r["pnls"],
                n_trades=int(r["n_trades"]),
                max_drawdown_pct=float(r["max_drawdown_pct"]),
                max_drawdown_duration_bars=int(r["max_drawdown_duration_bars"]),
                init_cash=float(self.init_cash),
                day_labels=union_labels if union_labels is not None else ctxs[0].get("day_labels"),
                n_bars=int(ctxs[0]["n"]),
                extra={"symbols": symbols, "weights": w},
                trade_arrays=None,
                symbol=None,
            ))
        return out

    # ---- multi-symbol helpers ----
    @staticmethod
    def _is_multi(data: Any) -> bool:
        if not isinstance(data, dict):
            return False
        if any(k in data for k in ("open", "high", "low", "close")):
            return False
        return len(data) > 0 and all(isinstance(v, (dict,)) or hasattr(v, "columns") for v in data.values())

    @staticmethod
    def _multi_alignment(ctxs: list[dict[str, Any]], symbols: Sequence[str]):
        """Align per-symbol day calendars to an ordered union day list.

        Returns ``(union_labels, align_arrays, identity)`` where each align array
        maps union-day index -> symbol day index (or -1 when the symbol has no
        day there). ``identity`` means all symbols already share the exact same
        ordered calendar/positions, so the native same-calendar path is valid.
        """
        labels_list = [ctx.get("day_labels") for ctx in ctxs]
        n_syms = len(ctxs)
        if all(lab is not None for lab in labels_list):
            for sym, ctx, lab in zip(symbols, ctxs, labels_list):
                if len(lab) != len(ctx["day_end"]):
                    raise ValueError(
                        f"symbol {sym!r}: day_labels length {len(lab)} != number of trading days {len(ctx['day_end'])}"
                    )
            all_labels = []
            seen_all: dict[Any, None] = {}
            for lab in labels_list:
                for v in lab:
                    if v not in seen_all:
                        seen_all[v] = None
                        all_labels.append(v)
            def _is_iso(x: Any) -> bool:
                t = str(x)
                return (len(t) >= 10 and t[4] == "-" and t[7] == "-"
                        and t[:4].isdigit() and t[5:7].isdigit() and t[8:10].isdigit())
            def _int_val(x: Any):
                try:
                    return int(x)
                except Exception:
                    return None
            if all(_is_iso(v) for v in all_labels):
                union_labels = sorted(all_labels, key=lambda v: str(v))
            elif all(_int_val(v) is not None for v in all_labels):
                union_labels = sorted(all_labels, key=lambda v: int(_int_val(v)))
            else:
                # Generic labels: preserve first-seen order across ordered symbols.
                union_labels = all_labels
            aligns: list[np.ndarray] = []
            for lab in labels_list:
                pos = {v: i for i, v in enumerate(lab)}
                aligns.append(np.array([pos.get(v, -1) for v in union_labels], dtype=np.int64))
            identity = all(
                len(lab) == len(union_labels) and list(lab) == list(union_labels)
                for lab in labels_list
            )
            return list(union_labels), aligns, bool(identity)
        if any(lab is not None for lab in labels_list):
            raise ValueError("all symbols must either provide day_labels or none")
        lens = [len(ctx["day_end"]) for ctx in ctxs]
        if len(set(lens)) != 1:
            raise ValueError("multi-symbol runs must share the same number of trading days")
        n_days = int(lens[0]) if lens else 0
        ident = np.arange(n_days, dtype=np.int64)
        return None, [ident.copy() for _ in range(n_syms)], True

    @staticmethod
    def _align_equity(day_eq: np.ndarray, align: np.ndarray) -> np.ndarray:
        arr = np.asarray(day_eq, dtype=np.float64).reshape(-1)
        out = np.empty(int(len(align)), dtype=np.float64)
        last = 1.0
        for u, idx in enumerate(np.asarray(align, dtype=np.int64).tolist()):
            if idx >= 0:
                last = float(arr[idx])
            out[u] = last
        return out

    @staticmethod
    def _weights_map(symbols: Sequence[str], weights: dict[str, float] | None) -> dict[str, float]:
        if weights is None:
            return {sym: 1.0 / len(symbols) for sym in symbols}
        tot = float(sum(float(weights.get(sym, 0.0)) for sym in symbols))
        if tot <= 0:
            raise ValueError("weights must sum to a positive value")
        return {sym: float(weights.get(sym, 0.0)) / tot for sym in symbols}

    def _combine_weighted_returns(
        self,
        raw_returns: list[np.ndarray],
        symbols: Sequence[str],
        weights: dict[str, float],
        rebalance_cost_frac: float = 0.0,
        *,
        return_info: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, list[int]]:
        """Combine aligned per-symbol daily returns into portfolio equity.

        With zero cost this is the historical weighted sum + cumprod path
        (bit-identical). With a positive ``rebalance_cost_frac`` each day is
        rebalanced back to target weights and one-way turnover is charged on the
        drifted weights. Optional accounting financing/margin overlay is applied
        after portfolio returns when configured.
        """
        n_syms = len(raw_returns)
        if n_syms == 0:
            out = np.empty(0, dtype=np.float64)
            return (out, []) if return_info else out
        n_days = len(raw_returns[0])
        if rebalance_cost_frac == 0.0:
            port_d = np.sum(np.stack([raw_returns[i] * weights[symbols[i]] for i in range(n_syms)], axis=0), axis=0)
        else:
            mat = np.stack(raw_returns, axis=0)
            w = np.array([weights[sym] for sym in symbols], dtype=np.float64)
            port_d = np.empty(n_days, dtype=np.float64)
            frac = float(rebalance_cost_frac)
            for t in range(n_days):
                r = mat[:, t]
                rp = float(np.dot(w, r))
                denom = 1.0 + rp
                if denom > 0.0:
                    drift = w * (1.0 + r) / denom
                    turnover = 0.5 * float(np.sum(np.abs(drift - w)))
                else:
                    turnover = 0.5 * float(np.sum(np.abs(w)))
                cost = frac * turnover
                port_d[t] = (1.0 + rp) * (1.0 - cost) - 1.0
        port_eq = np.cumprod(1.0 + port_d)
        if len(port_eq) and port_eq[0] != 0:
            port_eq = port_eq / port_eq[0]
        calls: list[int] = []
        if self._accounting_active():
            s = self.accounting_spec
            gross = (
                float(s["gross_exposure"])
                if s.get("gross_exposure") is not None
                else sum(abs(float(weights[sym])) for sym in symbols)
            )
            short = (
                float(s["short_exposure"])
                if s.get("short_exposure") is not None
                else sum(max(0.0, -float(weights[sym])) for sym in symbols)
            )
            port_eq, calls = self._apply_accounting(
                port_eq, gross_exposure=gross, short_exposure=short,
            )
        return (port_eq, calls) if return_info else port_eq

    def _slice_context_union(
        self, ctx: dict[str, Any], align: np.ndarray, u0: int, u1: int
    ) -> tuple[dict[str, Any] | None, np.ndarray | None]:
        sub = np.asarray(align, dtype=np.int64)[int(u0):int(u1)]
        valid = np.flatnonzero(sub >= 0)
        union_len = int(u1) - int(u0)
        if len(valid) == 0:
            return None, np.full(union_len, -1, dtype=np.int64)
        own_start = int(sub[int(valid[0])])
        own_end = int(sub[int(valid[-1])]) + 1
        sliced = self._slice_context(ctx, (own_start, own_end))
        local_align = np.where(sub >= 0, sub - own_start, -1).astype(np.int64)
        return sliced, local_align

    def _combine_multi_results(
        self,
        symbols: list[str],
        parts: list[tuple[str, Result] | None],
        aligns: list[np.ndarray],
        weights: dict[str, float],
        union_labels: list[Any] | None,
        union_len: int,
    ) -> Result:
        rets = []
        pnls_list = []
        n_trades = 0
        for si, sym in enumerate(symbols):
            part = parts[si]
            if part is None:
                eq = np.ones(int(union_len), dtype=np.float64)
                pnls_list.append(np.empty(0, dtype=np.float64))
            else:
                r = part[1]
                eq = self._align_equity(r.day_eq, aligns[si])
                pnls_list.append(r.pnls)
                n_trades += int(r.n_trades)
            rets.append(_metrics.daily_returns(eq, base=1.0))
        port_eq, acct_calls = self._combine_weighted_returns(
            rets, symbols, weights, self.rebalance_cost_frac, return_info=True,
        )
        extra: dict[str, Any] = {"symbols": list(symbols), "weights": weights}
        if self._accounting_active():
            acct = dict(self.accounting_spec)
            acct["margin_call_days"] = acct_calls
            extra["accounting"] = acct
        pnls = np.concatenate(pnls_list) if pnls_list else np.empty(0, dtype=np.float64)
        mdd = _metrics.max_drawdown(port_eq)
        mdur = _metrics.drawdown_duration(port_eq)
        return Result(
            name=self.name,
            params={},
            day_eq=port_eq,
            pnls=pnls,
            n_trades=n_trades,
            max_drawdown_pct=float(mdd),
            max_drawdown_duration_bars=int(mdur),
            init_cash=float(self.init_cash),
            day_labels=union_labels,
            n_bars=0,
            extra=extra,
            trade_arrays=None,
            symbol=None,
        )

    def _run_multi(
        self,
        data: dict[str, Any],
        params: dict[str, Any],
        param_names: Sequence[str],
        *,
        day_end: np.ndarray | None = None,
        day_ids: np.ndarray | None = None,
        day_labels: Sequence[str] | None = None,
        record_trades: bool = True,
        tz: str = "America/Chicago",
        roll_hour: int = 17,
        weights: dict[str, float] | None = None,
        _contexts: list[dict[str, Any]] | None = None,
    ) -> Result:
        symbols = list(data.keys())
        ctxs = _contexts if _contexts is not None else [
            self._context(data[sym], day_end=day_end, day_ids=day_ids, day_labels=day_labels,
                          tz=tz, roll_hour=roll_hour)
            for sym in symbols
        ]
        union_labels, aligns, identity = self._multi_alignment(ctxs, symbols)
        w = self._weights_map(symbols, weights)
        if (
            identity
            and self.rebalance_cost_frac == 0.0
            and not self._accounting_active()
            and _rust.backend() == "rust"
            and all(self._rules.get(k) is None or isinstance(self._rules.get(k), str)
                    for k in ("long_entry", "short_entry", "long_exit", "short_exit"))
            and hasattr(_rust, "strategy_run_multi")
            and _rust.load_library() is not None
            and hasattr(_rust.load_library(), "kbt_multi_run")
        ):
            sl_sym, tp_sym, fee_sym, slip_sym, trail_sym, be_sym, off_sym, tp2_sym = [], [], [], [], [], [], [], []
            first_order = self._order_and_partial(ctxs[0])
            order_type_name, ttl_val, pfrac_val = first_order[0], first_order[2], first_order[3]
            for ctx in ctxs:
                sl_r, tp_r, fee_r, slip_r, trail_r, be_r = self._fractions(ctx, params)
                _, off_r, _, _, tp2_r = self._order_and_partial(ctx)
                sl_sym.append(sl_r); tp_sym.append(tp_r); fee_sym.append(fee_r); slip_sym.append(slip_r)
                trail_sym.append(trail_r); be_sym.append(be_r); off_sym.append(off_r); tp2_sym.append(tp2_r)
            frames_in = []
            for ctx in ctxs:
                base = ["open", "high", "low", "close"]
                names_s = base + [k for k in ctx["columns"] if k not in base]
                frames_in.append({"names": names_s, "frame": ctx["frame"], "columns": ctx["columns"], "day_end": ctx["day_end"]})
            rule_strings = [self._rules.get(k) or "" for k in ("long_entry", "long_exit", "short_entry", "short_exit")]
            p_values = []
            missing = None
            for pn in param_names:
                if pn not in params:
                    missing = pn
                    break
                p_values.append(float(params[pn]))
            if missing is not None:
                raise ValueError(f"missing parameter: {missing}")
            size_val = self.sizing_value if self.sizing_value is not None else float(self.contracts)
            size_mode = {"fixed": 0, "risk": 1, "notional": 2, "leverage": 3}.get(self.sizing_mode, 0)
            order_mode = {"market": 0, "limit": 1, "stop": 2}.get(order_type_name, 0)
            out_r = _rust.strategy_run_multi(
                frames_in, rule_strings, param_names, p_values, [w[sym] for sym in symbols],
                float(self.contracts), float(self.init_cash), int(self.max_bars),
                size_mode, float(size_val), order_mode, int(ttl_val), float(pfrac_val),
                sl_sym, tp_sym, fee_sym, slip_sym, trail_sym, be_sym, off_sym, tp2_sym,
                bool(record_trades),
            )
            ta: dict[str, np.ndarray] | None = None
            if record_trades and len(out_r["pnls"]) == int(out_r["n_trades"]):
                fields = ("entry_idx", "exit_idx", "entry_price", "exit_price", "side", "reason")
                ta = {f: out_r[f] for f in fields}
                sym_nt = [int(x) for x in out_r["sym_nt"]]
                ta["symbol"] = np.repeat(np.array(symbols, dtype=object), sym_nt) if len(symbols) else np.empty(0, dtype=object)
            return Result(
                name=self.name,
                params=params,
                day_eq=out_r["day_eq"],
                pnls=out_r["pnls"],
                n_trades=int(out_r["n_trades"]),
                max_drawdown_pct=float(out_r["max_drawdown_pct"]),
                max_drawdown_duration_bars=int(out_r["max_drawdown_duration_bars"]),
                init_cash=float(self.init_cash),
                day_labels=union_labels if union_labels is not None else ctxs[0].get("day_labels"),
                n_bars=int(ctxs[0]["n"]),
                extra={"symbols": symbols, "weights": w},
                trade_arrays=ta,
                symbol=None,
            )
        parts: list[tuple[str, Result]] = []
        for si, sym in enumerate(symbols):
            ctx = ctxs[si]
            parts.append((sym, self._run_one(ctx, params, param_names, record_trades=record_trades, symbol=sym)))
        rets = []
        for si, (sym, r) in enumerate(parts):
            eq = r.day_eq if identity else self._align_equity(r.day_eq, aligns[si])
            rets.append(_metrics.daily_returns(eq, base=1.0))
        port_eq, acct_calls = self._combine_weighted_returns(
            rets, symbols, w, self.rebalance_cost_frac, return_info=True,
        )
        extra: dict[str, Any] = {"symbols": symbols, "weights": w}
        if self._accounting_active():
            acct = dict(self.accounting_spec)
            acct["margin_call_days"] = acct_calls
            extra["accounting"] = acct
        pnls = np.concatenate([r.pnls for _, r in parts]) if parts else np.empty(0)
        ta: dict[str, np.ndarray] | None = None
        if record_trades and all(r.trade_arrays is not None for _, r in parts):
            fields = ("entry_idx", "exit_idx", "entry_price", "exit_price", "side", "reason")
            ta = {f: np.concatenate([r.trade_arrays[f] for _, r in parts]) for f in fields}
            ta["symbol"] = np.array([sym for sym, r in parts for _ in range(len(r.pnls))], dtype=object)
        mdd = _metrics.max_drawdown(port_eq)
        mdur = _metrics.drawdown_duration(port_eq)
        return Result(
            name=self.name,
            params=params,
            day_eq=port_eq,
            pnls=pnls,
            n_trades=int(sum(r.n_trades for _, r in parts)),
            max_drawdown_pct=float(mdd),
            max_drawdown_duration_bars=int(mdur),
            init_cash=float(self.init_cash),
            day_labels=union_labels if union_labels is not None else parts[0][1].day_labels,
            n_bars=parts[0][1].n_bars,
            extra=extra,
            trade_arrays=ta,
            symbol=None,
        )

    # ---- public run/sweep ----
    def run(
        self,
        data: Any,
        *,
        params: dict[str, Any] | None = None,
        day_end: np.ndarray | None = None,
        day_ids: np.ndarray | None = None,
        day_labels: Sequence[str] | None = None,
        tz: str = "America/Chicago",
        roll_hour: int = 17,
        record_trades: bool = True,
        weights: dict[str, float] | None = None,
    ) -> Result:
        """Run the strategy once on ``data`` (frame/dict or ``{symbol: frame}``)."""
        p = dict(params or {})
        param_names = self._param_names(list(p.keys()))
        if self._is_multi(data):
            for key in self._rules:
                first = next(iter(data.values()))
                cols = tuple(k for k in _io.to_frame(first).keys() if k != "ts_event")
                self._compile_rule(key, cols, param_names)
            return self._run_multi(
                data, p, param_names, day_end=day_end, day_ids=day_ids,
                day_labels=day_labels, record_trades=record_trades, tz=tz,
                roll_hour=roll_hour, weights=weights,
            )
        cols_all = tuple(k for k in _io.to_frame(data).keys() if k != "ts_event")
        for key in self._rules:
            self._compile_rule(key, cols_all, param_names)
        ctx = self._context(data, day_end=day_end, day_ids=day_ids, day_labels=day_labels, tz=tz, roll_hour=roll_hour)
        return self._run_one(ctx, p, param_names, record_trades=record_trades)

    def sweep(
        self,
        data: Any,
        params_grid: dict[str, Sequence[Any]] | None = None,
        *,
        day_end: np.ndarray | None = None,
        day_ids: np.ndarray | None = None,
        day_labels: Sequence[str] | None = None,
        workers: int | None = None,
        day_slice: tuple[int, int] | None = None,
        tz: str = "America/Chicago",
        roll_hour: int = 17,
        weights: dict[str, float] | None = None,
    ) -> SweepResult:
        """Run every combination of ``params_grid`` (default: declared params)."""
        grid = {k: list(v) for k, v in (params_grid or self.params_spec).items()}
        names = list(grid.keys())
        param_names = self._param_names(names)
        multi = self._is_multi(data)
        multi_ctxs = None
        if multi:
            first = next(iter(data.values()))
            cols = tuple(k for k in _io.to_frame(first).keys() if k != "ts_event")
            for key in self._rules:
                self._compile_rule(key, cols, param_names)
            multi_ctxs = [
                self._context(data[sym], day_end=day_end, day_ids=day_ids, day_labels=day_labels,
                              tz=tz, roll_hour=roll_hour)
                for sym in list(data.keys())
            ]
            ctx = None
        else:
            ctx = self._context(data, day_end=day_end, day_ids=day_ids, day_labels=day_labels, tz=tz, roll_hour=roll_hour)
            ctx = self._slice_context(ctx, day_slice) if day_slice is not None else ctx
            for key in self._rules:
                self._compile_rule(key, tuple(ctx["columns"].keys()), param_names)
        # Fast batch path for the common threshold template:
        # long_entry: col > p, short_entry: col < -p, param-independent exits,
        # no advanced features. Equivalent to the per-config Rust path
        # batch sweep over the same feature with the same semantics).
        tmpl = self._threshold_template(ctx if not multi else None, grid, names, multi)
        if tmpl is not None:
            col, pname, thrs, xl_bits, xs_bits, sl, tp, fee_frac, slip_frac = tmpl
            if workers is None:
                workers = min(4, os.cpu_count() or 1)
            res = kbt.sweep_thresholds(
                ctx["columns"][col], [float(t) for t in thrs],
                exit_long_bars=self._bits_to_indices(xl_bits, ctx["n"]),
                exit_short_bars=self._bits_to_indices(xs_bits, ctx["n"]),
                open_=ctx["frame"]["open"], high=ctx["frame"]["high"],
                low=ctx["frame"]["low"], close=ctx["frame"]["close"],
                day_end=ctx["day_end"], blocks=ctx["blocks"], contracts=float(self.contracts),
                sl_stop=float(sl), tp_stop=float(tp), fees_frac=float(fee_frac),
                slip_frac=float(slip_frac), init_cash=float(self.init_cash),
                workers=int(workers),
            )
            out: list[Result] = []
            for r in res:
                out.append(Result(
                    name=self.name,
                    params={pname: r["threshold"]},
                    day_eq=r["day_eq"] / float(self.init_cash),
                    pnls=r["pnls"],
                    n_trades=r["n_trades"],
                    max_drawdown_pct=float(r["max_drawdown_pct"]),
                    max_drawdown_duration_bars=int(r["max_drawdown_duration_bars"]),
                    init_cash=float(self.init_cash),
                    day_labels=ctx.get("day_labels"),
                    n_bars=int(ctx["n"]),
                    extra={"sl_stop": sl, "tp_stop": tp, "fee_frac": fee_frac, "slip_frac": slip_frac},
                    trade_arrays=None,
                    symbol=None,
                ))
            return SweepResult(out, [pname], {pname: thrs})

        if names:
            combos = [dict(zip(names, vals)) for vals in itertools.product(*(grid[k] for k in names))]
        else:
            combos = [{}]
        if workers is None:
            workers = min(4, os.cpu_count() or 1)
        workers = max(1, min(int(workers), len(combos))) if combos else 1
        if not multi:
            native_res = self._native_sweep_results(ctx, combos, param_names, workers)
            if native_res is not None:
                return SweepResult(native_res, names, grid)
        elif multi and multi_ctxs is not None:
            native_res = self._native_multi_sweep_results(
                list(data.keys()), multi_ctxs, combos, param_names, workers, weights=weights,
            )
            if native_res is not None:
                return SweepResult(native_res, names, grid)

        def _job(p: dict[str, Any]) -> Result:
            if multi:
                return self._run_multi(
                    data, p, param_names, day_end=day_end, day_ids=day_ids,
                    day_labels=day_labels, record_trades=False, tz=tz,
                    roll_hour=roll_hour, weights=weights, _contexts=multi_ctxs,
                )
            return self._run_one(ctx, p, param_names, record_trades=False)

        if workers == 1 or len(combos) <= 1:
            results = [_job(p) for p in combos]
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_job, combos))
        return SweepResult(results, names, grid)

    def random_sweep(
        self,
        data: Any,
        param_space: dict[str, Any],
        n_samples: int = 100,
        *,
        seed: int = 42,
        day_end: np.ndarray | None = None,
        day_ids: np.ndarray | None = None,
        day_labels: Sequence[str] | None = None,
        workers: int | None = None,
        tz: str = "America/Chicago",
        roll_hour: int = 17,
    ) -> SweepResult:
        """Randomly sample ``n_samples`` parameter combos from ``param_space``.

        Each entry is either a list/tuple of discrete values, or ``(low, high)``
        (numeric tuple with low < high) for a uniform continuous range.
        """
        rng = np.random.default_rng(int(seed))
        names = list(param_space.keys())
        sampled: dict[str, list[Any]] = {k: [] for k in names}
        combos: list[dict[str, Any]] = []
        for _ in range(int(n_samples)):
            p: dict[str, Any] = {}
            for k in names:
                spec = param_space[k]
                if isinstance(spec, tuple) and len(spec) == 2 and all(isinstance(x, (int, float)) for x in spec) and spec[0] != spec[1]:
                    lo, hi = float(spec[0]), float(spec[1])
                    if lo > hi:
                        lo, hi = hi, lo
                    p[k] = float(rng.uniform(lo, hi))
                else:
                    vals = list(spec) if isinstance(spec, (list, tuple, np.ndarray)) else [spec]
                    p[k] = vals[int(rng.integers(0, len(vals)))]
                sampled[k].append(p[k])
            combos.append(p)
        grid = {k: sorted(set(v)) if all(isinstance(x, (int, float)) for x in v) else list(dict.fromkeys(v)) for k, v in sampled.items()}
        param_names = self._param_names(names)
        multi = self._is_multi(data)
        multi_ctxs = None
        if multi:
            first = next(iter(data.values()))
            cols = tuple(k for k in _io.to_frame(first).keys() if k != "ts_event")
            for key in self._rules:
                self._compile_rule(key, cols, param_names)
            multi_ctxs = [
                self._context(data[sym], day_end=day_end, day_ids=day_ids, day_labels=day_labels,
                              tz=tz, roll_hour=roll_hour)
                for sym in list(data.keys())
            ]
            ctx = None
        else:
            ctx = self._context(data, day_end=day_end, day_ids=day_ids, day_labels=day_labels, tz=tz, roll_hour=roll_hour)
            for key in self._rules:
                self._compile_rule(key, tuple(ctx["columns"].keys()), param_names)
        if workers is None:
            workers = min(4, os.cpu_count() or 1)
        workers = max(1, min(int(workers), len(combos))) if combos else 1
        if not multi:
            native_res = self._native_sweep_results(ctx, combos, param_names, workers)
            if native_res is not None:
                return SweepResult(native_res, names, grid)
        elif multi and multi_ctxs is not None:
            native_res = self._native_multi_sweep_results(
                list(data.keys()), multi_ctxs, combos, param_names, workers, weights=None,
            )
            if native_res is not None:
                return SweepResult(native_res, names, grid)

        def _job(p: dict[str, Any]) -> Result:
            if multi:
                return self._run_multi(
                    data, p, param_names, day_end=day_end, day_ids=day_ids,
                    day_labels=day_labels, record_trades=False, tz=tz,
                    roll_hour=roll_hour, _contexts=multi_ctxs,
                )
            return self._run_one(ctx, p, param_names, record_trades=False)

        if workers == 1 or len(combos) <= 1:
            results = [_job(p) for p in combos]
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_job, combos))
        return SweepResult(results, names, grid)

    @staticmethod
    def _bits_to_indices(bits: np.ndarray, n: int) -> np.ndarray:
        raw = np.ascontiguousarray(bits).view(np.uint8)
        arr = np.unpackbits(raw, bitorder="little")[:n]
        return np.flatnonzero(arr).astype(np.int64)

    def _threshold_template(self, ctx: dict[str, Any] | None, grid: dict[str, list[Any]], names: list[str], multi: bool):
        """Detect ``long: col > p, short: col < -p`` with param-free exits.

        Returns ``(col, pname, thresholds, xl_bits, xs_bits, sl, tp, fee_frac,
        slip_frac)`` when the strategy is exactly this template and no advanced
        feature is enabled, else ``None``.
        """
        if multi or ctx is None or len(names) != 1:
            return None
        if self.trail_spec or self.be_spec or self.max_bars > 0 or self.sizing_mode != "fixed":
            return None
        if bool(self.partial_spec) or self.entry_order_spec.get("type", "market") != "market":
            return None
        pname = names[0]
        if pname in ("stop_ticks", "target_ticks", "rr"):
            return None
        thr_vals = grid.get(pname, [])
        if not thr_vals or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in thr_vals):
            return None
        rules = self._rules
        if not all(isinstance(rules.get(k), (str, type(None))) for k in ("long_entry", "short_entry", "long_exit", "short_exit")):
            return None
        try:
            long_tree = ast.parse(str(rules.get("long_entry")), mode="eval").body
            short_tree = ast.parse(str(rules.get("short_entry")), mode="eval").body
        except SyntaxError:
            return None

        def is_col_op_param(node: ast.AST, col_op: type) -> str | None:
            if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
                return None
            if not isinstance(node.ops[0], col_op):
                return None
            left, right = node.left, node.comparators[0]
            if isinstance(left, ast.Name) and left.id in ctx["columns"]:
                if isinstance(right, ast.Name) and right.id == pname:
                    return left.id
            return None

        def is_col_op_neg_param(node: ast.AST) -> str | None:
            if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
                return None
            if not isinstance(node.ops[0], ast.Lt):
                return None
            left, right = node.left, node.comparators[0]
            if not (isinstance(left, ast.Name) and left.id in ctx["columns"]):
                return None
            if isinstance(right, ast.UnaryOp) and isinstance(right.op, ast.USub) and isinstance(right.operand, ast.Name) and right.operand.id == pname:
                return left.id
            return None

        col = is_col_op_param(long_tree, ast.Gt)
        col_s = is_col_op_neg_param(short_tree)
        if col is None or col_s is None or col != col_s:
            return None
        # exits must be param-independent
        param_names = [pname]
        try:
            for key in ("long_exit", "short_exit"):
                rule = rules.get(key)
                if isinstance(rule, str):
                    ce = self._compile_rule(key, tuple(ctx["columns"].keys()), param_names)
                    if ce is not None and pname in ce.params:
                        return None
        except RuleError:
            return None
        # risk fractions must not depend on the swept param
        sl, tp, fee_frac, slip_frac, trail, be = self._fractions(ctx, {})
        if trail > 0.0 or be > 0.0:
            return None
        dummy = {pname: float(thr_vals[0])}
        params_any = dummy
        xl_bits = self._bits_for_rule("long_exit", ctx, params_any, param_names)
        xs_bits = self._bits_for_rule("short_exit", ctx, params_any, param_names)
        return col, pname, list(thr_vals), xl_bits, xs_bits, sl, tp, fee_frac, slip_frac

    def _slice_context(self, ctx: dict[str, Any], day_slice: tuple[int, int] | None) -> dict[str, Any]:
        if day_slice is None:
            return ctx
        de_orig = ctx["day_end"]
        ndays = len(de_orig)
        d0, d1 = int(day_slice[0]), min(int(day_slice[1]), ndays)
        if d0 < 0 or d0 >= d1:
            raise ValueError("invalid day slice")
        bar_start = 0 if d0 == 0 else int(de_orig[d0 - 1]) + 1
        bar_end = int(de_orig[d1 - 1]) + 1
        frame = ctx["frame"]
        new_frame = {k: np.ascontiguousarray(v[bar_start:bar_end]) for k, v in frame.items()}
        new_de = (de_orig[d0:d1] - bar_start).astype(np.int64)
        new_labels = ctx["day_labels"][d0:d1] if ctx.get("day_labels") is not None else None
        med_close = float(np.median(new_frame["close"])) if len(new_frame["close"]) else ctx["med_close"]
        return {
            "frame": new_frame,
            "n": int(bar_end - bar_start),
            "day_end": new_de,
            "day_labels": new_labels,
            "blocks": kbt.prepare_blocks(new_frame["high"], new_frame["low"]),
            "med_close": med_close,
            "columns": {k: v for k, v in new_frame.items() if k != "ts_event"},
            "static_bits": {},
        }

    def _run_multi_window(
        self,
        symbols: list[str],
        sliced_ctxs: list[dict[str, Any] | None],
        sliced_aligns: list[np.ndarray],
        window_labels: list[Any] | None,
        union_len: int,
        params: dict[str, Any],
        param_names: Sequence[str],
        weights: dict[str, float] | None,
        *,
        record_trades: bool = False,
    ) -> Result:
        if all(ctx is not None for ctx in sliced_ctxs):
            dummy = {sym: {} for sym in symbols}
            return self._run_multi(
                dummy, params, param_names, day_labels=window_labels,
                record_trades=record_trades, weights=weights, _contexts=sliced_ctxs,  # type: ignore[arg-type]
            )
        parts: list[tuple[str, Result] | None] = []
        for si, sym in enumerate(symbols):
            ctx = sliced_ctxs[si]
            if ctx is None:
                parts.append(None)
            else:
                parts.append((sym, self._run_one(ctx, params, param_names, record_trades=record_trades, symbol=sym)))
        w = self._weights_map(symbols, weights)
        res = self._combine_multi_results(symbols, parts, sliced_aligns, w, window_labels, union_len)
        res.params = dict(params)
        res.n_bars = int(sum(int(ctx["n"]) for ctx in sliced_ctxs if ctx is not None))
        return res

    def _walk_forward_multi(
        self,
        data: dict[str, Any],
        params_grid: dict[str, Sequence[Any]] | None,
        *,
        train_days: int,
        test_days: int,
        anchored: bool,
        objective: str,
        workers: int | None,
        day_end: np.ndarray | None,
        day_ids: np.ndarray | None,
        day_labels: Sequence[str] | None,
        weights: dict[str, float] | None,
    ) -> WalkForwardResult:
        symbols = list(data.keys())
        ctxs = [
            self._context(data[sym], day_end=day_end, day_ids=day_ids, day_labels=day_labels)
            for sym in symbols
        ]
        union_labels, aligns, _identity = self._multi_alignment(ctxs, symbols)
        n_days = len(aligns[0]) if aligns else 0
        grid = {k: list(v) for k, v in (params_grid or self.params_spec).items()}
        names = list(grid.keys())
        param_names = self._param_names(names)
        for ctx in ctxs:
            for key in self._rules:
                self._compile_rule(key, tuple(ctx["columns"].keys()), param_names)
        splits = list(_val.walk_forward_splits(n_days, train_days, test_days, anchored=anchored))
        if names:
            combos = [dict(zip(names, vals)) for vals in itertools.product(*(grid[k] for k in names))]
        else:
            combos = [{}]
        w = min(4, os.cpu_count() or 1) if workers is None else max(1, int(workers))
        w = max(1, min(w, len(combos))) if combos else 1
        windows: list[dict[str, Any]] = []
        eq_parts: list[np.ndarray] = []
        for space_idx, (train_idx, test_idx) in enumerate(splits):
            tr_u0, tr_u1 = int(train_idx[0]), int(train_idx[-1]) + 1
            te_u0, te_u1 = int(test_idx[0]), int(test_idx[-1]) + 1
            tr_labels = union_labels[tr_u0:tr_u1] if union_labels is not None else None
            te_labels = union_labels[te_u0:te_u1] if union_labels is not None else None
            tr_ctxs: list[dict[str, Any] | None] = []
            tr_aligns: list[np.ndarray] = []
            for si in range(len(symbols)):
                c, a = self._slice_context_union(ctxs[si], aligns[si], tr_u0, tr_u1)
                tr_ctxs.append(c)
                tr_aligns.append(a if a is not None else np.full(tr_u1 - tr_u0, -1, dtype=np.int64))
            if all(c is None for c in tr_ctxs):
                raise ValueError("walk-forward train window has no bars")

            def _job_train(p: dict[str, Any]) -> Result:
                return self._run_multi_window(
                    symbols, tr_ctxs, tr_aligns, tr_labels, tr_u1 - tr_u0,
                    p, param_names, weights, record_trades=False,
                )

            if w == 1 or len(combos) <= 1:
                train_res = [_job_train(p) for p in combos]
            else:
                with ThreadPoolExecutor(max_workers=w) as ex:
                    train_res = list(ex.map(_job_train, combos))
            best_train = max(
                train_res,
                key=lambda r: (
                    float(r.stats().get(objective)) if r.stats().get(objective) is not None else float("-inf")
                ),
            )
            selected = dict(best_train.params)
            te_ctxs: list[dict[str, Any] | None] = []
            te_aligns: list[np.ndarray] = []
            for si in range(len(symbols)):
                c, a = self._slice_context_union(ctxs[si], aligns[si], te_u0, te_u1)
                te_ctxs.append(c)
                te_aligns.append(a if a is not None else np.full(te_u1 - te_u0, -1, dtype=np.int64))
            if all(c is None for c in te_ctxs):
                raise ValueError("walk-forward test window has no bars")
            test_res = self._run_multi_window(
                symbols, te_ctxs, te_aligns, te_labels, te_u1 - te_u0,
                selected, param_names, weights, record_trades=False,
            )
            tst = test_res.stats()
            windows.append({
                "window": space_idx + 1,
                "train_days": [tr_u0, tr_u1 - 1],
                "test_days": [te_u0, te_u1 - 1],
                "selected_params": selected,
                "train_objective": best_train.stats().get(objective),
                "test_return_pct": float(tst.get("net_return_pct") or 0.0),
                "test_sharpe": tst.get("net_sharpe"),
                "test_trades": tst.get("trades"),
            })
            eq = test_res.day_eq
            if len(eq_parts):
                start_val = eq_parts[-1][-1]
                eq_parts.append(eq / eq[0] * start_val if eq[0] not in (0, np.nan) else eq)
            else:
                eq_parts.append(eq)
        combined = np.concatenate(eq_parts) if eq_parts else np.zeros(0, dtype=np.float64)
        return WalkForwardResult(windows, combined, names)

    def walk_forward(
        self,
        data: Any,
        params_grid: dict[str, Sequence[Any]] | None = None,
        *,
        train_days: int,
        test_days: int,
        anchored: bool = False,
        objective: str = "net_sharpe",
        workers: int | None = None,
        day_end: np.ndarray | None = None,
        day_ids: np.ndarray | None = None,
        day_labels: Sequence[str] | None = None,
        weights: dict[str, float] | None = None,
    ) -> WalkForwardResult:
        """Rolling/anchored walk-forward with parameter re-selection per window."""
        if self._is_multi(data):
            return self._walk_forward_multi(
                data, params_grid, train_days=train_days, test_days=test_days,
                anchored=anchored, objective=objective, workers=workers,
                day_end=day_end, day_ids=day_ids, day_labels=day_labels, weights=weights,
            )
        ctx = self._context(data, day_end=day_end, day_ids=day_ids, day_labels=day_labels)
        n_days = len(ctx["day_end"])
        grid = {k: list(v) for k, v in (params_grid or self.params_spec).items()}
        names = list(grid.keys())
        param_names = self._param_names(names)
        for key in self._rules:
            self._compile_rule(key, tuple(ctx["columns"].keys()), param_names)
        splits = list(_val.walk_forward_splits(n_days, train_days, test_days, anchored=anchored))
        obj_codes = {
            "net_sharpe": 0, "net_return_pct": 1, "profit_factor": 2,
            "calmar": 3, "sortino": 4, "max_drawdown_pct": 5, "trades": 6,
        }
        native_ok = (
            _rust.backend() == "rust"
            and not self._accounting_active()
            and objective in obj_codes
            and all(self._rules.get(k) is None or isinstance(self._rules.get(k), str)
                    for k in ("long_entry", "short_entry", "long_exit", "short_exit"))
            and hasattr(_rust, "walk_forward_run")
            and _rust.load_library() is not None
            and hasattr(_rust.load_library(), "kbt_walk_forward_run")
        )
        if native_ok:
            combos = [dict(zip(names, vals)) for vals in itertools.product(*(grid[k] for k in names))] if names else [{}]
            comps = [self._fraction_components(p) for p in combos]
            p_vals = np.array([[float(p.get(nm, 0.0)) for nm in param_names] for p in combos], dtype=np.float64) if combos else np.zeros((0, len(param_names)), dtype=np.float64)
            if not param_names:
                p_vals = np.zeros((len(combos), 0), dtype=np.float64)
            comp_arrs = [[c[j] for c in comps] for j in range(16)]
            rule_strings = [self._rules.get(k) or "" for k in ("long_entry", "long_exit", "short_entry", "short_exit")]
            order_type_name, _, ttl_val, pfrac_val, _ = self._order_and_partial(ctx)
            size_val = self.sizing_value if self.sizing_value is not None else float(self.contracts)
            size_mode = {"fixed": 0, "risk": 1, "notional": 2, "leverage": 3}.get(self.sizing_mode, 0)
            order_mode = {"market": 0, "limit": 1, "stop": 2}.get(order_type_name, 0)
            w = workers if workers is not None else min(4, os.cpu_count() or 1)
            tr_s = [int(x[0][0]) for x in splits]
            tr_l = [int(len(x[0])) for x in splits]
            te_s = [int(x[1][0]) for x in splits]
            te_l = [int(len(x[1])) for x in splits]
            native = _rust.walk_forward_run(
                ctx["frame"], ctx["columns"], rule_strings, ctx["day_end"],
                tr_s, tr_l, te_s, te_l, param_names, p_vals,
                float(self.contracts), float(self.init_cash), int(self.max_bars),
                size_mode, float(size_val), order_mode, int(ttl_val), float(pfrac_val),
                *comp_arrs, int(obj_codes[objective]), int(w),
            )
            nrows = len(splits)
            windows: list[dict[str, Any]] = []
            for idx, (train_days_idx, test_days_idx) in enumerate(splits):
                ksel = int(native["selected"][idx])
                selected = dict(combos[ksel]) if 0 <= ksel < len(combos) else {}
                tr_obj_v = float(native["train_objective"][idx])
                te_ret_v = float(native["test_return_pct"][idx])
                te_sh_v = float(native["test_sharpe"][idx])
                windows.append({
                    "window": idx + 1,
                    "train_days": [int(train_days_idx[0]), int(train_days_idx[-1])],
                    "test_days": [int(test_days_idx[0]), int(test_days_idx[-1])],
                    "selected_params": selected,
                    "train_objective": None if not math.isfinite(tr_obj_v) else tr_obj_v,
                    "test_return_pct": te_ret_v if math.isfinite(te_ret_v) else 0.0,
                    "test_sharpe": None if not math.isfinite(te_sh_v) else te_sh_v,
                    "test_trades": int(native["test_trades"][idx]),
                })
            return WalkForwardResult(windows, native["combined_equity"], names)
        windows: list[dict[str, Any]] = []
        eq_parts: list[np.ndarray] = []
        for space_idx, (train_days_idx, test_days_idx) in enumerate(splits):
            train_ctx = self._slice_context(ctx, (int(train_days_idx[0]), int(train_days_idx[-1]) + 1))
            test_ctx = self._slice_context(ctx, (int(test_days_idx[0]), int(test_days_idx[-1]) + 1))
            combos = [dict(zip(names, vals)) for vals in itertools.product(*(grid[k] for k in names))] if names else [{}]
            if workers is None:
                w = min(4, os.cpu_count() or 1)
            else:
                w = max(1, int(workers))
            w = max(1, min(w, len(combos))) if combos else 1

            def _job_train(p: dict[str, Any]) -> Result:
                return self._run_one(train_ctx, p, param_names, record_trades=False)

            if w == 1 or len(combos) <= 1:
                train_res = [_job_train(p) for p in combos]
            else:
                with ThreadPoolExecutor(max_workers=w) as ex:
                    train_res = list(ex.map(_job_train, combos))
            best_train = max(
                train_res,
                key=lambda r: (
                    float(r.stats().get(objective)) if r.stats().get(objective) is not None else float("-inf")
                ),
            )
            selected = dict(best_train.params)
            test_res = self._run_one(test_ctx, selected, param_names, record_trades=False)
            tst = test_res.stats()
            windows.append(
                {
                    "window": space_idx + 1,
                    "train_days": [int(train_days_idx[0]), int(train_days_idx[-1])],
                    "test_days": [int(test_days_idx[0]), int(test_days_idx[-1])],
                    "selected_params": selected,
                    "train_objective": best_train.stats().get(objective),
                    "test_return_pct": float(tst.get("net_return_pct") or 0.0),
                    "test_sharpe": tst.get("net_sharpe"),
                    "test_trades": tst.get("trades"),
                }
            )
            eq = test_res.day_eq
            if len(eq_parts):
                start_val = eq_parts[-1][-1]
                eq_parts.append(eq / eq[0] * start_val if eq[0] not in (0, np.nan) else eq)
            else:
                eq_parts.append(eq)
        combined = np.concatenate(eq_parts) if eq_parts else np.zeros(0, dtype=np.float64)
        return WalkForwardResult(windows, combined, names)


def from_signals(
    *,
    open_: Any,
    high: Any,
    low: Any,
    close: Any,
    long_entry: Any,
    long_exit: Any,
    short_entry: Any,
    short_exit: Any,
    day_end: Any,
    contracts: float = 1.0,
    sl_stop: float = 0.0,
    tp_stop: float = 0.0,
    fees_frac: float = 0.0,
    slip_frac: float = 0.0,
    init_cash: float = 100_000.0,
    name: str = "signals",
    day_labels: Sequence[str] | None = None,
) -> Result:
    """Vectorbt-style convenience entry point from four boolean signal arrays."""
    o = np.ascontiguousarray(np.asarray(open_, dtype=np.float64).reshape(-1))
    h = np.ascontiguousarray(np.asarray(high, dtype=np.float64).reshape(-1))
    l = np.ascontiguousarray(np.asarray(low, dtype=np.float64).reshape(-1))
    c = np.ascontiguousarray(np.asarray(close, dtype=np.float64).reshape(-1))
    n = c.shape[0]
    le_b = np.asarray(long_entry, dtype=np.bool_).reshape(-1)
    lx_b = np.asarray(long_exit, dtype=np.bool_).reshape(-1)
    se_b = np.asarray(short_entry, dtype=np.bool_).reshape(-1)
    sx_b = np.asarray(short_exit, dtype=np.bool_).reshape(-1)
    native_bits = None
    if _rust.backend() == "rust" and hasattr(_rust, "prepare_signal_bits"):
        native_bits = _rust.prepare_signal_bits(le_b, lx_b, se_b, sx_b)
    if native_bits is not None:
        e_long, e_short, lx, sx = native_bits
    else:
        le = kbt.to_bits(le_b)
        lx = kbt.to_bits(lx_b)
        se = kbt.to_bits(se_b)
        sx = kbt.to_bits(sx_b)
        e_long = le & ~se
        e_short = se & ~le
    blocks = kbt.prepare_blocks(h, l)
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64).reshape(-1))
    rr = _rust.simulate_fast_bits(
        open_=o, high=h, low=l, close=c,
        long_bits=e_long, short_bits=e_short,
        exit_long_bits=lx, exit_short_bits=sx,
        day_end=de, blocks=blocks,
        contracts=float(contracts), sl_stop=float(sl_stop or 0.0),
        tp_stop=float(tp_stop or 0.0), fees_frac=float(fees_frac),
        slip_frac=float(slip_frac), init_cash=float(init_cash),
    )
    day_eq = rr["day_eq"]
    pnls = rr["pnls"]
    nt = rr["n_trades"]
    mdd = rr["max_drawdown_pct"]
    mdur = rr["max_drawdown_duration_bars"]
    return Result(
        name=name,
        params={},
        day_eq=day_eq / float(init_cash),
        pnls=pnls,
        n_trades=nt,
        max_drawdown_pct=float(mdd),
        max_drawdown_duration_bars=int(mdur),
        init_cash=float(init_cash),
        day_labels=day_labels,
        n_bars=n,
    )
