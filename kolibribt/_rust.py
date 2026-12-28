"""Optional native Rust backend (ctypes C ABI, no pyo3 dependency).

Build with ``bash rust/build.sh``. The Rust core is the only supported
backend (``KOLIBRIBT_BACKEND=rust`` or ``auto``).
"""
from __future__ import annotations

import ctypes
import os
import sys
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np

__all__ = [
    "available",
    "backend",
    "set_backend",
    "load_library",
    "scan_symmetric",
    "simulate_fast_bits",
    "run_threshold",
    "sweep_thresholds",
]

_LIB: ctypes.CDLL | None = None
_LOAD_TRIED = False
_BACKEND = os.environ.get("KOLIBRIBT_BACKEND", "auto").strip().lower() or "auto"
_THREAD_BUFS = threading.local()


def _lib_candidates() -> list[Path]:
    env = os.environ.get("KOLIBRIBT_RUST_LIB")
    names = (
        ["kolibribt_core.dll", "kolibribt_core.dylib", "libkolibribt_core.dylib"]
        if sys.platform == "win32"
        else (["libkolibribt_core.dylib"] if sys.platform == "darwin" else ["libkolibribt_core.so"])
    )
    out: list[Path] = []
    if env:
        out.append(Path(env))
    pkg = Path(__file__).resolve().parent
    repo = pkg.parent
    for n in names:
        out.append(pkg / "_native" / n)
        out.append(pkg / "_lib" / n)
        out.append(repo / "rust" / "target" / "release" / n)
        out.append(repo / "rust" / "target" / "debug" / n)
    return out


def load_library() -> ctypes.CDLL | None:
    global _LIB, _LOAD_TRIED
    if _LIB is not None or _LOAD_TRIED:
        return _LIB
    _LOAD_TRIED = True
    for p in _lib_candidates():
        if p.exists():
            try:
                lib = ctypes.CDLL(str(p))
                _configure(lib)
                _LIB = lib
                return lib
            except OSError:
                continue
    return None


def _configure(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    sz = ctypes.c_size_t
    f64 = ctypes.c_double
    i64 = ctypes.c_int64
    scan_args = [vp, sz, f64, vp, vp, sz]
    lib.kbt_scan_sym_f64.argtypes = scan_args
    lib.kbt_scan_sym_f64.restype = None
    lib.kbt_scan_sym_f32.argtypes = scan_args
    lib.kbt_scan_sym_f32.restype = None
    sim_args = [
        vp, vp, vp, vp, sz,          # prices + n
        vp, vp, vp, vp, sz,          # bitsets + n_words
        vp, sz,                      # day_end, nd
        vp, vp, sz, sz,              # hi_max, lo_min, n_blocks, block_size
        f64, f64, f64, f64, f64, f64,  # contracts..init_cash
        vp, vp, sz, vp, vp, vp,      # day_eq, pnls, cap, nt, dd, dur
    ]
    lib.kbt_simulate_fast_bits.argtypes = sim_args
    lib.kbt_simulate_fast_bits.restype = None
    run_args = [
        vp, f64,                     # feature, thr
        vp, vp, vp, vp, sz,          # prices + n
        vp, vp, sz,                  # xl_bits, xs_bits, n_words
        vp, sz,                      # day_end, nd
        vp, vp, sz, sz,              # hi_max, lo_min, n_blocks, block_size
        f64, f64, f64, f64, f64, f64,
        vp, vp, sz, vp, vp, vp,
    ]
    lib.kbt_run_threshold_f64.argtypes = run_args
    lib.kbt_run_threshold_f64.restype = None
    lib.kbt_run_threshold_f32.argtypes = run_args
    lib.kbt_run_threshold_f32.restype = None
    sweep_args = [
        vp, vp, sz,                  # feature, thresholds, m
        vp, vp, vp, vp, sz,          # open, high, low, close, n
        vp, vp, sz,                  # xl_bits, xs_bits, n_words
        vp, sz,                      # day_end, nd
        vp, vp, sz, sz,              # hi_max, lo_min, n_blocks, block_size
        f64, vp, vp, f64, f64, f64, sz,  # contracts, sls, tps, fee, slip, init, workers
    ]
    lib.kbt_sweep_create_f32.argtypes = sweep_args
    lib.kbt_sweep_create_f32.restype = vp
    lib.kbt_sweep_create_f64.argtypes = sweep_args
    lib.kbt_sweep_create_f64.restype = vp
    lib.kbt_sweep_len.argtypes = [vp]
    lib.kbt_sweep_len.restype = sz
    lib.kbt_sweep_meta.argtypes = [vp, sz, vp, vp, vp]
    lib.kbt_sweep_meta.restype = None
    lib.kbt_sweep_copy_day_eq.argtypes = [vp, sz, vp]
    lib.kbt_sweep_copy_day_eq.restype = None
    lib.kbt_sweep_copy_pnls.argtypes = [vp, sz, vp, sz]
    lib.kbt_sweep_copy_pnls.restype = sz
    if hasattr(lib, "kbt_sweep_pnls_ptr"):
        lib.kbt_sweep_day_eq_ptr.argtypes = [vp, sz]
        lib.kbt_sweep_day_eq_ptr.restype = vp
        lib.kbt_sweep_pnls_ptr.argtypes = [vp, sz]
        lib.kbt_sweep_pnls_ptr.restype = vp
    lib.kbt_sweep_free.argtypes = [vp]
    lib.kbt_sweep_free.restype = None
    if hasattr(lib, "kbt_simulate_advanced"):
        adv_args = [
            vp, vp, vp, vp, sz,           # prices + n
            vp, vp, vp, vp, sz,           # bitsets + n_words
            vp, sz,                       # day_end, nd
            f64, f64, f64, f64, f64, f64,  # contracts..init_cash
            f64, f64, i64,                # trail, be, max_bars
            ctypes.c_int32, f64,          # sizing_mode, size_value
            ctypes.c_int32, f64, i64,     # order_type, offset, ttl
            f64, f64,                     # partial, tp2
            ctypes.c_int32, sz,           # record, max_trades
            vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,  # outputs
        ]
        lib.kbt_simulate_advanced.argtypes = adv_args
        lib.kbt_simulate_advanced.restype = None
    if hasattr(lib, "kbt_microprice"):
        lib.kbt_microprice.argtypes = [vp, vp, vp, vp, sz, vp]
        lib.kbt_microprice.restype = None
        lib.kbt_obi.argtypes = [vp, vp, sz, vp]
        lib.kbt_obi.restype = None
        lib.kbt_depth_imbalance.argtypes = [vp, vp, sz, sz, vp]
        lib.kbt_depth_imbalance.restype = None
        lib.kbt_ofi.argtypes = [vp, vp, vp, vp, sz, vp]
        lib.kbt_ofi.restype = None
        lib.kbt_trade_delta.argtypes = [vp, vp, sz, vp]
        lib.kbt_trade_delta.restype = None
        lib.kbt_trade_flow_imbalance.argtypes = [vp, vp, sz, sz, vp]
        lib.kbt_trade_flow_imbalance.restype = None
        lib.kbt_spread_ticks.argtypes = [vp, vp, sz, f64, vp]
        lib.kbt_spread_ticks.restype = None
        lib.kbt_depth_vwap.argtypes = [vp, vp, sz, sz, f64, ctypes.c_int32, vp, vp]
        lib.kbt_depth_vwap.restype = None
        lib.kbt_simulate_quotes.argtypes = [
            vp, vp, vp, vp, sz, sz,
            vp, vp, vp, vp, vp, sz,
            f64, f64, f64, f64, ctypes.c_int32, ctypes.c_int32,
            f64, f64, f64,
            vp, vp, vp, vp, vp, vp, vp, vp,
            sz, vp, vp, vp,
        ]
        lib.kbt_simulate_quotes.restype = None
        if hasattr(lib, "kbt_l2_features"):
            lib.kbt_l2_features.argtypes = [
                vp, vp, vp, vp, sz, sz, f64, vp, vp, ctypes.c_int32, sz,
                vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
            ]
            lib.kbt_l2_features.restype = None
    if hasattr(lib, "kbt_bs_price"):
        lib.kbt_bs_price.argtypes = [sz, vp, vp, vp, vp, vp, vp, vp, vp]
        lib.kbt_bs_price.restype = None
        lib.kbt_bs_greeks.argtypes = [sz, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp]
        lib.kbt_bs_greeks.restype = None
        lib.kbt_implied_vol.argtypes = [sz, vp, vp, vp, vp, vp, vp, vp, vp]
        lib.kbt_implied_vol.restype = None
        lib.kbt_option_simulate.argtypes = [
            sz, sz,
            vp, vp, vp, vp, vp,
            vp, vp, vp, sz,
            f64, f64, f64, ctypes.c_int32,
            vp, vp, vp, vp, vp, vp, vp, vp,
            sz, vp, vp, vp,
        ]
        lib.kbt_option_simulate.restype = None
    if hasattr(lib, "kbt_ind_shift"):
        lib.kbt_ind_shift.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_diff.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_change.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_rolling_mean.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_rolling_std.argtypes = [vp, sz, i64, i64, vp]
        lib.kbt_ind_rolling_min.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_rolling_max.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_zscore.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_ema.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_wma.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_rsi.argtypes = [vp, sz, i64, vp]
        lib.kbt_ind_true_range.argtypes = [vp, vp, vp, sz, vp]
        lib.kbt_ind_atr.argtypes = [vp, vp, vp, sz, i64, vp]
        lib.kbt_ind_vwap.argtypes = [vp, vp, sz, vp]
        lib.kbt_ind_bb_upper.argtypes = [vp, sz, i64, f64, vp]
        lib.kbt_ind_bb_lower.argtypes = [vp, sz, i64, f64, vp]
        lib.kbt_ind_cross_above.argtypes = [vp, vp, sz, vp]
        lib.kbt_ind_cross_below.argtypes = [vp, vp, sz, vp]
        lib.kbt_ind_clip.argtypes = [vp, sz, f64, f64, vp]
        for _name in (
            "kbt_ind_shift", "kbt_ind_diff", "kbt_ind_change", "kbt_ind_rolling_mean",
            "kbt_ind_rolling_std", "kbt_ind_rolling_min", "kbt_ind_rolling_max",
            "kbt_ind_zscore", "kbt_ind_ema", "kbt_ind_wma", "kbt_ind_rsi",
            "kbt_ind_true_range", "kbt_ind_atr", "kbt_ind_vwap", "kbt_ind_bb_upper",
            "kbt_ind_bb_lower", "kbt_ind_cross_above", "kbt_ind_cross_below", "kbt_ind_clip",
        ):
            getattr(lib, _name).restype = None


    if hasattr(lib, "kbt_io_open"):
        lib.kbt_io_open.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.kbt_io_open.restype = vp
        lib.kbt_io_table_ncols.argtypes = [vp]
        lib.kbt_io_table_ncols.restype = sz
        lib.kbt_io_col_name_ptr.argtypes = [vp, sz]
        lib.kbt_io_col_name_ptr.restype = vp
        lib.kbt_io_col_name_len.argtypes = [vp, sz]
        lib.kbt_io_col_name_len.restype = sz
        lib.kbt_io_col_type.argtypes = [vp, sz]
        lib.kbt_io_col_type.restype = ctypes.c_int32
        lib.kbt_io_col_len.argtypes = [vp, sz]
        lib.kbt_io_col_len.restype = sz
        lib.kbt_io_col_ptr.argtypes = [vp, sz]
        lib.kbt_io_col_ptr.restype = vp
        lib.kbt_io_table_free.argtypes = [vp]
        lib.kbt_io_table_free.restype = None
        if hasattr(lib, "kbt_io_open_proj"):
            lib.kbt_io_open_proj.argtypes = [ctypes.c_char_p, ctypes.c_int, vp, vp, sz]
            lib.kbt_io_open_proj.restype = vp
        if hasattr(lib, "kbt_io_open_chunks"):
            lib.kbt_io_open_chunks.argtypes = [ctypes.c_char_p, ctypes.c_int, vp, vp, sz]
            lib.kbt_io_open_chunks.restype = vp
            lib.kbt_io_col_chunk_count.argtypes = [vp, sz]
            lib.kbt_io_col_chunk_count.restype = sz
            lib.kbt_io_col_chunk_ptr.argtypes = [vp, sz, sz]
            lib.kbt_io_col_chunk_ptr.restype = vp
            lib.kbt_io_col_chunk_len.argtypes = [vp, sz, sz]
            lib.kbt_io_col_chunk_len.restype = sz

    if hasattr(lib, "kbt_prepare_blocks"):
        lib.kbt_prepare_blocks.argtypes = [vp, vp, sz, sz, vp, vp]
        lib.kbt_prepare_blocks.restype = ctypes.c_int32
    if hasattr(lib, "kbt_right_mask_s"):
        lib.kbt_right_mask_s.argtypes = [vp, sz, sz, sz, vp]
        lib.kbt_right_mask_s.restype = ctypes.c_int32
    if hasattr(lib, "kbt_options_model_prices"):
        lib.kbt_options_model_prices.argtypes = [
            sz, sz, vp, vp, vp, vp, vp, f64, f64, f64, vp, vp,
        ]
        lib.kbt_options_model_prices.restype = None
    if hasattr(lib, "kbt_options_prepare_premiums"):
        lib.kbt_options_prepare_premiums.argtypes = [sz, sz] + [vp] * 8 + [sz]
        lib.kbt_options_prepare_premiums.restype = ctypes.c_int32
    if hasattr(lib, "kbt_options_expiry_payoff"):
        lib.kbt_options_expiry_payoff.argtypes = [sz, vp, sz, vp, vp, vp, vp, vp, vp, ctypes.c_int32, vp]
        lib.kbt_options_expiry_payoff.restype = ctypes.c_int32

    if hasattr(lib, "kbt_trading_day_chicago"):
        lib.kbt_trading_day_chicago.argtypes = [vp, sz, ctypes.c_int64, vp, vp, vp, vp]
        lib.kbt_trading_day_chicago.restype = ctypes.c_int32

    if hasattr(lib, "kbt_pack_bits"):
        lib.kbt_pack_bits.argtypes = [vp, sz, vp]
        lib.kbt_pack_bits.restype = None
        lib.kbt_bits_from_indices.argtypes = [vp, sz, sz, vp]
        lib.kbt_bits_from_indices.restype = None
    if hasattr(lib, "kbt_report_svg_polyline"):
        lib.kbt_report_svg_polyline.argtypes = [vp, sz, ctypes.c_int32, ctypes.c_int32, vp, sz, vp, vp]
        lib.kbt_report_svg_polyline.restype = ctypes.c_int32
        lib.kbt_report_free.argtypes = [vp, sz]
        lib.kbt_report_free.restype = None
    if hasattr(lib, "kbt_count_bits"):
        lib.kbt_count_bits.argtypes = [vp, sz]
        lib.kbt_count_bits.restype = ctypes.c_uint64
    for _scan_name in ("kbt_scan_indices_f64", "kbt_scan_indices_f32"):
        if hasattr(lib, _scan_name):
            getattr(lib, _scan_name).argtypes = [vp, sz, f64, ctypes.c_int32, vp, vp, vp]
            getattr(lib, _scan_name).restype = None
    for _scan_name in ("kbt_scan_indices_f64", "kbt_scan_indices_f32"):
        if hasattr(lib, _scan_name):
            getattr(lib, _scan_name).argtypes = [vp, sz, f64, ctypes.c_int32, vp, vp, vp]
            getattr(lib, _scan_name).restype = None
    for _nm in ("kbt_scan_indices_count_f64", "kbt_scan_indices_count_f32"):
        if hasattr(lib, _nm):
            getattr(lib, _nm).argtypes = [vp, sz, f64, ctypes.c_int32, vp]
            getattr(lib, _nm).restype = None
    for _nm in ("kbt_scan_indices_fill_f64", "kbt_scan_indices_fill_f32"):
        if hasattr(lib, _nm):
            getattr(lib, _nm).argtypes = [vp, sz, f64, ctypes.c_int32, vp, vp]
            getattr(lib, _nm).restype = None
    if hasattr(lib, "kbt_prepare_signal_indices_count"):
        lib.kbt_prepare_signal_indices_count.argtypes = [vp, vp, vp, vp, sz, vp]
        lib.kbt_prepare_signal_indices_count.restype = None
    if hasattr(lib, "kbt_prepare_signal_indices_fill"):
        lib.kbt_prepare_signal_indices_fill.argtypes = [vp, vp, vp, vp, sz, vp, vp, vp, vp]
        lib.kbt_prepare_signal_indices_fill.restype = None
    if hasattr(lib, "kbt_prepare_signal_indices"):
        lib.kbt_prepare_signal_indices.argtypes = [vp, vp, vp, vp, sz] + [vp] * 5
        lib.kbt_prepare_signal_indices.restype = None
    if hasattr(lib, "kbt_prepare_signal_bits"):
        lib.kbt_prepare_signal_bits.argtypes = [vp, vp, vp, vp, sz] + [vp] * 4
        lib.kbt_prepare_signal_bits.restype = None
    for _bs_name in ("kbt_bitsets_symmetric_f64", "kbt_bitsets_symmetric_f32"):
        if hasattr(lib, _bs_name):
            getattr(lib, _bs_name).argtypes = [vp, sz, vp, sz, vp, vp]
            getattr(lib, _bs_name).restype = None
    if hasattr(lib, "kbt_metric_monthly_returns"):
        lib.kbt_metric_monthly_returns.argtypes = [vp, sz, vp, vp]
        lib.kbt_metric_monthly_returns.restype = sz
    if hasattr(lib, "kbt_metric_drawdown_episodes"):
        lib.kbt_metric_drawdown_episodes.argtypes = [vp, sz] + [vp] * 5
        lib.kbt_metric_drawdown_episodes.restype = sz

def io_parquet_available() -> bool:
    lib = load_library()
    return lib is not None and hasattr(lib, "kbt_io_parquet_to_bin")


def io_table_to_json(path: str, fmt: str) -> str:
    lib = load_library()
    fn_name = {"parquet": "kbt_io_parquet_to_json", "feather": "kbt_io_feather_to_json",
               "arrow": "kbt_io_feather_to_json", "ipc": "kbt_io_feather_to_json"}.get(fmt)
    if lib is None or fn_name is None or not hasattr(lib, fn_name):
        raise RuntimeError(f"Rust {fmt} IO unavailable")
    fn = getattr(lib, fn_name)
    if not getattr(lib, "_kbt_io_pq_cfg", False):
        fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        lib._kbt_io_pq_cfg = True
    pb = str(path).encode("utf-8")
    need = ctypes.c_size_t(0)
    rc = fn(pb, 0, 0, ctypes.byref(need))
    if rc not in (0, 2):
        raise ValueError(f"Rust {fmt} parse failed (code {rc})")
    buf = ctypes.create_string_buffer(int(need.value))
    rc = fn(pb, buf, int(need.value), ctypes.byref(need))
    if rc != 0:
        raise ValueError(f"Rust {fmt} parse failed (code {rc})")
    return buf.raw[: int(need.value)].decode("utf-8")


def wf_splits(n_days, train_days, test_days, anchored):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_walk_forward_splits"):
        return None
    if not getattr(lib, "_kbt_wf_cfg", False):
        vp, sz, i64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64
        lib.kbt_walk_forward_splits.argtypes = [i64, i64, i64, ctypes.c_int32, vp, vp, vp, vp, sz]
        lib.kbt_walk_forward_splits.restype = i64
        lib._kbt_wf_cfg = True
    cap = max(1, int(n_days))
    ts = np.empty(cap, dtype=np.int64); tl = np.empty(cap, dtype=np.int64)
    xs = np.empty(cap, dtype=np.int64); xl = np.empty(cap, dtype=np.int64)
    n = int(lib.kbt_walk_forward_splits(int(n_days), int(train_days), int(test_days), int(bool(anchored)),
        ts.ctypes.data, tl.ctypes.data, xs.ctypes.data, xl.ctypes.data, cap))
    if n < 0:
        raise ValueError("train_days and test_days must be >= 1")
    return [(int(ts[i]), int(ts[i] + tl[i]), int(xs[i]), int(xs[i] + xl[i])) for i in range(n)]


def strategy_available() -> bool:
    lib = load_library()
    return lib is not None and hasattr(lib, "kbt_strategy_run")



def _configure_strategy(lib: ctypes.CDLL) -> None:
    if not hasattr(lib, "kbt_strategy_run"):
        return
    vp, sz, f64, i64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_double, ctypes.c_int64
    lib.kbt_strategy_run.argtypes = (
        [vp, sz] * 4 + [sz, sz, vp, vp, sz, vp, vp, vp, sz]
        + [f64] * 6 + [f64, f64, i64] + [ctypes.c_int32, f64, ctypes.c_int32, f64, i64]
        + [f64, f64, ctypes.c_int32] + [vp, vp, sz, sz] + [vp] * 8 + [vp, vp, vp, vp, vp, sz]
    )
    lib.kbt_strategy_run.restype = ctypes.c_int
    lib.kbt_free_f64.argtypes = [vp, sz]; lib.kbt_free_f64.restype = None
    lib.kbt_free_i64.argtypes = [vp, sz]; lib.kbt_free_i64.restype = None
    lib.kbt_free_i32.argtypes = [vp, sz]; lib.kbt_free_i32.restype = None
    i32 = ctypes.c_int32
    if hasattr(lib, "kbt_multi_run"):
        lib.kbt_multi_run.argtypes = (
            [sz, vp, vp, vp, vp, vp, vp]
            + [vp, sz] * 4
            + [sz, vp, vp, vp]
            + [f64, f64, i64, i32, f64, i32, i64, f64]
            + [vp] * 8
            + [i32]
            + [vp] * 9
            + [vp, vp, vp, vp, vp, vp, sz]
        )
        lib.kbt_multi_run.restype = ctypes.c_int
    if hasattr(lib, "kbt_strategy_sweep_run"):
        lib.kbt_strategy_sweep_run.argtypes = (
            [sz, sz, vp, vp, vp, sz]
            + [sz, sz, vp, vp]
            + [vp, sz] * 4
            + [f64, f64, i64, i32, f64, i32, i64, f64]
            + [vp] * 16
            + [f64, sz, vp, sz]
        )
        lib.kbt_strategy_sweep_run.restype = vp
        lib.kbt_strategy_sweep_len.argtypes = [vp]
        lib.kbt_strategy_sweep_len.restype = sz
        lib.kbt_strategy_sweep_meta.argtypes = [vp, sz, vp, vp, vp]
        lib.kbt_strategy_sweep_meta.restype = None
        lib.kbt_strategy_sweep_copy_day_eq.argtypes = [vp, sz, vp]
        lib.kbt_strategy_sweep_copy_day_eq.restype = None
        lib.kbt_strategy_sweep_copy_pnls.argtypes = [vp, sz, vp, sz]
        lib.kbt_strategy_sweep_copy_pnls.restype = sz
        lib.kbt_strategy_sweep_day_eq_ptr.argtypes = [vp, sz]
        lib.kbt_strategy_sweep_day_eq_ptr.restype = vp
        lib.kbt_strategy_sweep_pnls_ptr.argtypes = [vp, sz]
        lib.kbt_strategy_sweep_pnls_ptr.restype = vp
        lib.kbt_strategy_sweep_free.argtypes = [vp]
        lib.kbt_strategy_sweep_free.restype = None
    if hasattr(lib, "kbt_multi_sweep_run"):
        lib.kbt_multi_sweep_run.argtypes = (
            [sz, vp, vp, vp, vp, vp, vp]
            + [sz, sz, vp, vp]
            + [vp, sz] * 4
            + [vp, vp]
            + [f64, f64, i64, i32, f64, i32, i64, f64]
            + [vp] * 16
            + [sz, vp, sz]
        )
        lib.kbt_multi_sweep_run.restype = vp
    if hasattr(lib, "kbt_walk_forward_run"):
        lib.kbt_walk_forward_run.argtypes = (
            [sz, sz, vp, vp, vp, sz, sz]
            + [vp, vp, vp, vp]
            + [sz, sz, vp, vp]
            + [vp, sz] * 4
            + [f64, f64, i64, i32, f64, i32, i64, f64]
            + [vp] * 16
            + [i32, sz]
            + [vp, vp, vp, vp, vp, vp, vp, vp, sz]
        )
        lib.kbt_walk_forward_run.restype = ctypes.c_int


def _take_f64(ptr, n):
    if not ptr or not ptr.value or n <= 0:
        return np.empty(0, dtype=np.float64)
    arr = np.ctypeslib.as_array(ctypes.cast(ctypes.c_void_p(ptr.value), ctypes.POINTER(ctypes.c_double)), shape=(n,)).copy()
    return arr


def _take_i64(ptr, n):
    if not ptr or not ptr.value or n <= 0:
        return np.empty(0, dtype=np.int64)
    return np.ctypeslib.as_array(ctypes.cast(ctypes.c_void_p(ptr.value), ctypes.POINTER(ctypes.c_int64)), shape=(n,)).copy()


def _take_i32(ptr, n):
    if not ptr or not ptr.value or n <= 0:
        return np.empty(0, dtype=np.int32)
    return np.ctypeslib.as_array(ctypes.cast(ctypes.c_void_p(ptr.value), ctypes.POINTER(ctypes.c_int32)), shape=(n,)).copy()


def strategy_run(
    frame, columns, rule_strings, param_names, param_values, day_end,
    contracts, sl_stop, tp_stop, fee_frac, slip_frac, init_cash,
    trail_frac, be_trigger_frac, max_bars, sizing_mode, size_value,
    entry_order_type, entry_offset_frac, entry_ttl, partial_frac, tp2_frac,
    record_trades, blocks=None,
):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_strategy_run"):
        raise RuntimeError("Rust strategy runner unavailable")
    _configure_strategy(lib)
    n = int(np.asarray(frame["close"]).reshape(-1).shape[0])
    base = ["open", "high", "low", "close"]
    names = base + [k for k in columns if k not in base]
    arrays = []
    for name in names:
        a = frame[name] if name in base else columns[name]
        arrays.append(np.ascontiguousarray(np.asarray(a, dtype=np.float64).reshape(-1)))
    if any(a.shape[0] != n for a in arrays):
        raise ValueError("columns must have the same length")
    ptrs = (ctypes.c_void_p * len(arrays))(*[int(a.ctypes.data) for a in arrays])
    c_names = (ctypes.c_char_p * len(names))(*[nm.encode() for nm in names])
    p_names = [str(x) for x in param_names]
    p_arr = (ctypes.c_char_p * len(p_names))(*[nm.encode() for nm in p_names]) if p_names else None
    p_vals = np.ascontiguousarray(np.asarray(param_values, dtype=np.float64)) if param_values else np.zeros(0)
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64).reshape(-1))
    nd = de.shape[0]
    rules_enc = [str(x or "").encode("utf-8") for x in rule_strings]
    if blocks is not None:
        hi, lo_blk, bs = blocks
        hi_arr = np.ascontiguousarray(np.asarray(hi, dtype=np.float64))
        lo_arr = np.ascontiguousarray(np.asarray(lo_blk, dtype=np.float64))
        hi_ptr = int(hi_arr.ctypes.data) if hi_arr.size else 0
        lo_ptr = int(lo_arr.ctypes.data) if lo_arr.size else 0
        n_blocks = int(hi_arr.shape[0])
        block_size = int(bs)
    else:
        hi_arr = lo_arr = None
        hi_ptr = lo_ptr = 0
        n_blocks = 0
        block_size = 0
    outs = [ctypes.c_void_p() for _ in range(8)]
    nt = ctypes.c_int64(0); dd = ctypes.c_double(0.0); dur = ctypes.c_int64(0); cap = ctypes.c_size_t(0)
    err = ctypes.create_string_buffer(1024)
    rc = lib.kbt_strategy_run(
        rules_enc[0], len(rules_enc[0]), rules_enc[1], len(rules_enc[1]),
        rules_enc[2], len(rules_enc[2]), rules_enc[3], len(rules_enc[3]),
        n, len(arrays), ctypes.cast(c_names, ctypes.c_void_p), ctypes.cast(ptrs, ctypes.c_void_p),
        len(p_names), ctypes.cast(p_arr, ctypes.c_void_p) if p_arr else 0,
        int(p_vals.ctypes.data) if len(p_vals) else 0,
        de.ctypes.data, nd,
        float(contracts), float(sl_stop), float(tp_stop), float(fee_frac), float(slip_frac), float(init_cash),
        float(trail_frac), float(be_trigger_frac), int(max_bars),
        int(sizing_mode), float(size_value), int(entry_order_type), float(entry_offset_frac), int(entry_ttl),
        float(partial_frac), float(tp2_frac), 1 if record_trades else 0,
        hi_ptr, lo_ptr, n_blocks, block_size,
        *[ctypes.byref(x) for x in outs],
        ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur), ctypes.byref(cap),
        err, len(err),
    )
    if rc != 0:
        raise ValueError(err.value.decode("utf-8", "replace") or "strategy run error")
    k = int(nt.value); c = int(cap.value)
    owner = _ResultOwner(lib)
    owner.add(int(outs[0].value or 0), nd, 0)
    owner.add(int(outs[1].value or 0), c, 0)
    day_eq = _owned_view(int(outs[0].value), nd, np.float64, owner) if nd > 0 else np.empty(0, dtype=np.float64)
    pnls = _owned_view(int(outs[1].value), c, np.float64, owner)[:k] if c > 0 else np.empty(0, dtype=np.float64)
    if record_trades:
        for i, kind in ((2, 1), (3, 1), (4, 0), (5, 0), (6, 2), (7, 2)):
            owner.add(int(outs[i].value or 0), c, kind)
        ei = _owned_view(int(outs[2].value), c, np.int64, owner)[:k]
        xi = _owned_view(int(outs[3].value), c, np.int64, owner)[:k]
        ep = _owned_view(int(outs[4].value), c, np.float64, owner)[:k]
        xp = _owned_view(int(outs[5].value), c, np.float64, owner)[:k]
        side = _owned_view(int(outs[6].value), c, np.int32, owner)[:k].astype(np.int8)
        reason = _owned_view(int(outs[7].value), c, np.int32, owner)[:k].astype(np.int8)
    else:
        ei = np.empty(0, dtype=np.int64); xi = np.empty(0, dtype=np.int64)
        ep = np.empty(0, dtype=np.float64); xp = np.empty(0, dtype=np.float64)
        side = np.empty(0, dtype=np.int8); reason = np.empty(0, dtype=np.int8)
    return {
        "day_eq": day_eq, "pnls": pnls, "entry_idx": ei, "exit_idx": xi,
        "entry_price": ep, "exit_price": xp, "side": side, "reason": reason,
        "n_trades": k, "max_drawdown_pct": float(dd.value),
        "max_drawdown_duration_bars": int(dur.value),
    }


def strategy_run_multi(
    frames, rule_strings, param_names, param_values, weights,
    contracts, init_cash, max_bars, sizing_mode, size_value,
    entry_order_type, entry_ttl, partial_frac,
    sl_sym, tp_sym, fee_sym, slip_sym, trail_sym, be_sym, off_sym, tp2_sym,
    record_trades,
):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_multi_run"):
        raise RuntimeError("Rust multi-symbol runner unavailable")
    _configure_strategy(lib)
    S = len(frames)
    flat_names: list[bytes] = []
    flat_ptrs: list[int] = []
    keep: list[np.ndarray] = []
    sym_n = []
    sym_ncols = []
    de_ptrs = []
    de_lens = []
    for fr in frames:
        arrays = []
        for name in fr["names"]:
            src = fr["frame"][name] if name in fr["frame"] else fr["columns"][name]
            arr = np.ascontiguousarray(np.asarray(src, dtype=np.float64).reshape(-1))
            keep.append(arr)
            arrays.append(arr)
        if arrays and any(a.shape[0] != arrays[0].shape[0] for a in arrays):
            raise ValueError("columns must have the same length")
        sym_n.append(int(arrays[0].shape[0]) if arrays else 0)
        sym_ncols.append(len(fr["names"]))
        for name, arr in zip(fr["names"], arrays):
            flat_names.append(str(name).encode())
            flat_ptrs.append(int(arr.ctypes.data))
        de = np.ascontiguousarray(np.asarray(fr["day_end"], dtype=np.int64).reshape(-1))
        keep.append(de)
        de_ptrs.append(int(de.ctypes.data))
        de_lens.append(int(de.shape[0]))
    c_n = ctypes.c_size_t
    names_arr = (ctypes.c_char_p * len(flat_names))(*flat_names) if flat_names else None
    ptrs_arr = (ctypes.c_void_p * len(flat_ptrs))(*flat_ptrs) if flat_ptrs else None
    de_ptr_arr = (ctypes.c_void_p * S)(*de_ptrs)
    p_names = [str(x) for x in param_names]
    p_name_arr = (ctypes.c_char_p * len(p_names))(*[nm.encode() for nm in p_names]) if p_names else None
    p_vals = np.ascontiguousarray(np.asarray(param_values, dtype=np.float64)) if len(param_values) else np.zeros(0)
    w_arr = np.ascontiguousarray(np.asarray(weights, dtype=np.float64))
    rules_enc = [str(x or "").encode("utf-8") for x in rule_strings]
    sym_arrays = []
    for arr_like in (sl_sym, tp_sym, fee_sym, slip_sym, trail_sym, be_sym, off_sym, tp2_sym):
        a = np.ascontiguousarray(np.asarray(arr_like, dtype=np.float64))
        keep.append(a)
        sym_arrays.append(a)
    outs = [ctypes.c_void_p() for _ in range(9)]
    nt = ctypes.c_int64(0); dd = ctypes.c_double(0.0); dur = ctypes.c_int64(0)
    cap = ctypes.c_size_t(0); nd = ctypes.c_size_t(0)
    err = ctypes.create_string_buffer(2048)
    rc = lib.kbt_multi_run(
        S, (c_n * S)(*sym_n), (c_n * S)(*sym_ncols),
        ctypes.cast(names_arr, ctypes.c_void_p) if names_arr is not None else 0,
        ctypes.cast(ptrs_arr, ctypes.c_void_p) if ptrs_arr is not None else 0,
        ctypes.cast(de_ptr_arr, ctypes.c_void_p), (c_n * S)(*de_lens),
        rules_enc[0], len(rules_enc[0]), rules_enc[1], len(rules_enc[1]),
        rules_enc[2], len(rules_enc[2]), rules_enc[3], len(rules_enc[3]),
        len(p_names), ctypes.cast(p_name_arr, ctypes.c_void_p) if p_name_arr is not None else 0,
        int(p_vals.ctypes.data) if len(p_vals) else 0, int(w_arr.ctypes.data),
        float(contracts), float(init_cash), int(max_bars), int(sizing_mode), float(size_value),
        int(entry_order_type), int(entry_ttl), float(partial_frac),
        *[int(a.ctypes.data) for a in sym_arrays],
        1 if record_trades else 0,
        *[ctypes.byref(x) for x in outs],
        ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur), ctypes.byref(cap), ctypes.byref(nd),
        err, len(err),
    )
    if rc != 0:
        raise ValueError(err.value.decode("utf-8", "replace") or "multi-symbol run error")
    k = int(nt.value); c = int(cap.value); ndv = int(nd.value)
    owner = _ResultOwner(lib)
    owner.add(int(outs[0].value or 0), ndv, 0)
    owner.add(int(outs[1].value or 0), k, 0)
    owner.add(int(outs[8].value or 0), S, 1)
    if record_trades:
        for i, kind in ((2, 1), (3, 1), (4, 0), (5, 0), (6, 2), (7, 2)):
            owner.add(int(outs[i].value or 0), k, kind)
        trades_out = {
            "entry_idx": _owned_view(int(outs[2].value), k, np.int64, owner)[:k],
            "exit_idx": _owned_view(int(outs[3].value), k, np.int64, owner)[:k],
            "entry_price": _owned_view(int(outs[4].value), k, np.float64, owner)[:k],
            "exit_price": _owned_view(int(outs[5].value), k, np.float64, owner)[:k],
            "side": _owned_view(int(outs[6].value), k, np.int32, owner)[:k].astype(np.int8),
            "reason": _owned_view(int(outs[7].value), k, np.int32, owner)[:k].astype(np.int8),
        }
    else:
        trades_out = {
            "entry_idx": np.empty(0, dtype=np.int64), "exit_idx": np.empty(0, dtype=np.int64),
            "entry_price": np.empty(0, dtype=np.float64), "exit_price": np.empty(0, dtype=np.float64),
            "side": np.empty(0, dtype=np.int8), "reason": np.empty(0, dtype=np.int8),
        }
    out = {
        "day_eq": _owned_view(int(outs[0].value), ndv, np.float64, owner) if ndv > 0 else np.empty(0, dtype=np.float64),
        "pnls": _owned_view(int(outs[1].value), k, np.float64, owner)[:k] if k > 0 else np.empty(0, dtype=np.float64),
        **trades_out,
        "sym_nt": _owned_view(int(outs[8].value), S, np.int64, owner) if S > 0 else np.empty(0, dtype=np.int64),
        "n_trades": k,
        "max_drawdown_pct": float(dd.value),
        "max_drawdown_duration_bars": int(dur.value),
    }
    return out


def multi_sweep_run(
    frames, rule_strings, param_names, param_values, weights, sym_med,
    contracts, init_cash, max_bars, sizing_mode, size_value,
    entry_order_type, entry_ttl, partial_frac,
    sl_c, sl_s, tp_c, tp_s, fee_c, fee_s, slip_c, slip_s,
    trail_c, trail_s, be_c, be_s, off_c, off_s, tp2_c, tp2_s,
    workers,
):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_multi_sweep_run"):
        raise RuntimeError("Rust multi-symbol sweep runner unavailable")
    _configure_strategy(lib)
    S = len(frames)
    flat_names: list[bytes] = []
    flat_ptrs: list[int] = []
    keep: list[np.ndarray] = []
    sym_n = []
    sym_ncols = []
    de_ptrs = []
    de_lens = []
    for fr in frames:
        arrays = []
        for name in fr["names"]:
            src = fr["frame"][name] if name in fr["frame"] else fr["columns"][name]
            arr = np.ascontiguousarray(np.asarray(src, dtype=np.float64).reshape(-1))
            keep.append(arr)
            arrays.append(arr)
        if arrays and any(a.shape[0] != arrays[0].shape[0] for a in arrays):
            raise ValueError("columns must have the same length")
        sym_n.append(int(arrays[0].shape[0]) if arrays else 0)
        sym_ncols.append(len(fr["names"]))
        for name, arr in zip(fr["names"], arrays):
            flat_names.append(str(name).encode())
            flat_ptrs.append(int(arr.ctypes.data))
        de = np.ascontiguousarray(np.asarray(fr["day_end"], dtype=np.int64).reshape(-1))
        keep.append(de)
        de_ptrs.append(int(de.ctypes.data))
        de_lens.append(int(de.shape[0]))
    c_n = ctypes.c_size_t
    names_arr = (ctypes.c_char_p * len(flat_names))(*flat_names) if flat_names else None
    ptrs_arr = (ctypes.c_void_p * len(flat_ptrs))(*flat_ptrs) if flat_ptrs else None
    de_ptr_arr = (ctypes.c_void_p * S)(*de_ptrs)
    p_names = [str(x) for x in param_names]
    p_name_arr = (ctypes.c_char_p * len(p_names))(*[nm.encode() for nm in p_names]) if p_names else None
    pv = np.ascontiguousarray(np.asarray(param_values, dtype=np.float64))
    m = int(pv.shape[0]) if pv.ndim == 2 else 1
    p_vals = pv.reshape(m, -1)
    w_arr = np.ascontiguousarray(np.asarray(weights, dtype=np.float64))
    med_arr = np.ascontiguousarray(np.asarray(sym_med, dtype=np.float64))
    rules_enc = [str(x or "").encode("utf-8") for x in rule_strings]
    frac_arrays = [np.ascontiguousarray(np.asarray(a, dtype=np.float64)) for a in (
        sl_c, sl_s, tp_c, tp_s, fee_c, fee_s, slip_c, slip_s,
        trail_c, trail_s, be_c, be_s, off_c, off_s, tp2_c, tp2_s,
    )]
    err = ctypes.create_string_buffer(2048)
    handle = lib.kbt_multi_sweep_run(
        S, (c_n * S)(*sym_n), (c_n * S)(*sym_ncols),
        ctypes.cast(names_arr, ctypes.c_void_p) if names_arr is not None else 0,
        ctypes.cast(ptrs_arr, ctypes.c_void_p) if ptrs_arr is not None else 0,
        ctypes.cast(de_ptr_arr, ctypes.c_void_p), (c_n * S)(*de_lens),
        m, len(p_names), ctypes.cast(p_name_arr, ctypes.c_void_p) if p_name_arr is not None else 0,
        int(p_vals.ctypes.data) if p_vals.size else 0,
        rules_enc[0], len(rules_enc[0]), rules_enc[1], len(rules_enc[1]),
        rules_enc[2], len(rules_enc[2]), rules_enc[3], len(rules_enc[3]),
        int(w_arr.ctypes.data), int(med_arr.ctypes.data),
        float(contracts), float(init_cash), int(max_bars), int(sizing_mode), float(size_value),
        int(entry_order_type), int(entry_ttl), float(partial_frac),
        *[int(a.ctypes.data) for a in frac_arrays],
        int(workers), err, len(err),
    )
    if not handle:
        raise ValueError(err.value.decode("utf-8", "replace") or "multi-symbol sweep error")
    nd = int(np.asarray(frames[0]["day_end"], dtype=np.int64).reshape(-1).shape[0]) if frames else 0
    cnt = int(lib.kbt_strategy_sweep_len(handle))
    if nd > 0 and hasattr(lib, "kbt_strategy_sweep_pnls_ptr"):
        hval = ctypes.c_void_p(handle).value if not isinstance(handle, int) else handle
        owner = _StrategySweepOwner(lib, hval)
        out = []
        for idx in range(cnt):
            nt = ctypes.c_int64(0); dd = ctypes.c_double(0.0); dur = ctypes.c_int64(0)
            lib.kbt_strategy_sweep_meta(handle, idx, ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur))
            k = int(nt.value)
            eq_ptr = int(lib.kbt_strategy_sweep_day_eq_ptr(handle, idx) or 0)
            day_eq = _owned_view(eq_ptr, nd, np.float64, owner) if eq_ptr else np.empty(nd, dtype=np.float64)
            if k > 0:
                p_ptr = int(lib.kbt_strategy_sweep_pnls_ptr(handle, idx) or 0)
                pnls = _owned_view(p_ptr, k, np.float64, owner) if p_ptr else np.empty(k, dtype=np.float64)
            else:
                pnls = np.empty(0, dtype=np.float64)
            out.append({
                "day_eq": day_eq, "pnls": pnls, "n_trades": k,
                "max_drawdown_pct": float(dd.value), "max_drawdown_duration_bars": int(dur.value),
            })
        return out
    lib.kbt_strategy_sweep_free(handle)
    raise RuntimeError("zero-copy multi-symbol sweep output unavailable")


def strategy_sweep_run(
    frame, columns, rule_strings, day_end,
    param_names, param_values,
    contracts, init_cash, max_bars, sizing_mode, size_value,
    entry_order_type, entry_ttl, partial_frac,
    sl_c, sl_s, tp_c, tp_s, fee_c, fee_s, slip_c, slip_s,
    trail_c, trail_s, be_c, be_s, off_c, off_s, tp2_c, tp2_s,
    med_close, workers,
):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_strategy_sweep_run"):
        raise RuntimeError("Rust strategy sweep runner unavailable")
    _configure_strategy(lib)
    base = ["open", "high", "low", "close"]
    names = base + [k for k in columns if k not in base]
    arrays = []
    for name in names:
        a = frame[name] if name in frame else columns[name]
        arrays.append(np.ascontiguousarray(np.asarray(a, dtype=np.float64).reshape(-1)))
    n = int(arrays[0].shape[0])
    if any(a.shape[0] != n for a in arrays):
        raise ValueError("columns must have the same length")
    ptrs = (ctypes.c_void_p * len(arrays))(*[int(a.ctypes.data) for a in arrays])
    c_names = (ctypes.c_char_p * len(names))(*[str(nm).encode() for nm in names])
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64).reshape(-1))
    p_names = [str(x) for x in param_names]
    p_name_arr = (ctypes.c_char_p * len(p_names))(*[nm.encode() for nm in p_names]) if p_names else None
    pv = np.ascontiguousarray(np.asarray(param_values, dtype=np.float64))
    m = int(pv.shape[0]) if pv.ndim == 2 else 1
    p_vals = pv.reshape(m, -1)
    rules_enc = [str(x or "").encode("utf-8") for x in rule_strings]
    frac_arrays = [np.ascontiguousarray(np.asarray(a, dtype=np.float64)) for a in (
        sl_c, sl_s, tp_c, tp_s, fee_c, fee_s, slip_c, slip_s,
        trail_c, trail_s, be_c, be_s, off_c, off_s, tp2_c, tp2_s,
    )]
    err = ctypes.create_string_buffer(2048)
    handle = lib.kbt_strategy_sweep_run(
        n, len(arrays), ctypes.cast(c_names, ctypes.c_void_p), ctypes.cast(ptrs, ctypes.c_void_p),
        de.ctypes.data, de.shape[0], m, len(p_names),
        ctypes.cast(p_name_arr, ctypes.c_void_p) if p_name_arr is not None else 0,
        int(p_vals.ctypes.data) if p_vals.size else 0,
        rules_enc[0], len(rules_enc[0]), rules_enc[1], len(rules_enc[1]),
        rules_enc[2], len(rules_enc[2]), rules_enc[3], len(rules_enc[3]),
        float(contracts), float(init_cash), int(max_bars), int(sizing_mode), float(size_value),
        int(entry_order_type), int(entry_ttl), float(partial_frac),
        *[int(a.ctypes.data) for a in frac_arrays],
        float(med_close), int(workers), err, len(err),
    )
    if not handle:
        raise ValueError(err.value.decode("utf-8", "replace") or "strategy sweep error")
    nd = int(de.shape[0])
    cnt = int(lib.kbt_strategy_sweep_len(handle))
    if nd > 0 and hasattr(lib, "kbt_strategy_sweep_pnls_ptr"):
        hval = ctypes.c_void_p(handle).value if not isinstance(handle, int) else handle
        owner = _StrategySweepOwner(lib, hval)
        out = []
        for idx in range(cnt):
            nt = ctypes.c_int64(0); dd = ctypes.c_double(0.0); dur = ctypes.c_int64(0)
            lib.kbt_strategy_sweep_meta(handle, idx, ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur))
            k = int(nt.value)
            eq_ptr = int(lib.kbt_strategy_sweep_day_eq_ptr(handle, idx) or 0)
            day_eq = _owned_view(eq_ptr, nd, np.float64, owner) if eq_ptr else np.empty(nd, dtype=np.float64)
            if k > 0:
                p_ptr = int(lib.kbt_strategy_sweep_pnls_ptr(handle, idx) or 0)
                pnls = _owned_view(p_ptr, k, np.float64, owner) if p_ptr else np.empty(k, dtype=np.float64)
            else:
                pnls = np.empty(0, dtype=np.float64)
            out.append({
                "day_eq": day_eq, "pnls": pnls, "n_trades": k,
                "max_drawdown_pct": float(dd.value), "max_drawdown_duration_bars": int(dur.value),
            })
        return out
    try:
        out = []
        for idx in range(cnt):
            nt = ctypes.c_int64(0); dd = ctypes.c_double(0.0); dur = ctypes.c_int64(0)
            lib.kbt_strategy_sweep_meta(handle, idx, ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur))
            k = int(nt.value)
            day_eq = np.empty(nd, dtype=np.float64)
            lib.kbt_strategy_sweep_copy_day_eq(handle, idx, day_eq.ctypes.data)
            pnls = np.empty(k, dtype=np.float64)
            if k > 0:
                lib.kbt_strategy_sweep_copy_pnls(handle, idx, pnls.ctypes.data, k)
            out.append({
                "day_eq": day_eq, "pnls": pnls, "n_trades": k,
                "max_drawdown_pct": float(dd.value), "max_drawdown_duration_bars": int(dur.value),
            })
        return out
    finally:
        lib.kbt_strategy_sweep_free(handle)


def walk_forward_run(
    frame, columns, rule_strings, day_end,
    train_starts, train_lens, test_starts, test_lens,
    param_names, param_values,
    contracts, init_cash, max_bars, sizing_mode, size_value,
    entry_order_type, entry_ttl, partial_frac,
    sl_c, sl_s, tp_c, tp_s, fee_c, fee_s, slip_c, slip_s,
    trail_c, trail_s, be_c, be_s, off_c, off_s, tp2_c, tp2_s,
    objective_code, workers,
):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_walk_forward_run"):
        raise RuntimeError("Rust walk-forward runner unavailable")
    _configure_strategy(lib)
    base = ["open", "high", "low", "close"]
    names = base + [k for k in columns if k not in base]
    arrays = []
    for name in names:
        a = frame[name] if name in frame else columns[name]
        arrays.append(np.ascontiguousarray(np.asarray(a, dtype=np.float64).reshape(-1)))
    n = int(arrays[0].shape[0])
    if any(a.shape[0] != n for a in arrays):
        raise ValueError("columns must have the same length")
    ptrs = (ctypes.c_void_p * len(arrays))(*[int(a.ctypes.data) for a in arrays])
    c_names = (ctypes.c_char_p * len(names))(*[str(nm).encode() for nm in names])
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64).reshape(-1))
    tr_s = np.ascontiguousarray(np.asarray(train_starts, dtype=np.int64).reshape(-1))
    tr_l = np.ascontiguousarray(np.asarray(train_lens, dtype=np.int64).reshape(-1))
    te_s = np.ascontiguousarray(np.asarray(test_starts, dtype=np.int64).reshape(-1))
    te_l = np.ascontiguousarray(np.asarray(test_lens, dtype=np.int64).reshape(-1))
    nw = int(tr_s.shape[0])
    p_names = [str(x) for x in param_names]
    p_name_arr = (ctypes.c_char_p * len(p_names))(*[nm.encode() for nm in p_names]) if p_names else None
    pv = np.ascontiguousarray(np.asarray(param_values, dtype=np.float64))
    m = int(pv.shape[0]) if pv.ndim == 2 else 1
    p_vals = pv.reshape(m, -1)
    rules_enc = [str(x or "").encode("utf-8") for x in rule_strings]
    frac_arrays = [np.ascontiguousarray(np.asarray(a, dtype=np.float64)) for a in (
        sl_c, sl_s, tp_c, tp_s, fee_c, fee_s, slip_c, slip_s,
        trail_c, trail_s, be_c, be_s, off_c, off_s, tp2_c, tp2_s,
    )]
    outs = [ctypes.c_void_p() for _ in range(7)]
    out_sel = np.empty(nw, dtype=np.int64)
    out_train = np.empty(nw, dtype=np.float64)
    out_ret = np.empty(nw, dtype=np.float64)
    out_sharpe = np.empty(nw, dtype=np.float64)
    out_trades = np.empty(nw, dtype=np.int64)
    out_comb_len = ctypes.c_size_t(0)
    err = ctypes.create_string_buffer(2048)
    rc = lib.kbt_walk_forward_run(
        n, len(arrays), ctypes.cast(c_names, ctypes.c_void_p), ctypes.cast(ptrs, ctypes.c_void_p),
        de.ctypes.data, de.shape[0], nw,
        tr_s.ctypes.data, tr_l.ctypes.data, te_s.ctypes.data, te_l.ctypes.data,
        m, len(p_names), ctypes.cast(p_name_arr, ctypes.c_void_p) if p_name_arr is not None else 0,
        int(p_vals.ctypes.data) if p_vals.size else 0,
        rules_enc[0], len(rules_enc[0]), rules_enc[1], len(rules_enc[1]),
        rules_enc[2], len(rules_enc[2]), rules_enc[3], len(rules_enc[3]),
        float(contracts), float(init_cash), int(max_bars), int(sizing_mode), float(size_value),
        int(entry_order_type), int(entry_ttl), float(partial_frac),
        *[int(a.ctypes.data) for a in frac_arrays],
        int(objective_code), int(workers),
        out_sel.ctypes.data, out_train.ctypes.data, out_ret.ctypes.data,
        out_sharpe.ctypes.data, out_trades.ctypes.data,
        ctypes.byref(outs[0]), ctypes.byref(out_comb_len),
        err, len(err),
    )
    if rc != 0:
        raise ValueError(err.value.decode("utf-8", "replace") or "walk-forward run error")
    clen = int(out_comb_len.value)
    if clen > 0:
        owner = _ResultOwner(lib)
        owner.add(int(outs[0].value or 0), clen, 0)
        combined = _owned_view(int(outs[0].value), clen, np.float64, owner)
    else:
        combined = np.empty(0, dtype=np.float64)
    return {
        "selected": out_sel,
        "train_objective": out_train,
        "test_return_pct": out_ret,
        "test_sharpe": out_sharpe,
        "test_trades": out_trades,
        "combined_equity": combined,
    }


def prepare_blocks(high, low, block_size: int = 128):
    """Rust block summaries (returns None if native unavailable)."""
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_prepare_blocks"):
        return None
    h = np.ascontiguousarray(np.asarray(high, dtype=np.float64).reshape(-1))
    l = np.ascontiguousarray(np.asarray(low, dtype=np.float64).reshape(-1))
    if h.shape[0] != l.shape[0]:
        raise ValueError("high and low must have the same length")
    bs = int(block_size)
    if bs < 1:
        raise ValueError("block_size must be >= 1")
    n = h.shape[0]
    nb = (n + bs - 1) // bs if n else 0
    hi = np.empty(nb, dtype=np.float64)
    lo = np.empty(nb, dtype=np.float64)
    rc = lib.kbt_prepare_blocks(h.ctypes.data, l.ctypes.data, n, bs, hi.ctypes.data, lo.ctypes.data)
    if rc != 0:
        raise ValueError("invalid block_size")
    return hi, lo, bs


def right_mask_s(arr: np.ndarray) -> np.ndarray:
    """Decode a fixed-width NumPy ``S``/``U`` string array into call/put booleans."""
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_right_mask_s"):
        raise RuntimeError("Rust right-mask decoder unavailable")
    np_arr = np.asarray(arr)
    if np_arr.dtype.kind not in ("U", "S"):
        raise TypeError("right_mask_s expects a fixed-width string array")
    flat = np.ascontiguousarray(np_arr.reshape(-1))
    n = int(flat.shape[0])
    itemsize = int(flat.dtype.itemsize)
    if flat.dtype.kind == "U":
        char_bytes = 4
        if flat.dtype.byteorder == ">" and sys.byteorder == "little" or flat.dtype.byteorder == "<" and sys.byteorder == "big":
            flat = flat.astype(flat.dtype.newbyteorder("="))
        width = itemsize // 4
    else:
        char_bytes = 1
        width = itemsize
    out = np.empty(n, dtype=np.uint8)
    rc = lib.kbt_right_mask_s(flat.ctypes.data, n, width, char_bytes, out.ctypes.data)
    if rc != 0:
        raise ValueError("right array must contain only call/put (or c/p)")
    return out.astype(np.bool_, copy=False)


def options_model_prices(spot, strikes, is_call, vols, expiries, rate, dividend, periods_per_year, t_override=None):
    """Compute multi-leg model premium paths in Rust (matches Python bs_price semantics)."""
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_options_model_prices"):
        raise RuntimeError("Rust options kernel unavailable")
    s = np.ascontiguousarray(np.asarray(spot, dtype=np.float64).reshape(-1))
    n = int(s.shape[0])
    strikes = np.ascontiguousarray(np.asarray(strikes, dtype=np.float64).reshape(-1))
    n_legs = int(strikes.shape[0])
    ic = np.ascontiguousarray(np.asarray(is_call, dtype=np.uint8).reshape(-1))
    vols = np.ascontiguousarray(np.asarray(vols, dtype=np.float64).reshape(-1))
    exp = np.ascontiguousarray(np.asarray(expiries, dtype=np.int64).reshape(-1))
    if t_override is None:
        t_ptr = 0
        keep = None
    else:
        keep = np.ascontiguousarray(np.asarray(t_override, dtype=np.float64).reshape(-1))
        t_ptr = int(keep.ctypes.data)
    out = np.empty((n_legs, n), dtype=np.float64)
    lib.kbt_options_model_prices(
        n, n_legs, s.ctypes.data, strikes.ctypes.data, ic.ctypes.data,
        vols.ctypes.data, exp.ctypes.data, float(rate), float(dividend),
        float(periods_per_year), t_ptr, out.ctypes.data,
    )
    return out


def options_prepare_premiums(series_list, spot, strikes, is_call, expiries):
    """Broadcast/validate explicit premiums and settle expiry intrinsics in Rust."""
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_options_prepare_premiums"):
        return None
    s = np.ascontiguousarray(np.asarray(spot, dtype=np.float64).reshape(-1))
    n = int(s.shape[0])
    n_legs = len(series_list)
    arrays = []
    for a in series_list:
        arr = np.asarray(a, dtype=np.float64)
        if arr.ndim == 0:
            arr = np.ascontiguousarray(arr.reshape(1))
        elif arr.ndim == 1 and arr.shape[0] in (1, n):
            arr = np.ascontiguousarray(arr)
        else:
            raise ValueError("premiums must be one series per leg")
        arrays.append(arr)
    ptrs = [int(a.ctypes.data) for a in arrays]
    lens = [int(a.shape[0]) for a in arrays]
    ptr_arr = (ctypes.c_void_p * n_legs)(*ptrs) if n_legs else None
    len_arr = (ctypes.c_size_t * n_legs)(*lens) if n_legs else None
    k = np.ascontiguousarray(np.asarray(strikes, dtype=np.float64).reshape(-1))
    ic = np.ascontiguousarray(np.asarray(is_call, dtype=np.uint8).reshape(-1))
    ex = np.ascontiguousarray(np.asarray(expiries, dtype=np.int64).reshape(-1))
    out = np.empty((n_legs, n), dtype=np.float64)
    err = ctypes.create_string_buffer(1024)
    rc = lib.kbt_options_prepare_premiums(
        n_legs, n,
        ctypes.cast(ptr_arr, ctypes.c_void_p) if ptr_arr is not None else 0,
        ctypes.cast(len_arr, ctypes.c_void_p) if len_arr is not None else 0,
        s.ctypes.data, k.ctypes.data, ic.ctypes.data, ex.ctypes.data,
        out.ctypes.data, err, len(err),
    )
    if rc != 0:
        raise ValueError(err.value.decode("utf-8", "replace") or "premium preparation failed")
    return out


def options_expiry_payoff(spot, legs_strikes, legs_is_call, legs_qty, legs_mult, prem_series=None):
    """Native expiry payoff (returns None if native kernel unavailable)."""
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_options_expiry_payoff"):
        return None
    s = np.ascontiguousarray(np.asarray(spot, dtype=np.float64).reshape(-1))
    n_spot = int(s.shape[0])
    k = np.ascontiguousarray(np.asarray(legs_strikes, dtype=np.float64).reshape(-1))
    n_legs = int(k.shape[0])
    ic = np.ascontiguousarray(np.asarray(legs_is_call, dtype=np.uint8).reshape(-1))
    q = np.ascontiguousarray(np.asarray(legs_qty, dtype=np.float64).reshape(-1))
    m = np.ascontiguousarray(np.asarray(legs_mult, dtype=np.float64).reshape(-1))
    out = np.empty(n_spot, dtype=np.float64)
    if prem_series is None:
        rc = lib.kbt_options_expiry_payoff(
            n_spot, s.ctypes.data, n_legs, k.ctypes.data, ic.ctypes.data,
            q.ctypes.data, m.ctypes.data, 0, 0, 0, out.ctypes.data,
        )
        if rc != 0:
            return None
        return out
    arrays = []
    for a in prem_series:
        arr = np.asarray(a, dtype=np.float64)
        if arr.ndim == 0:
            arr = np.ascontiguousarray(arr.reshape(1))
        elif arr.ndim == 1 and arr.shape[0] in (1, n_spot):
            arr = np.ascontiguousarray(arr)
        else:
            return None
        arrays.append(arr)
    ptrs = [int(a.ctypes.data) for a in arrays]
    lens = [int(a.shape[0]) for a in arrays]
    ptr_arr = (ctypes.c_void_p * n_legs)(*ptrs) if n_legs else None
    len_arr = (ctypes.c_size_t * n_legs)(*lens) if n_legs else None
    rc = lib.kbt_options_expiry_payoff(
        n_spot, s.ctypes.data, n_legs, k.ctypes.data, ic.ctypes.data,
        q.ctypes.data, m.ctypes.data,
        ctypes.cast(ptr_arr, ctypes.c_void_p) if ptr_arr is not None else 0,
        ctypes.cast(len_arr, ctypes.c_void_p) if len_arr is not None else 0,
        1, out.ctypes.data,
    )
    if rc != 0:
        return None
    return out


def trading_day_chicago(ts: np.ndarray, roll_hour: int):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_trading_day_chicago"):
        return None
    a = np.ascontiguousarray(np.asarray(ts, dtype=np.int64).reshape(-1))
    n = int(a.shape[0])
    if n == 0:
        return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    ids = np.empty(n, dtype=np.int64)
    de = np.empty(n, dtype=np.int64)
    nums = np.empty(n, dtype=np.int64)
    nd = ctypes.c_size_t(0)
    rc = lib.kbt_trading_day_chicago(a.ctypes.data, n, int(roll_hour), ids.ctypes.data, de.ctypes.data, nums.ctypes.data, ctypes.byref(nd))
    if rc != 0:
        return None
    k = int(nd.value)
    return ids, de[:k].copy(), nums[:k].copy()


def pack_bits(mask: np.ndarray) -> np.ndarray | None:
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_pack_bits"):
        return None
    m = np.ascontiguousarray(np.asarray(mask, dtype=np.bool_).reshape(-1))
    n = int(m.shape[0])
    words = np.zeros((n + 63) // 64, dtype=np.uint64)
    lib.kbt_pack_bits(m.ctypes.data if n else 0, n, words.ctypes.data if words.size else 0)
    return words


def bits_from_indices(idx, n: int) -> np.ndarray | None:
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_bits_from_indices"):
        return None
    a = np.ascontiguousarray(np.asarray(idx, dtype=np.int64).reshape(-1))
    words = np.zeros((int(n) + 63) // 64, dtype=np.uint64)
    lib.kbt_bits_from_indices(a.ctypes.data if a.size else 0, int(a.shape[0]), int(n), words.ctypes.data if words.size else 0)
    return words


def count_bits(bits: np.ndarray) -> int | None:
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_count_bits"):
        return None
    b = _u64_contig(bits)
    return int(lib.kbt_count_bits(b.ctypes.data if b.size else 0, int(b.shape[0])))


def _scan_indices(a, thr: float, op: int):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_scan_indices_count_f64"):
        return None
    arr = np.ascontiguousarray(np.asarray(a).reshape(-1))
    n = int(arr.shape[0])
    is_f32 = arr.dtype == np.float32
    if not is_f32:
        arr = np.ascontiguousarray(arr, dtype=np.float64)
    data = arr.ctypes.data
    counts = np.empty(2, dtype=np.int64)
    cfn = lib.kbt_scan_indices_count_f32 if is_f32 else lib.kbt_scan_indices_count_f64
    ffn = lib.kbt_scan_indices_fill_f32 if is_f32 else lib.kbt_scan_indices_fill_f64
    cfn(data, n, float(thr), int(op), counts.ctypes.data)
    ca = int(counts[0]); cb = int(counts[1])
    out_a = np.empty(ca, dtype=np.int64)
    out_b = np.empty(cb, dtype=np.int64) if op == 2 else None
    if ca or cb:
        ffn(data, n, float(thr), int(op),
            out_a.ctypes.data if ca else 0,
            out_b.ctypes.data if (out_b is not None and cb) else 0)
    return out_a, out_b


def scan_gt(a, thr: float) -> np.ndarray | None:
    r = _scan_indices(a, thr, 0)
    return None if r is None else r[0]


def scan_lt(a, thr: float) -> np.ndarray | None:
    r = _scan_indices(a, thr, 1)
    return None if r is None else r[0]


def scan_symmetric_indices(a, thr: float):
    r = _scan_indices(a, thr, 2)
    return None if r is None else (r[0], r[1])


def prepare_signal_indices(le, lx, se, sx):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_prepare_signal_indices_count"):
        return None
    a = [np.ascontiguousarray(np.asarray(x, dtype=np.bool_).reshape(-1)).view(np.uint8) for x in (le, lx, se, sx)]
    n = int(a[0].shape[0])
    if any(x.shape[0] != n for x in a):
        raise ValueError("all signal arrays must have the same length")
    counts = np.empty(4, dtype=np.int64)
    lib.kbt_prepare_signal_indices_count(
        a[0].ctypes.data, a[1].ctypes.data, a[2].ctypes.data, a[3].ctypes.data,
        n, counts.ctypes.data,
    )
    cs = [int(c) for c in counts]
    outs = [np.empty(c, dtype=np.int64) for c in cs]
    if any(cs):
        lib.kbt_prepare_signal_indices_fill(
            a[0].ctypes.data, a[1].ctypes.data, a[2].ctypes.data, a[3].ctypes.data, n,
            outs[0].ctypes.data if cs[0] else 0,
            outs[1].ctypes.data if cs[1] else 0,
            outs[2].ctypes.data if cs[2] else 0,
            outs[3].ctypes.data if cs[3] else 0,
        )
    return tuple(outs)


def prepare_signal_bits(le, lx, se, sx):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_prepare_signal_bits"):
        return None
    a = [np.ascontiguousarray(np.asarray(x, dtype=np.bool_).reshape(-1)).view(np.uint8) for x in (le, lx, se, sx)]
    n = int(a[0].shape[0])
    if any(x.shape[0] != n for x in a):
        raise ValueError("all signal arrays must have the same length")
    nw = (n + 63) // 64
    outs = [np.zeros(nw, dtype=np.uint64) for _ in range(4)]
    if nw > 0:
        lib.kbt_prepare_signal_bits(
            a[0].ctypes.data, a[1].ctypes.data, a[2].ctypes.data, a[3].ctypes.data, n,
            outs[0].ctypes.data, outs[1].ctypes.data, outs[2].ctypes.data, outs[3].ctypes.data,
        )
    return tuple(outs)


def bitsets_symmetric(feature: np.ndarray, thresholds) -> tuple[np.ndarray, np.ndarray] | None:
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_bitsets_symmetric_f64"):
        return None
    f = np.ascontiguousarray(np.asarray(feature).reshape(-1))
    n = int(f.shape[0])
    thrs = np.ascontiguousarray(np.asarray([float(t) for t in thresholds], dtype=np.float64))
    m = int(thrs.shape[0])
    nw = (n + 63) // 64
    out_l = np.zeros((m, nw), dtype=np.uint64)
    out_s = np.zeros((m, nw), dtype=np.uint64)
    if m == 0 or n == 0:
        return out_l, out_s
    if f.dtype == np.float32:
        lib.kbt_bitsets_symmetric_f32(f.ctypes.data, n, thrs.ctypes.data, m, out_l.ctypes.data, out_s.ctypes.data)
    else:
        f = np.ascontiguousarray(f, dtype=np.float64)
        lib.kbt_bitsets_symmetric_f64(f.ctypes.data, n, thrs.ctypes.data, m, out_l.ctypes.data, out_s.ctypes.data)
    return out_l, out_s


def metric_monthly_returns(eq, month_ids: np.ndarray) -> np.ndarray | None:
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_metric_monthly_returns"):
        return None
    a = _f64(eq)
    ids = np.ascontiguousarray(np.asarray(month_ids, dtype=np.int64).reshape(-1))
    n = int(a.shape[0])
    if ids.shape[0] != n:
        raise ValueError("month ids must match equity length")
    out = np.empty(max(1, n), dtype=np.float64)
    k = int(lib.kbt_metric_monthly_returns(a.ctypes.data, n, ids.ctypes.data, out.ctypes.data)) if n else 0
    return out[:k].copy()


def metric_drawdown_episodes(eq):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_metric_drawdown_episodes"):
        return None
    a = _f64(eq)
    n = int(a.shape[0])
    if n == 0:
        return (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64))
    pi = np.empty(n, dtype=np.int64); ti = np.empty(n, dtype=np.int64)
    ri = np.empty(n, dtype=np.int64); dp = np.empty(n, dtype=np.float64)
    ld = np.empty(n, dtype=np.int64)
    k = int(lib.kbt_metric_drawdown_episodes(
        a.ctypes.data, n, pi.ctypes.data, ti.ctypes.data, ri.ctypes.data, dp.ctypes.data, ld.ctypes.data))
    return pi[:k].copy(), ti[:k].copy(), ri[:k].copy(), dp[:k].copy(), ld[:k].copy()


def io_csv_available() -> bool:
    lib = load_library()
    return lib is not None and hasattr(lib, "kbt_io_csv_to_bin")


def io_csv_to_json(path: str) -> str:
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_io_csv_to_json"):
        raise RuntimeError("Rust CSV IO unavailable")
    if not getattr(lib, "_kbt_io_cfg", False):
        lib.kbt_io_csv_to_json.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        lib.kbt_io_csv_to_json.restype = ctypes.c_int
        lib._kbt_io_cfg = True
    pb = str(path).encode("utf-8")
    need = ctypes.c_size_t(0)
    rc = lib.kbt_io_csv_to_json(pb, 0, 0, ctypes.byref(need))
    if rc not in (0, 2):
        raise ValueError(f"Rust CSV parse failed (code {rc})")
    buf = ctypes.create_string_buffer(int(need.value))
    rc = lib.kbt_io_csv_to_json(pb, buf, int(need.value), ctypes.byref(need))
    if rc != 0:
        raise ValueError(f"Rust CSV parse failed (code {rc})")
    return buf.raw[: int(need.value)].decode("utf-8")


def validation_available() -> bool:
    lib = load_library()
    return lib is not None and hasattr(lib, "kbt_val_dsr")


def _configure_validation(lib: ctypes.CDLL) -> None:
    if not hasattr(lib, "kbt_val_dsr"):
        return
    vp, sz, f64, i64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_double, ctypes.c_int64
    lib.kbt_val_expected_max_sharpe.argtypes = [f64, i64, f64, vp]
    lib.kbt_val_dsr.argtypes = [vp, sz, i64, f64, f64, f64, ctypes.c_int32, ctypes.c_int32, vp]
    lib.kbt_val_monte_carlo.argtypes = [vp, sz, sz, sz, ctypes.c_uint64, sz, vp, vp]
    lib.kbt_val_pbo.argtypes = [vp, sz, sz, i64, sz, sz, sz, ctypes.c_uint64, vp]
    if hasattr(lib, "kbt_val_column_sharpes"):
        lib.kbt_val_column_sharpes.argtypes = [vp, sz, sz, vp]
        lib.kbt_val_column_sharpes.restype = None
    for n in ("kbt_val_expected_max_sharpe", "kbt_val_dsr", "kbt_val_monte_carlo", "kbt_val_pbo"):
        getattr(lib, n).restype = None


def _val_lib():
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_val_dsr"):
        raise RuntimeError("Rust validation unavailable")
    _configure_validation(lib)
    return lib


def val_expected_max_sharpe(var_sr, n_trials, mean_sharpe=0.0):
    lib = _val_lib()
    out = ctypes.c_double(0.0)
    lib.kbt_val_expected_max_sharpe(float(var_sr), int(n_trials), float(mean_sharpe), ctypes.byref(out))
    return float(out.value)


def val_dsr(returns, n_trials, var_sr, skew=None, kurtosis=None):
    lib = _val_lib()
    a = _f64(returns)
    out = np.empty(7, dtype=np.float64)
    use_skew = 0 if skew is None else 1
    use_kurt = 0 if kurtosis is None else 1
    lib.kbt_val_dsr(a.ctypes.data, a.shape[0], int(n_trials), float(var_sr),
                    float(skew) if skew is not None else 0.0,
                    float(kurtosis) if kurtosis is not None else 0.0,
                    use_skew, use_kurt, out.ctypes.data)
    return out


def val_monte_carlo(rets, n_paths, block_days, seed, sample_paths=0):
    lib = _val_lib()
    a = _f64(rets)
    n = a.shape[0]
    stats = np.empty(13, dtype=np.float64)
    k = min(int(sample_paths), int(n_paths)) if sample_paths else 0
    samples = np.empty((k, n), dtype=np.float64) if k > 0 else None
    lib.kbt_val_monte_carlo(
        a.ctypes.data, n, int(n_paths), int(block_days), ctypes.c_uint64(int(seed)),
        int(sample_paths), stats.ctypes.data,
        int(samples.ctypes.data) if samples is not None else 0,
    )
    return stats, samples


def val_column_sharpes(mat):
    lib = _val_lib()
    if not hasattr(lib, "kbt_val_column_sharpes"):
        return None
    a = np.ascontiguousarray(np.asarray(mat, dtype=np.float64))
    t, n = a.shape
    out = np.empty(n, dtype=np.float64)
    lib.kbt_val_column_sharpes(a.ctypes.data, t, n, out.ctypes.data)
    return out


def val_pbo(mat, n_splits, purge_days, embargo_days, max_combos, seed):
    lib = _val_lib()
    a = np.ascontiguousarray(np.asarray(mat, dtype=np.float64))
    t, n_trials = a.shape
    out = np.empty(8, dtype=np.float64)
    lib.kbt_val_pbo(a.ctypes.data, t, n_trials, int(n_splits), int(purge_days), int(embargo_days),
                    int(max_combos), ctypes.c_uint64(int(seed)), out.ctypes.data)
    return out


def metrics_available() -> bool:
    lib = load_library()
    return lib is not None and hasattr(lib, "kbt_metric_sharpe")


def _configure_metrics(lib: ctypes.CDLL) -> None:
    if not hasattr(lib, "kbt_metric_sharpe"):
        return
    vp, sz, f64, i64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_double, ctypes.c_int64
    lib.kbt_metric_daily_returns.argtypes = [vp, sz, f64, vp]
    lib.kbt_metric_sharpe.argtypes = [vp, sz, f64, f64, vp]
    lib.kbt_metric_sortino.argtypes = [vp, sz, f64, vp]
    lib.kbt_metric_max_drawdown.argtypes = [vp, sz, vp]
    lib.kbt_metric_drawdown_duration.argtypes = [vp, sz]
    lib.kbt_metric_drawdown_duration.restype = i64
    lib.kbt_metric_calmar.argtypes = [vp, sz, f64, vp]
    lib.kbt_metric_total_return.argtypes = [vp, sz, vp]
    lib.kbt_metric_cagr.argtypes = [vp, sz, f64, vp]
    lib.kbt_metric_profit_factor.argtypes = [vp, sz, vp]
    lib.kbt_metric_trade_stats.argtypes = [vp, sz, vp]
    lib.kbt_metric_distribution_stats.argtypes = [vp, sz, vp]
    lib.kbt_metric_alpha_beta.argtypes = [vp, sz, vp, sz, f64, vp]
    if hasattr(lib, "kbt_metric_stats_bundle"):
        lib.kbt_metric_stats_bundle.argtypes = [vp, sz, vp, sz, vp]
        lib.kbt_metric_stats_bundle.restype = None
    if hasattr(lib, "kbt_metric_stats_batch"):
        lib.kbt_metric_stats_batch.argtypes = [sz, vp, vp, vp, vp, vp]
        lib.kbt_metric_stats_batch.restype = None
    if hasattr(lib, "kbt_metric_daily_returns_matrix"):
        lib.kbt_metric_daily_returns_matrix.argtypes = [sz, vp, vp, sz, f64, vp]
        lib.kbt_metric_daily_returns_matrix.restype = None
    for n in (
        "kbt_metric_daily_returns", "kbt_metric_sharpe", "kbt_metric_sortino",
        "kbt_metric_max_drawdown", "kbt_metric_calmar", "kbt_metric_total_return",
        "kbt_metric_cagr", "kbt_metric_profit_factor", "kbt_metric_trade_stats",
        "kbt_metric_distribution_stats", "kbt_metric_alpha_beta",
    ):
        getattr(lib, n).restype = None


def _metric_lib():
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_metric_sharpe"):
        raise RuntimeError("Rust metrics unavailable")
    _configure_metrics(lib)
    return lib


def metric_daily_returns(eq, base=1.0):
    lib = _metric_lib()
    a = _f64(eq)
    n = a.shape[0]
    out = np.empty(n, dtype=np.float64)
    lib.kbt_metric_daily_returns(a.ctypes.data, n, float(base), out.ctypes.data)
    return out


def metric_scalar(name, arr, *scalars):
    lib = _metric_lib()
    a = _f64(arr)
    n = a.shape[0]
    out = ctypes.c_double(0.0)
    fn = getattr(lib, name)
    args = [a.ctypes.data, n]
    for sc in scalars:
        args.append(float(sc))
    args.append(ctypes.byref(out))
    fn(*args)
    return float(out.value)


def metric_stats_bundle(eq, pnls):
    lib = _metric_lib()
    a = _f64(eq)
    b = _f64(pnls) if len(pnls) else np.empty(0, dtype=np.float64)
    out = np.empty(24, dtype=np.float64)
    lib.kbt_metric_stats_bundle(a.ctypes.data, a.shape[0], b.ctypes.data if b.shape[0] else 0, b.shape[0], out.ctypes.data)
    return out


def metric_stats_batch(eq_list, pnls_list):
    lib = _metric_lib()
    if not hasattr(lib, "kbt_metric_stats_batch"):
        return None
    n = len(eq_list)
    if n == 0:
        return np.empty((0, 24), dtype=np.float64)
    eqs = [np.ascontiguousarray(np.asarray(e, dtype=np.float64).reshape(-1)) for e in eq_list]
    pns = [np.ascontiguousarray(np.asarray(p, dtype=np.float64).reshape(-1)) if p is not None else np.empty(0, dtype=np.float64)
           for p in pnls_list]
    eq_ptrs = (ctypes.c_void_p * n)(*[int(a.ctypes.data) if a.size else 0 for a in eqs])
    eq_lens = (ctypes.c_size_t * n)(*[int(a.shape[0]) for a in eqs])
    p_ptrs = (ctypes.c_void_p * n)(*[int(a.ctypes.data) if a.size else 0 for a in pns])
    p_lens = (ctypes.c_size_t * n)(*[int(a.shape[0]) for a in pns])
    out = np.empty((n, 24), dtype=np.float64)
    lib.kbt_metric_stats_batch(
        n, ctypes.cast(eq_ptrs, ctypes.c_void_p), ctypes.cast(eq_lens, ctypes.c_void_p),
        ctypes.cast(p_ptrs, ctypes.c_void_p), ctypes.cast(p_lens, ctypes.c_void_p),
        out.ctypes.data,
    )
    return out


def metric_daily_returns_matrix(eq_list, ln: int, base: float = 1.0):
    lib = _metric_lib()
    if not hasattr(lib, "kbt_metric_daily_returns_matrix"):
        return None
    n = len(eq_list)
    if n == 0 or int(ln) <= 0:
        return np.empty((max(0, int(ln)), n), dtype=np.float64)
    eqs = [np.ascontiguousarray(np.asarray(e, dtype=np.float64).reshape(-1)) for e in eq_list]
    if any(a.shape[0] < int(ln) for a in eqs):
        return None
    eq_ptrs = (ctypes.c_void_p * n)(*[int(a.ctypes.data) for a in eqs])
    eq_lens = (ctypes.c_size_t * n)(*[int(a.shape[0]) for a in eqs])
    out = np.empty((int(ln), n), dtype=np.float64)
    lib.kbt_metric_daily_returns_matrix(
        n, ctypes.cast(eq_ptrs, ctypes.c_void_p), ctypes.cast(eq_lens, ctypes.c_void_p),
        int(ln), float(base), out.ctypes.data,
    )
    return out


def metric_drawdown_duration(eq):
    lib = _metric_lib()
    a = _f64(eq)
    return int(lib.kbt_metric_drawdown_duration(a.ctypes.data, a.shape[0]))


def metric_trade_stats(pnls):
    lib = _metric_lib()
    a = _f64(pnls)
    o = np.empty(11, dtype=np.float64)
    lib.kbt_metric_trade_stats(a.ctypes.data, a.shape[0], o.ctypes.data)
    keys = ("trades", "win_rate", "profit_factor", "expectancy_usd", "avg_trade_usd",
            "avg_win_usd", "avg_loss_usd", "gross_win_usd", "gross_loss_usd",
            "net_trade_pnl_usd", "top_trade_pnl_frac")
    out = {}
    for i, k in enumerate(keys):
        v = float(o[i])
        if k == "trades":
            out[k] = int(round(v))
        else:
            out[k] = None if np.isnan(v) else v
    return out


def metric_distribution_stats(ret):
    lib = _metric_lib()
    a = _f64(ret)
    o = np.empty(6, dtype=np.float64)
    lib.kbt_metric_distribution_stats(a.ctypes.data, a.shape[0], o.ctypes.data)
    keys = ("skew", "kurtosis", "var95_pct", "cvar95_pct", "best_day_pct", "worst_day_pct")
    return {k: (None if np.isnan(float(o[i])) else float(o[i])) for i, k in enumerate(keys)}


def metric_alpha_beta(r, b, periods):
    lib = _metric_lib()
    aa, bb = _f64(r), _f64(b)
    o = np.empty(4, dtype=np.float64)
    lib.kbt_metric_alpha_beta(aa.ctypes.data, aa.shape[0], bb.ctypes.data, bb.shape[0], float(periods), o.ctypes.data)
    keys = ("alpha_pct", "beta", "correlation", "information_ratio")
    return {k: (None if np.isnan(float(o[i])) else float(o[i])) for i, k in enumerate(keys)}


def rule_available() -> bool:
    lib = load_library()
    return lib is not None and hasattr(lib, "kbt_rule_eval")


if _LIB is not None and hasattr(_LIB, "kbt_rule_eval"):
    pass


def _configure_rules(lib: ctypes.CDLL) -> None:
    if not hasattr(lib, "kbt_rule_eval"):
        return
    vp, sz = ctypes.c_void_p, ctypes.c_size_t
    c_int = ctypes.c_int32
    lib.kbt_rule_info.argtypes = [
        vp, sz, sz, vp, sz, vp,
        vp, vp, vp, vp, vp, vp, sz,
    ]
    lib.kbt_rule_info.restype = ctypes.c_int
    lib.kbt_rule_eval.argtypes = [
        vp, sz, sz, sz, vp, vp, sz, vp, vp, vp, vp, sz, vp, sz,
    ]
    lib.kbt_rule_eval.restype = ctypes.c_int


def rule_info(expr: str, column_names, param_names):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_rule_info"):
        raise RuntimeError("Rust rule engine unavailable")
    _configure_rules(lib)
    cols = [str(c) for c in column_names]
    params = [str(p) for p in param_names]
    eb = expr.encode("utf-8")
    c_arr = (ctypes.c_char_p * len(cols))(*[c.encode("utf-8") for c in cols]) if cols else None
    p_arr = (ctypes.c_char_p * len(params))(*[p.encode("utf-8") for p in params]) if params else None
    out_c = (ctypes.c_int32 * max(1, len(cols)))()
    out_p = (ctypes.c_int32 * max(1, len(params)))()
    ncols = ctypes.c_int32(0)
    nparams = ctypes.c_int32(0)
    flags = ctypes.c_int32(0)
    err = ctypes.create_string_buffer(1024)
    rc = lib.kbt_rule_info(
        eb, len(eb), len(cols),
        ctypes.cast(c_arr, ctypes.c_void_p) if cols else 0,
        len(params),
        ctypes.cast(p_arr, ctypes.c_void_p) if params else 0,
        out_c, ctypes.byref(ncols), out_p, ctypes.byref(nparams), ctypes.byref(flags),
        err, len(err),
    )
    if rc != 0:
        raise ValueError(err.value.decode("utf-8", "replace") or "rule error")
    uc = [int(out_c[i]) for i in range(int(ncols.value))]
    up = [int(out_p[i]) for i in range(int(nparams.value))]
    return uc, up, int(flags.value)


def rule_eval(expr, col_arrays, col_names, param_values, param_names, n, *, bits=False):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_rule_eval"):
        raise RuntimeError("Rust rule engine unavailable")
    _configure_rules(lib)
    eb = expr.encode("utf-8")
    arrs = [np.ascontiguousarray(np.asarray(a, dtype=np.float64).reshape(-1)) for a in col_arrays]
    if arrs and any(a.shape[0] != n for a in arrs):
        raise ValueError("all rule columns must have the same length")
    ptrs = (ctypes.c_void_p * len(arrs))(*[int(a.ctypes.data) for a in arrs]) if arrs else None
    c_arr = (ctypes.c_char_p * len(col_names))(*[str(c).encode("utf-8") for c in col_names]) if col_names else None
    p_arr = (ctypes.c_char_p * len(param_names))(*[str(p).encode("utf-8") for p in param_names]) if param_names else None
    pvals = np.ascontiguousarray(np.asarray(param_values, dtype=np.float64)) if param_values else np.zeros(0, dtype=np.float64)
    if bits:
        n_words = (n + 63) // 64
        out = np.zeros(n_words, dtype=np.uint64)
        mask_ptr = 0
        bits_ptr = int(out.ctypes.data)
    else:
        out = np.zeros(n, dtype=np.uint8)
        mask_ptr = int(out.ctypes.data)
        bits_ptr = 0
        n_words = 0
    err = ctypes.create_string_buffer(1024)
    rc = lib.kbt_rule_eval(
        eb, len(eb), int(n), len(arrs),
        ctypes.cast(c_arr, ctypes.c_void_p) if arrs else 0,
        ctypes.cast(ptrs, ctypes.c_void_p) if arrs else 0,
        len(param_names),
        ctypes.cast(p_arr, ctypes.c_void_p) if param_names else 0,
        int(pvals.ctypes.data) if len(pvals) else 0,
        mask_ptr, bits_ptr, n_words, err, len(err),
    )
    if rc != 0:
        raise ValueError(err.value.decode("utf-8", "replace") or "rule error")
    return out if bits else out.astype(np.bool_)



def available() -> bool:
    return load_library() is not None


def backend() -> str:
    if not available():
        raise RuntimeError(
            "Rust core library not found; build with `bash rust/build.sh` "
            "(legacy Python backend has been removed)"
        )
    return "rust"


def set_backend(name: str) -> None:
    global _BACKEND
    if name not in ("auto", "rust"):
        raise ValueError("backend must be 'auto' or 'rust' (legacy Python backend has been removed)")
    _BACKEND = name


def _ptr(a: np.ndarray) -> int:
    return int(a.ctypes.data)


def _u64_contig(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a), dtype=np.uint64)


def scan_symmetric(feature: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Rust single-pass symmetric scan -> (long_bits, short_bits) uint64 words."""
    lib = load_library()
    if lib is None:
        raise RuntimeError("Rust library not available")
    f = np.ascontiguousarray(np.asarray(feature).reshape(-1))
    n = f.shape[0]
    n_words = (n + 63) // 64
    out_l = np.zeros(n_words, dtype=np.uint64)
    out_s = np.zeros(n_words, dtype=np.uint64)
    if f.dtype == np.float32:
        lib.kbt_scan_sym_f32(f.ctypes.data, n, float(threshold), out_l.ctypes.data, out_s.ctypes.data, n_words)
    else:
        f64 = np.ascontiguousarray(f, dtype=np.float64)
        lib.kbt_scan_sym_f64(f64.ctypes.data, n, float(threshold), out_l.ctypes.data, out_s.ctypes.data, n_words)
    return out_l, out_s


def _cnt_bits(bits: np.ndarray) -> int:
    fast = count_bits(bits)
    if fast is not None:
        return fast
    raw = np.ascontiguousarray(bits).view(np.uint8)
    return int(np.unpackbits(raw).sum())


def simulate_fast_bits(
    *,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    long_bits: np.ndarray,
    short_bits: np.ndarray,
    exit_long_bits: np.ndarray,
    exit_short_bits: np.ndarray,
    day_end: np.ndarray,
    blocks: tuple,
    contracts: float = 1.0,
    sl_stop: float = 0.0,
    tp_stop: float = 0.0,
    fees_frac: float = 0.0,
    slip_frac: float = 0.0,
    init_cash: float = 100_000.0,
) -> dict[str, Any]:
    lib = load_library()
    if lib is None:
        raise RuntimeError("Rust library not available")
    o = np.ascontiguousarray(np.asarray(open_, dtype=np.float64).reshape(-1))
    h = np.ascontiguousarray(np.asarray(high, dtype=np.float64).reshape(-1))
    l = np.ascontiguousarray(np.asarray(low, dtype=np.float64).reshape(-1))
    c = np.ascontiguousarray(np.asarray(close, dtype=np.float64).reshape(-1))
    n = c.shape[0]
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64).reshape(-1))
    lb = _u64_contig(long_bits)
    sb = _u64_contig(short_bits)
    xlb = _u64_contig(exit_long_bits)
    xsb = _u64_contig(exit_short_bits)
    n_words = lb.shape[0]
    hi_max, lo_min, bs = blocks
    hi = np.ascontiguousarray(hi_max, dtype=np.float64)
    lo = np.ascontiguousarray(lo_min, dtype=np.float64)
    nd = de.shape[0]
    day_eq = np.empty(nd, dtype=np.float64)
    cap = max(2, _cnt_bits(lb) + _cnt_bits(sb) + 2)
    pnls = np.empty(cap, dtype=np.float64)
    nt = ctypes.c_int64(0)
    dd = ctypes.c_double(0.0)
    dur = ctypes.c_int64(0)
    lib.kbt_simulate_fast_bits(
        o.ctypes.data, h.ctypes.data, l.ctypes.data, c.ctypes.data, n,
        lb.ctypes.data, sb.ctypes.data, xlb.ctypes.data, xsb.ctypes.data, n_words,
        de.ctypes.data, nd,
        hi.ctypes.data, lo.ctypes.data, hi.shape[0], int(bs),
        float(contracts), float(sl_stop), float(tp_stop), float(fees_frac),
        float(slip_frac), float(init_cash),
        day_eq.ctypes.data, pnls.ctypes.data, cap,
        ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur),
    )
    k = int(nt.value)
    return {
        "day_eq": day_eq,
        "pnls": pnls[:k].copy(),
        "n_trades": k,
        "max_drawdown_pct": float(dd.value),
        "max_drawdown_duration_bars": int(dur.value),
    }


def _thread_buffers(nd: int, cap: int) -> tuple[np.ndarray, np.ndarray]:
    bufs = getattr(_THREAD_BUFS, "bufs", None)
    if bufs is None or bufs[0].shape[0] != nd or bufs[1].shape[0] < cap:
        bufs = (np.empty(nd, dtype=np.float64), np.empty(cap, dtype=np.float64))
        _THREAD_BUFS.bufs = bufs
    return bufs


def run_threshold(
    feature: np.ndarray,
    thr: float,
    *,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    exit_long_bits: np.ndarray,
    exit_short_bits: np.ndarray,
    day_end: np.ndarray,
    blocks: tuple,
    contracts: float = 1.0,
    sl_stop: float = 0.0,
    tp_stop: float = 0.0,
    fees_frac: float = 0.0,
    slip_frac: float = 0.0,
    init_cash: float = 100_000.0,
) -> dict[str, Any]:
    """Scan ``feature`` symmetrically + simulate one threshold in Rust."""
    lib = load_library()
    if lib is None:
        raise RuntimeError("Rust library not available")
    f = np.ascontiguousarray(np.asarray(feature).reshape(-1))
    o = np.ascontiguousarray(np.asarray(open_, dtype=np.float64).reshape(-1))
    h = np.ascontiguousarray(np.asarray(high, dtype=np.float64).reshape(-1))
    l = np.ascontiguousarray(np.asarray(low, dtype=np.float64).reshape(-1))
    c = np.ascontiguousarray(np.asarray(close, dtype=np.float64).reshape(-1))
    n = c.shape[0]
    n_words = (n + 63) // 64
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64).reshape(-1))
    nd = de.shape[0]
    xlb = _u64_contig(exit_long_bits)
    xsb = _u64_contig(exit_short_bits)
    hi_max, lo_min, bs = blocks
    hi = np.ascontiguousarray(hi_max, dtype=np.float64)
    lo = np.ascontiguousarray(lo_min, dtype=np.float64)
    cap = n + 4
    day_eq, pnls_buf = _thread_buffers(nd, cap)
    nt = ctypes.c_int64(0)
    dd = ctypes.c_double(0.0)
    dur = ctypes.c_int64(0)
    run = lib.kbt_run_threshold_f32 if f.dtype == np.float32 else lib.kbt_run_threshold_f64
    run(
        f.ctypes.data, float(thr),
        o.ctypes.data, h.ctypes.data, l.ctypes.data, c.ctypes.data, n,
        xlb.ctypes.data, xsb.ctypes.data, n_words,
        de.ctypes.data, nd,
        hi.ctypes.data, lo.ctypes.data, hi.shape[0], int(bs),
        float(contracts), float(sl_stop), float(tp_stop), float(fees_frac),
        float(slip_frac), float(init_cash),
        day_eq.ctypes.data, pnls_buf.ctypes.data, cap,
        ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur),
    )
    k = int(nt.value)
    return {
        "day_eq": day_eq.copy(),
        "pnls": pnls_buf[:k].copy(),
        "n_trades": k,
        "max_drawdown_pct": float(dd.value),
        "max_drawdown_duration_bars": int(dur.value),
    }


def sweep_thresholds(
    feature: np.ndarray,
    thresholds: Sequence[float],
    *,
    exit_long_bars: np.ndarray,
    exit_short_bars: np.ndarray,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    day_end: np.ndarray,
    blocks: tuple | None = None,
    contracts: float = 1.0,
    sl_stop: float | Sequence[float] | None = None,
    tp_stop: float | Sequence[float] | None = None,
    fees_frac: float = 0.0,
    slip_frac: float = 0.0,
    init_cash: float = 100_000.0,
    workers: int | None = None,
    chunk_size: int = 16,
) -> list[dict[str, Any]]:
    """Rust batch sweep: scan + simulate in a Rust thread pool (one FFI call)."""
    from ._fast import _prep_data, bits_from_indices

    lib = load_library()
    if lib is None:
        raise RuntimeError("Rust library not available")
    feat = np.ascontiguousarray(np.asarray(feature).reshape(-1))
    o, h, l, c, de, hi_max, lo_min, bs = _prep_data(open_, high, low, close, day_end, blocks)
    n = c.shape[0]
    if feat.shape[0] != n:
        raise ValueError("feature and price arrays must have the same length")
    nd = de.shape[0]
    n_words = (n + 63) // 64
    xl_bits = bits_from_indices(exit_long_bars, n)
    xs_bits = bits_from_indices(exit_short_bars, n)
    thrs = np.ascontiguousarray(np.asarray(thresholds, dtype=np.float64))
    m = thrs.shape[0]
    if isinstance(sl_stop, (list, tuple, np.ndarray)):
        sls = np.ascontiguousarray(np.asarray(sl_stop, dtype=np.float64))
    else:
        sls = np.full(m, float(sl_stop or 0.0), dtype=np.float64)
    if isinstance(tp_stop, (list, tuple, np.ndarray)):
        tps = np.ascontiguousarray(np.asarray(tp_stop, dtype=np.float64))
    else:
        tps = np.full(m, float(tp_stop or 0.0), dtype=np.float64)
    hi = np.ascontiguousarray(hi_max, dtype=np.float64)
    lo = np.ascontiguousarray(lo_min, dtype=np.float64)
    if workers is None:
        workers = min(4, os.cpu_count() or 1)
    workers = max(1, min(int(workers), m)) if m else 1
    if m == 0:
        return []
    create = lib.kbt_sweep_create_f32 if feat.dtype == np.float32 else lib.kbt_sweep_create_f64
    handle = create(
        feat.ctypes.data, thrs.ctypes.data, m,
        o.ctypes.data, h.ctypes.data, l.ctypes.data, c.ctypes.data, n,
        xl_bits.ctypes.data, xs_bits.ctypes.data, n_words,
        de.ctypes.data, nd,
        hi.ctypes.data, lo.ctypes.data, hi.shape[0], int(bs),
        float(contracts), sls.ctypes.data, tps.ctypes.data,
        float(fees_frac), float(slip_frac), float(init_cash), int(workers),
    )
    results: list[dict[str, Any]] = []
    nt = ctypes.c_int64(0)
    dd = ctypes.c_double(0.0)
    dur = ctypes.c_int64(0)
    if hasattr(lib, "kbt_sweep_pnls_ptr") and nd > 0:
        owner = _SweepOwner(lib, ctypes.c_void_p(handle).value if not isinstance(handle, int) else handle)
        hval = ctypes.c_void_p(handle).value if not isinstance(handle, int) else handle
        for k in range(m):
            lib.kbt_sweep_meta(handle, k, ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur))
            ntr = int(nt.value)
            deq_ptr = int(lib.kbt_sweep_day_eq_ptr(handle, k) or 0)
            deq = _owned_view(deq_ptr, nd, np.float64, owner) if deq_ptr else np.empty(nd, dtype=np.float64)
            if ntr > 0:
                p_ptr = int(lib.kbt_sweep_pnls_ptr(handle, k) or 0)
                pn = _owned_view(p_ptr, ntr, np.float64, owner) if p_ptr else np.empty(ntr, dtype=np.float64)
            else:
                pn = np.empty(0, dtype=np.float64)
            results.append({
                "threshold": float(thrs[k]),
                "day_eq": deq,
                "pnls": pn,
                "n_trades": ntr,
                "max_drawdown_pct": float(dd.value),
                "max_drawdown_duration_bars": int(dur.value),
            })
        return results
    try:
        for k in range(m):
            lib.kbt_sweep_meta(handle, k, ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur))
            ntr = int(nt.value)
            deq = np.empty(nd, dtype=np.float64)
            pn = np.empty(max(1, ntr), dtype=np.float64)
            lib.kbt_sweep_copy_day_eq(handle, k, deq.ctypes.data)
            if ntr:
                lib.kbt_sweep_copy_pnls(handle, k, pn.ctypes.data, ntr)
            results.append({
                "threshold": float(thrs[k]),
                "day_eq": deq,
                "pnls": pn,
                "n_trades": ntr,
                "max_drawdown_pct": float(dd.value),
                "max_drawdown_duration_bars": int(dur.value),
            })
    finally:
        lib.kbt_sweep_free(handle)
    return results


def simulate_advanced(
    *,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    long_bits: np.ndarray,
    short_bits: np.ndarray,
    exit_long_bits: np.ndarray,
    exit_short_bits: np.ndarray,
    day_end: np.ndarray,
    contracts: float = 1.0,
    sl_stop: float = 0.0,
    tp_stop: float = 0.0,
    fees_frac: float = 0.0,
    slip_frac: float = 0.0,
    init_cash: float = 100_000.0,
    trail_frac: float = 0.0,
    be_trigger_frac: float = 0.0,
    max_bars: int = 0,
    sizing_mode: str = "fixed",
    size_value: float | None = None,
    entry_order_type: str = "market",
    entry_offset_frac: float = 0.0,
    entry_ttl_bars: int = 1,
    partial_frac: float = 0.0,
    tp2_frac: float = 0.0,
    record_trades: bool = True,
) -> dict[str, Any]:
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_simulate_advanced"):
        raise RuntimeError("Rust library without advanced kernel")
    o = np.ascontiguousarray(np.asarray(open_, dtype=np.float64).reshape(-1))
    h = np.ascontiguousarray(np.asarray(high, dtype=np.float64).reshape(-1))
    l = np.ascontiguousarray(np.asarray(low, dtype=np.float64).reshape(-1))
    c = np.ascontiguousarray(np.asarray(close, dtype=np.float64).reshape(-1))
    n = c.shape[0]
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64).reshape(-1))
    nd = de.shape[0]
    lb = _u64_contig(long_bits)
    sb = _u64_contig(short_bits)
    xlb = _u64_contig(exit_long_bits)
    xsb = _u64_contig(exit_short_bits)
    n_words = lb.shape[0]
    mode_map = {"fixed": 0, "risk": 1, "notional": 2, "leverage": 3}
    order_map = {"market": 0, "limit": 1, "stop": 2}
    if sizing_mode not in mode_map:
        raise ValueError(f"unknown sizing_mode {sizing_mode!r}")
    if entry_order_type not in order_map:
        raise ValueError(f"unknown entry_order_type {entry_order_type!r}")
    if size_value is None:
        size_value = float(contracts)
    entries = _cnt_bits(lb) + _cnt_bits(sb)
    max_trades = max(2, entries * (2 if partial_frac > 0.0 else 1) + 2)
    day_eq = np.empty(nd, dtype=np.float64)
    pnls = np.empty(max_trades, dtype=np.float64)
    tr_entry = np.empty(max_trades, dtype=np.int64)
    tr_exit = np.empty(max_trades, dtype=np.int64)
    tr_epx = np.empty(max_trades, dtype=np.float64)
    tr_xpx = np.empty(max_trades, dtype=np.float64)
    tr_side = np.empty(max_trades, dtype=np.int32)
    tr_reason = np.empty(max_trades, dtype=np.int32)
    nt = ctypes.c_int64(0)
    dd = ctypes.c_double(0.0)
    dur = ctypes.c_int64(0)
    lib.kbt_simulate_advanced(
        o.ctypes.data, h.ctypes.data, l.ctypes.data, c.ctypes.data, n,
        lb.ctypes.data, sb.ctypes.data, xlb.ctypes.data, xsb.ctypes.data, n_words,
        de.ctypes.data, nd,
        float(contracts), float(sl_stop), float(tp_stop), float(fees_frac),
        float(slip_frac), float(init_cash),
        float(trail_frac), float(be_trigger_frac), int(max_bars),
        int(mode_map[sizing_mode]), float(size_value),
        int(order_map[entry_order_type]), float(entry_offset_frac), int(entry_ttl_bars),
        float(partial_frac), float(tp2_frac),
        1 if record_trades else 0, int(max_trades),
        day_eq.ctypes.data, pnls.ctypes.data, tr_entry.ctypes.data, tr_exit.ctypes.data,
        tr_epx.ctypes.data, tr_xpx.ctypes.data, tr_side.ctypes.data, tr_reason.ctypes.data,
        ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur),
    )
    k = int(nt.value)
    if record_trades:
        return {
            "day_eq": day_eq,
            "pnls": pnls[:k].copy(),
            "entry_idx": tr_entry[:k].copy(),
            "exit_idx": tr_exit[:k].copy(),
            "entry_price": tr_epx[:k].copy(),
            "exit_price": tr_xpx[:k].copy(),
            "side": tr_side[:k].astype(np.int8),
            "reason": tr_reason[:k].astype(np.int8),
            "n_trades": k,
            "max_drawdown_pct": float(dd.value),
            "max_drawdown_duration_bars": int(dur.value),
        }
    return {
        "day_eq": day_eq,
        "pnls": pnls[:k].copy(),
        "n_trades": k,
        "max_drawdown_pct": float(dd.value),
        "max_drawdown_duration_bars": int(dur.value),
    }


def tick_l2_features(bid_px, bid_sz, ask_px, ask_sz, tick_size, trade_size=None, trade_side=None, window=100):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_l2_features"):
        return None
    bpx = np.ascontiguousarray(np.asarray(bid_px, dtype=np.float64))
    bsz = np.ascontiguousarray(np.asarray(bid_sz, dtype=np.float64))
    apx = np.ascontiguousarray(np.asarray(ask_px, dtype=np.float64))
    asz = np.ascontiguousarray(np.asarray(ask_sz, dtype=np.float64))
    n, levels = bpx.shape
    has_trade = trade_size is not None and trade_side is not None
    tsz = tside = None
    if has_trade:
        if int(window) < 1:
            raise ValueError("window must be >= 1")
        tsz = np.ascontiguousarray(np.asarray(trade_size, dtype=np.float64).reshape(-1))
        tside = np.ascontiguousarray(np.asarray(trade_side, dtype=np.float64).reshape(-1))
        if tsz.shape[0] != n or tside.shape[0] != n:
            raise ValueError("all input arrays must have the same length")
    keys = ["mid", "microprice", "microprice_dev", "spread", "spread_ticks",
            "obi", "depth_imbalance", "ofi"]
    if has_trade:
        keys.extend(["trade_imbalance", "cum_delta"])
    # One contiguous output slab: fewer page faults/allocations than 10 separate arrays.
    buf = np.empty((len(keys), n), dtype=np.float64)
    outs = {k: buf[i] for i, k in enumerate(keys)}
    tfi_ptr = int(buf[8].ctypes.data) if has_trade else 0
    delta_ptr = int(buf[9].ctypes.data) if has_trade else 0
    lib.kbt_l2_features(
        bpx.ctypes.data, bsz.ctypes.data, apx.ctypes.data, asz.ctypes.data,
        n, levels, float(tick_size),
        int(tsz.ctypes.data) if has_trade else 0,
        int(tside.ctypes.data) if has_trade else 0,
        1 if has_trade else 0, int(window),
        int(buf[0].ctypes.data), int(buf[1].ctypes.data), int(buf[2].ctypes.data),
        int(buf[3].ctypes.data), int(buf[4].ctypes.data), int(buf[5].ctypes.data),
        int(buf[6].ctypes.data), int(buf[7].ctypes.data), tfi_ptr, delta_ptr,
    )
    return outs


def tick_opt_available() -> bool:
    lib = load_library()
    return lib is not None and hasattr(lib, "kbt_microprice") and hasattr(lib, "kbt_bs_price")


def _f64(a: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64).reshape(-1))


def tick_microprice(bid, ask, bsz, asz):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_microprice"):
        raise RuntimeError("Rust tick kernel unavailable")
    b, a, bs, az = _f64(bid), _f64(ask), _f64(bsz), _f64(asz)
    out = np.empty(b.shape[0], dtype=np.float64)
    lib.kbt_microprice(b.ctypes.data, a.ctypes.data, bs.ctypes.data, az.ctypes.data, b.shape[0], out.ctypes.data)
    return out


def tick_obi(bsz, asz):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_obi"):
        raise RuntimeError("Rust tick kernel unavailable")
    bs, az = _f64(bsz), _f64(asz)
    out = np.empty(bs.shape[0], dtype=np.float64)
    lib.kbt_obi(bs.ctypes.data, az.ctypes.data, bs.shape[0], out.ctypes.data)
    return out


def tick_depth_imbalance(bid_sz, ask_sz):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_depth_imbalance"):
        raise RuntimeError("Rust tick kernel unavailable")
    bs = np.ascontiguousarray(np.asarray(bid_sz, dtype=np.float64))
    az = np.ascontiguousarray(np.asarray(ask_sz, dtype=np.float64))
    n, levels = bs.shape
    out = np.empty(n, dtype=np.float64)
    lib.kbt_depth_imbalance(bs.ctypes.data, az.ctypes.data, n, levels, out.ctypes.data)
    return out


def tick_ofi(bid, ask, bsz, asz):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_ofi"):
        raise RuntimeError("Rust tick kernel unavailable")
    b, a, bs, az = _f64(bid), _f64(ask), _f64(bsz), _f64(asz)
    out = np.empty(b.shape[0], dtype=np.float64)
    lib.kbt_ofi(b.ctypes.data, a.ctypes.data, bs.ctypes.data, az.ctypes.data, b.shape[0], out.ctypes.data)
    return out


def tick_trade_delta(size, side):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_trade_delta"):
        raise RuntimeError("Rust tick kernel unavailable")
    s, sd = _f64(size), _f64(side)
    out = np.empty(s.shape[0], dtype=np.float64)
    lib.kbt_trade_delta(s.ctypes.data, sd.ctypes.data, s.shape[0], out.ctypes.data)
    return out


def tick_trade_flow_imbalance(size, side, window):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_trade_flow_imbalance"):
        raise RuntimeError("Rust tick kernel unavailable")
    s, sd = _f64(size), _f64(side)
    out = np.empty(s.shape[0], dtype=np.float64)
    lib.kbt_trade_flow_imbalance(s.ctypes.data, sd.ctypes.data, s.shape[0], int(window), out.ctypes.data)
    return out


def tick_spread_ticks(bid, ask, tick_size):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_spread_ticks"):
        raise RuntimeError("Rust tick kernel unavailable")
    b, a = _f64(bid), _f64(ask)
    out = np.empty(b.shape[0], dtype=np.float64)
    lib.kbt_spread_ticks(b.ctypes.data, a.ctypes.data, b.shape[0], float(tick_size), out.ctypes.data)
    return out


def tick_depth_vwap(px, sz, n, levels, qty, side_buy):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_depth_vwap"):
        raise RuntimeError("Rust tick kernel unavailable")
    p = np.ascontiguousarray(np.asarray(px, dtype=np.float64))
    s = np.ascontiguousarray(np.asarray(sz, dtype=np.float64))
    out_px = np.empty(n, dtype=np.float64)
    out_fill = np.empty(n, dtype=np.float64)
    lib.kbt_depth_vwap(p.ctypes.data, s.ctypes.data, n, levels, float(qty), 1 if side_buy else 0, out_px.ctypes.data, out_fill.ctypes.data)
    return out_px, out_fill


def tick_simulate_quotes(
    bid_px, bid_sz, ask_px, ask_sz, n, levels,
    le, lx, se, sx, day_end,
    tick_size, contracts, stop_ticks, target_ticks, slippage_ticks, latency_events,
    fee_per_side_usd, multiplier, init_cash,
):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_simulate_quotes"):
        raise RuntimeError("Rust tick simulator unavailable")
    bpx = np.ascontiguousarray(np.asarray(bid_px, dtype=np.float64))
    bsz = np.ascontiguousarray(np.asarray(bid_sz, dtype=np.float64))
    apx = np.ascontiguousarray(np.asarray(ask_px, dtype=np.float64))
    asz = np.ascontiguousarray(np.asarray(ask_sz, dtype=np.float64))
    leb = np.ascontiguousarray(np.asarray(le, dtype=np.bool_))
    lxb = np.ascontiguousarray(np.asarray(lx, dtype=np.bool_))
    seb = np.ascontiguousarray(np.asarray(se, dtype=np.bool_))
    sxb = np.ascontiguousarray(np.asarray(sx, dtype=np.bool_))
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64))
    nd = de.shape[0]
    cap = n // 2 + 4
    day_eq = np.empty(nd, dtype=np.float64)
    pnls = np.empty(cap, dtype=np.float64)
    ei = np.empty(cap, dtype=np.int64)
    xi = np.empty(cap, dtype=np.int64)
    side = np.empty(cap, dtype=np.int32)
    reason = np.empty(cap, dtype=np.int32)
    epx = np.empty(cap, dtype=np.float64)
    xpx = np.empty(cap, dtype=np.float64)
    nt = ctypes.c_int64(0)
    dd = ctypes.c_double(0.0)
    dur = ctypes.c_int64(0)
    lib.kbt_simulate_quotes(
        bpx.ctypes.data, bsz.ctypes.data, apx.ctypes.data, asz.ctypes.data,
        n, levels, leb.ctypes.data, lxb.ctypes.data, seb.ctypes.data, sxb.ctypes.data,
        de.ctypes.data, nd, float(tick_size), float(contracts), float(stop_ticks),
        float(target_ticks), int(slippage_ticks), int(latency_events),
        float(fee_per_side_usd), float(multiplier), float(init_cash),
        day_eq.ctypes.data, pnls.ctypes.data, ei.ctypes.data, xi.ctypes.data,
        side.ctypes.data, reason.ctypes.data, epx.ctypes.data, xpx.ctypes.data,
        cap, ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur),
    )
    k = int(nt.value)
    return {
        "day_eq": day_eq, "pnls": pnls[:k].copy(), "entry_idx": ei[:k].copy(),
        "exit_idx": xi[:k].copy(), "side": side[:k].astype(np.int8),
        "reason": reason[:k].astype(np.int8), "entry_price": epx[:k].copy(),
        "exit_price": xpx[:k].copy(), "n_trades": k,
        "max_drawdown_pct": float(dd.value),
        "max_drawdown_duration_bars": int(dur.value),
    }


def options_bs_price(S, K, T, R, V, Q, is_call):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_bs_price"):
        raise RuntimeError("Rust options kernel unavailable")
    s, k, t, r, v, q = _f64(S), _f64(K), _f64(T), _f64(R), _f64(V), _f64(Q)
    ic = np.ascontiguousarray(np.asarray(is_call, dtype=np.uint8))
    n = s.shape[0]
    out = np.empty(n, dtype=np.float64)
    lib.kbt_bs_price(n, s.ctypes.data, k.ctypes.data, t.ctypes.data, r.ctypes.data, v.ctypes.data, q.ctypes.data, ic.ctypes.data, out.ctypes.data)
    return out


def options_bs_greeks(S, K, T, R, V, Q, is_call):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_bs_greeks"):
        raise RuntimeError("Rust options kernel unavailable")
    s, k, t, r, v, q = _f64(S), _f64(K), _f64(T), _f64(R), _f64(V), _f64(Q)
    ic = np.ascontiguousarray(np.asarray(is_call, dtype=np.uint8))
    n = s.shape[0]
    delta = np.empty(n, dtype=np.float64)
    gamma = np.empty(n, dtype=np.float64)
    vega = np.empty(n, dtype=np.float64)
    theta = np.empty(n, dtype=np.float64)
    rho = np.empty(n, dtype=np.float64)
    lib.kbt_bs_greeks(n, s.ctypes.data, k.ctypes.data, t.ctypes.data, r.ctypes.data, v.ctypes.data, q.ctypes.data, ic.ctypes.data, delta.ctypes.data, gamma.ctypes.data, vega.ctypes.data, theta.ctypes.data, rho.ctypes.data)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def options_implied_vol(P, S, K, T, R, Q, is_call):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_implied_vol"):
        raise RuntimeError("Rust options kernel unavailable")
    p, s, k, t, r, q = _f64(P), _f64(S), _f64(K), _f64(T), _f64(R), _f64(Q)
    ic = np.ascontiguousarray(np.asarray(is_call, dtype=np.uint8))
    n = p.shape[0]
    out = np.empty(n, dtype=np.float64)
    lib.kbt_implied_vol(n, p.ctypes.data, s.ctypes.data, k.ctypes.data, t.ctypes.data, r.ctypes.data, q.ctypes.data, ic.ctypes.data, out.ctypes.data)
    return out


def options_simulate(
    premiums, signs, qty_abs, mults, expiries, ent, ext, day_end,
    init_cash, fee_one_side, slippage_frac, latency_events,
):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_option_simulate"):
        raise RuntimeError("Rust options simulator unavailable")
    prem = np.ascontiguousarray(np.asarray(premiums, dtype=np.float64))
    n_legs, n = prem.shape
    sg = np.ascontiguousarray(np.asarray(signs, dtype=np.int32))
    qa = np.ascontiguousarray(np.asarray(qty_abs, dtype=np.float64))
    mu = np.ascontiguousarray(np.asarray(mults, dtype=np.float64))
    ex = np.ascontiguousarray(np.asarray(expiries, dtype=np.int64))
    eb = np.ascontiguousarray(np.asarray(ent, dtype=np.bool_)).view(np.uint8)
    xb = np.ascontiguousarray(np.asarray(ext, dtype=np.bool_)).view(np.uint8)
    de = np.ascontiguousarray(np.asarray(day_end, dtype=np.int64))
    nd = de.shape[0]
    cap = n // 2 + 4
    if n > 0:
        cap = min(cap, int(np.count_nonzero(eb)) + 2)
    cap = max(cap, 1)
    day_eq = np.full(nd, np.nan, dtype=np.float64)
    pnls = np.empty(cap, dtype=np.float64)
    ei = np.empty(cap, dtype=np.int64)
    xi = np.empty(cap, dtype=np.int64)
    reason = np.empty(cap, dtype=np.int32)
    ev = np.empty(cap, dtype=np.float64)
    xv = np.empty(cap, dtype=np.float64)
    fees = np.empty(cap, dtype=np.float64)
    nt = ctypes.c_int64(0)
    dd = ctypes.c_double(0.0)
    dur = ctypes.c_int64(0)
    lib.kbt_option_simulate(
        n_legs, n, prem.ctypes.data, sg.ctypes.data, qa.ctypes.data, mu.ctypes.data, ex.ctypes.data,
        eb.ctypes.data, xb.ctypes.data, de.ctypes.data, nd,
        float(init_cash), float(fee_one_side), float(slippage_frac), int(latency_events),
        day_eq.ctypes.data, pnls.ctypes.data, ei.ctypes.data, xi.ctypes.data,
        reason.ctypes.data, ev.ctypes.data, xv.ctypes.data, fees.ctypes.data,
        cap, ctypes.byref(nt), ctypes.byref(dd), ctypes.byref(dur),
    )
    k = int(nt.value)

    def _cut(a):
        return a[:k].copy() if (k * 4 < a.shape[0]) else a[:k]

    return {
        "day_eq": day_eq, "pnls": _cut(pnls), "entry_idx": _cut(ei),
        "exit_idx": _cut(xi), "reason": _cut(reason).astype(np.int8, copy=False),
        "entry_value": _cut(ev), "exit_value": _cut(xv),
        "fees": _cut(fees), "n_trades": k,
        "max_drawdown_pct": float(dd.value),
        "max_drawdown_duration_bars": int(dur.value),
    }


def svg_polyline(values, width: int = 720, height: int = 160, color: str = "#2563eb"):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_report_svg_polyline"):
        return None
    vals = np.ascontiguousarray(np.asarray(values, dtype=np.float64).reshape(-1))
    n = int(vals.shape[0])
    if n == 0:
        return ""
    cb = str(color).encode("utf-8")
    out_ptr = ctypes.c_void_p(0)
    out_len = ctypes.c_size_t(0)
    rc = lib.kbt_report_svg_polyline(
        vals.ctypes.data, n, int(width), int(height),
        cb, len(cb), ctypes.byref(out_ptr), ctypes.byref(out_len),
    )
    if rc != 0:
        return None
    ln = int(out_len.value)
    if not out_ptr.value or ln == 0:
        return ""
    try:
        return ctypes.string_at(int(out_ptr.value), ln).decode("utf-8")
    finally:
        lib.kbt_report_free(int(out_ptr.value), ln)


def ind_available() -> bool:
    lib = load_library()
    return lib is not None and hasattr(lib, "kbt_ind_shift")


def _ind_unary(fn_name, x, *scalars):
    lib = load_library()
    if lib is None or not hasattr(lib, fn_name):
        raise RuntimeError("Rust indicator kernel unavailable")
    a = _f64(x)
    n = a.shape[0]
    out = np.empty(n, dtype=np.float64)
    fn = getattr(lib, fn_name)
    argtypes = fn.argtypes
    # Build ctypes arg list matching configured signature: array ptr, n, extra scalars..., out ptr
    args = [a.ctypes.data, n]
    for idx, sc in enumerate(scalars):
        at = argtypes[2 + idx]
        if at is ctypes.c_int64:
            args.append(int(sc))
        elif at is ctypes.c_double:
            args.append(float(sc))
        else:
            args.append(int(sc))
    args.append(out.ctypes.data)
    fn(*args)
    return out


def ind_shift(x, period):
    return _ind_unary("kbt_ind_shift", x, period)


def ind_diff(x, period):
    return _ind_unary("kbt_ind_diff", x, period)


def ind_change(x, period):
    return _ind_unary("kbt_ind_change", x, period)


def ind_rolling_mean(x, window):
    return _ind_unary("kbt_ind_rolling_mean", x, window)


def ind_rolling_std(x, window, ddof):
    return _ind_unary("kbt_ind_rolling_std", x, window, ddof)


def ind_rolling_min(x, window):
    return _ind_unary("kbt_ind_rolling_min", x, window)


def ind_rolling_max(x, window):
    return _ind_unary("kbt_ind_rolling_max", x, window)


def ind_zscore(x, window):
    return _ind_unary("kbt_ind_zscore", x, window)


def ind_ema(x, period):
    return _ind_unary("kbt_ind_ema", x, period)


def ind_wma(x, period):
    return _ind_unary("kbt_ind_wma", x, period)


def ind_rsi(x, period):
    return _ind_unary("kbt_ind_rsi", x, period)


def ind_bb_upper(x, window, num_std):
    return _ind_unary("kbt_ind_bb_upper", x, window, num_std)


def ind_bb_lower(x, window, num_std):
    return _ind_unary("kbt_ind_bb_lower", x, window, num_std)


def ind_clip(x, lo, hi):
    return _ind_unary("kbt_ind_clip", x, lo, hi)


def ind_true_range(high, low, close):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_ind_true_range"):
        raise RuntimeError("Rust indicator kernel unavailable")
    h, l, c = _f64(high), _f64(low), _f64(close)
    n = h.shape[0]
    if l.shape[0] != n or c.shape[0] != n:
        raise ValueError("high, low and close must have the same length")
    out = np.empty(n, dtype=np.float64)
    lib.kbt_ind_true_range(h.ctypes.data, l.ctypes.data, c.ctypes.data, n, out.ctypes.data)
    return out


def ind_atr(high, low, close, period):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_ind_atr"):
        raise RuntimeError("Rust indicator kernel unavailable")
    h, l, c = _f64(high), _f64(low), _f64(close)
    n = h.shape[0]
    if l.shape[0] != n or c.shape[0] != n:
        raise ValueError("high, low and close must have the same length")
    out = np.empty(n, dtype=np.float64)
    lib.kbt_ind_atr(h.ctypes.data, l.ctypes.data, c.ctypes.data, n, int(period), out.ctypes.data)
    return out


def ind_vwap(price, volume):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_ind_vwap"):
        raise RuntimeError("Rust indicator kernel unavailable")
    p, v = _f64(price), _f64(volume)
    n = p.shape[0]
    if v.shape[0] != n:
        raise ValueError("price and volume must have the same length")
    out = np.empty(n, dtype=np.float64)
    lib.kbt_ind_vwap(p.ctypes.data, v.ctypes.data, n, out.ctypes.data)
    return out


def ind_cross(a, b, above):
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_ind_cross_above"):
        raise RuntimeError("Rust indicator kernel unavailable")
    aa, bb = _f64(a), _f64(b)
    n = aa.shape[0]
    if bb.shape[0] != n:
        raise ValueError("cross_above/cross_below inputs must have the same length")
    out = np.empty(n, dtype=np.uint8)
    fn = lib.kbt_ind_cross_above if above else lib.kbt_ind_cross_below
    fn(aa.ctypes.data, bb.ctypes.data, n, out.ctypes.data)
    return out.astype(np.bool_)


def io_bin_available() -> bool:
    lib = load_library()
    return lib is not None and hasattr(lib, "kbt_io_csv_to_bin")


_FMT_FN = {"csv": "kbt_io_csv_to_bin", "parquet": "kbt_io_parquet_to_bin",
           "pq": "kbt_io_parquet_to_bin", "feather": "kbt_io_feather_to_bin",
           "arrow": "kbt_io_feather_to_bin", "ipc": "kbt_io_feather_to_bin"}
_FMT_CODE = {"csv": 0, "parquet": 1, "pq": 1, "feather": 2, "arrow": 2, "ipc": 2}


class _CDouble(ctypes.c_double):
    """ctypes element carrying the Rust buffer owner through ndarray.base."""


class _CInt64(ctypes.c_int64):
    pass


class _CInt32(ctypes.c_int32):
    pass


class _ResultOwner:
    """Owns Rust-allocated output buffers referenced by zero-copy NumPy views."""

    __slots__ = ("_lib", "_frees", "_alive")

    def __init__(self, lib: ctypes.CDLL):
        self._lib = lib
        self._frees: list[tuple[int, int, int]] = []
        self._alive = True

    def add(self, ptr: int, n: int, kind: int) -> None:
        if ptr and n > 0:
            self._frees.append((int(ptr), int(n), int(kind)))

    def __del__(self):
        if not self._alive:
            return
        self._alive = False
        fns = (self._lib.kbt_free_f64, self._lib.kbt_free_i64, self._lib.kbt_free_i32)
        for ptr, n, kind in getattr(self, "_frees", []):
            try:
                fns[kind](ptr, n)
            except Exception:  # pragma: no cover
                pass


class _StrategySweepOwner:
    __slots__ = ("_lib", "_h", "_alive")

    def __init__(self, lib: ctypes.CDLL, handle: int):
        self._lib = lib
        self._h = handle
        self._alive = True

    def __del__(self):
        if not self._alive:
            return
        self._alive = False
        try:
            self._lib.kbt_strategy_sweep_free(self._h)
        except Exception:  # pragma: no cover
            pass


class _SweepOwner:
    __slots__ = ("_lib", "_h", "_alive")

    def __init__(self, lib: ctypes.CDLL, handle: int):
        self._lib = lib
        self._h = handle
        self._alive = True

    def __del__(self):
        if not self._alive:
            return
        self._alive = False
        try:
            self._lib.kbt_sweep_free(self._h)
        except Exception:  # pragma: no cover
            pass


def _owned_view(ptr: int, n: int, dtype: Any, owner: Any) -> np.ndarray:
    if dtype == np.int64:
        ct = (_CInt64 * n).from_address(ptr)
    elif dtype == np.int32:
        ct = (_CInt32 * n).from_address(ptr)
    else:
        ct = (_CDouble * n).from_address(ptr)
    ct._owner = owner
    return np.ndarray(shape=(n,), dtype=dtype, buffer=ct)


class _IoOwner:
    __slots__ = ("_lib", "_h", "_alive")

    def __init__(self, lib: ctypes.CDLL, handle: int):
        self._lib = lib
        self._h = handle
        self._alive = True

    def __del__(self):
        if not self._alive:
            return
        self._alive = False
        try:
            self._lib.kbt_io_table_free(self._h)
        except Exception:  # pragma: no cover - interpreter shutdown
            pass


def _io_new_available(lib: ctypes.CDLL) -> bool:
    return hasattr(lib, "kbt_io_open")


def _configure_sierra(lib: ctypes.CDLL) -> None:
    if getattr(lib, "_kbt_sierra_cfg", False):
        return
    vp, sz = ctypes.c_void_p, ctypes.c_size_t
    if hasattr(lib, "kbt_scid_to_table"):
        lib.kbt_scid_to_table.argtypes = [
            ctypes.c_char_p, ctypes.c_int64, sz, ctypes.c_int64,
            vp, vp, sz,
        ]
        lib.kbt_scid_to_table.restype = vp
    if hasattr(lib, "kbt_scid_ticks_to_table"):
        lib.kbt_scid_ticks_to_table.argtypes = [
            ctypes.c_char_p, sz, ctypes.c_int64, vp, vp, sz,
        ]
        lib.kbt_scid_ticks_to_table.restype = vp
    if hasattr(lib, "kbt_depth_to_table"):
        lib.kbt_depth_to_table.argtypes = [
            ctypes.c_char_p, ctypes.c_double, sz, ctypes.c_int64,
            sz, ctypes.c_int64, vp, vp, sz,
        ]
        lib.kbt_depth_to_table.restype = vp
    lib._kbt_sierra_cfg = True


def _sierra_wanted_maps(columns):
    if columns is None:
        return None, None, 0, 0, 0
    want = list(dict.fromkeys(str(c) for c in columns))
    if not want:
        return None, None, 0, 0, 0
    enc = [w.encode("utf-8") for w in want]
    names_arr = (ctypes.c_char_p * len(enc))(*enc)
    lens_arr = (ctypes.c_size_t * len(enc))(*[len(e) for e in enc])
    names_ptr = ctypes.cast(names_arr, ctypes.c_void_p)
    lens_ptr = ctypes.cast(lens_arr, ctypes.c_void_p)
    return names_arr, lens_arr, len(enc), names_ptr, lens_ptr


def _table_handle_to_arrays(lib: ctypes.CDLL, handle) -> dict[str, Any]:
    owner = _IoOwner(lib, handle)
    out: dict[str, Any] = {}
    ncols = int(lib.kbt_io_table_ncols(handle))
    for ci in range(ncols):
        np_ptr = lib.kbt_io_col_name_ptr(handle, ci)
        np_len = int(lib.kbt_io_col_name_len(handle, ci))
        name = ctypes.string_at(np_ptr, np_len).decode("utf-8")
        ctype = int(lib.kbt_io_col_type(handle, ci))
        n = int(lib.kbt_io_col_len(handle, ci))
        ptr = int(lib.kbt_io_col_ptr(handle, ci) or 0)
        if ctype == 1:
            out[name] = _owned_view(ptr, n, np.int64, owner) if (n and ptr) else np.empty(0, dtype=np.int64)
        else:
            out[name] = _owned_view(ptr, n, np.float64, owner) if (n and ptr) else np.empty(0, dtype=np.float64)
    return out


def scid_to_arrays(path: str, timeframe_ns: int, start: int = 0, limit: int | None = None, columns=None):
    """Read Sierra `.scid` bars natively into NumPy arrays."""
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_scid_to_table"):
        raise RuntimeError("Rust native .scid loader unavailable (rebuild rust core)")
    _configure_sierra(lib)
    maps = _sierra_wanted_maps(columns)
    names_arr, lens_arr, n_names, names_ptr, lens_ptr = maps
    lim = -1 if limit is None else int(limit)
    handle = lib.kbt_scid_to_table(
        str(path).encode("utf-8"), int(timeframe_ns), int(start), lim,
        names_ptr or 0, lens_ptr or 0, n_names,
    )
    if not handle:
        raise ValueError(f"Rust native scid read failed: {path}")
    return _table_handle_to_arrays(lib, handle)


def scid_ticks_to_arrays(path: str, start: int = 0, limit: int | None = None, columns=None):
    """Read raw Sierra `.scid` record rows natively into NumPy arrays."""
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_scid_ticks_to_table"):
        raise RuntimeError("Rust native .scid tick loader unavailable (rebuild rust core)")
    _configure_sierra(lib)
    names_arr, lens_arr, n_names, names_ptr, lens_ptr = _sierra_wanted_maps(columns)
    lim = -1 if limit is None else int(limit)
    handle = lib.kbt_scid_ticks_to_table(
        str(path).encode("utf-8"), int(start), lim,
        names_ptr or 0, lens_ptr or 0, n_names,
    )
    if not handle:
        raise ValueError(f"Rust native scid tick read failed: {path}")
    return _table_handle_to_arrays(lib, handle)


def depth_to_arrays(
    path: str, price_multiplier: float = 1.0, levels: int = 10,
    timeframe_ns: int = 0, start: int = 0, limit: int | None = None,
):
    """Read Sierra `.depth` book snapshots natively into wide column arrays."""
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_depth_to_table"):
        raise RuntimeError("Rust native .depth loader unavailable (rebuild rust core)")
    _configure_sierra(lib)
    lim = -1 if limit is None else int(limit)
    handle = lib.kbt_depth_to_table(
        str(path).encode("utf-8"), float(price_multiplier), int(levels),
        int(timeframe_ns), int(start), lim, 0, 0, 0,
    )
    if not handle:
        raise ValueError(f"Rust native depth read failed: {path}")
    return _table_handle_to_arrays(lib, handle)


def io_table_to_chunks(path: str, fmt: str, columns=None):
    """Read CSV/Parquet/Feather into per-chunk zero-copy NumPy views.

    Multi-batch Arrow files keep their native chunks (no concatenation copy);
    returns ``{column: [array, ...]}`` with int64 timestamp columns and float64
    numeric columns. Falls back to a single contiguous chunk when a column
    needs type/null conversion.
    """
    lib = load_library()
    if lib is None or not hasattr(lib, "kbt_io_open_chunks") or fmt not in _FMT_CODE:
        raise RuntimeError("Rust chunked Arrow reader unavailable (rebuild rust core)")
    if not getattr(lib, "_kbt_chunks_cfg", False):
        lib.kbt_io_open_chunks.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.kbt_io_open_chunks.restype = ctypes.c_void_p
        lib.kbt_io_col_chunk_count.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.kbt_io_col_chunk_count.restype = ctypes.c_size_t
        lib.kbt_io_col_chunk_ptr.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        lib.kbt_io_col_chunk_ptr.restype = ctypes.c_void_p
        lib.kbt_io_col_chunk_len.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        lib.kbt_io_col_chunk_len.restype = ctypes.c_size_t
        lib._kbt_chunks_cfg = True
    want = None if columns is None else list(dict.fromkeys(str(c) for c in columns))
    if want is not None and len(want) > 0:
        enc = [w.encode("utf-8") for w in want]
        names_arr = (ctypes.c_char_p * len(enc))(*enc)
        lens_arr = (ctypes.c_size_t * len(enc))(*[len(e) for e in enc])
        names_ptr = ctypes.cast(names_arr, ctypes.c_void_p)
        lens_ptr = ctypes.cast(lens_arr, ctypes.c_void_p)
        n_names = len(enc)
    else:
        names_ptr = lens_ptr = 0
        n_names = 0
    handle = lib.kbt_io_open_chunks(str(path).encode("utf-8"), _FMT_CODE[fmt], names_ptr, lens_ptr, n_names)
    if not handle:
        raise ValueError(f"Rust binary {fmt} read failed")
    owner = _IoOwner(lib, handle)
    out: dict[str, list[np.ndarray]] = {}
    ncols = int(lib.kbt_io_table_ncols(handle))
    for ci in range(ncols):
        np_ptr = lib.kbt_io_col_name_ptr(handle, ci)
        np_len = int(lib.kbt_io_col_name_len(handle, ci))
        name = ctypes.string_at(np_ptr, np_len).decode("utf-8")
        ctype = int(lib.kbt_io_col_type(handle, ci))
        dtype = np.int64 if ctype == 1 else np.float64
        nchunks = int(lib.kbt_io_col_chunk_count(handle, ci))
        chunks: list[np.ndarray] = []
        for k in range(nchunks):
            n = int(lib.kbt_io_col_chunk_len(handle, ci, k))
            ptr = int(lib.kbt_io_col_chunk_ptr(handle, ci, k) or 0)
            if n == 0 or not ptr:
                chunks.append(np.empty(0, dtype=dtype))
            else:
                chunks.append(_owned_view(ptr, n, dtype, owner))
        out[name] = chunks
    return out


def io_table_to_arrays(path: str, fmt: str, columns=None):
    """Read CSV/Parquet/Feather into NumPy arrays.

    Uses Rust-owned typed columns when available and returns zero-copy views
    whose lifetime is tied to the Rust table handle. When ``columns`` is
    provided the projection is pushed into the Rust reader (Parquet/Feather
    column projection, CSV selective parsing). Falls back to the packed
    binary transport when running against an older native library.
    """
    lib = load_library()
    want = None if columns is None else list(dict.fromkeys(str(c) for c in columns))
    if fmt in _FMT_CODE and lib is not None and _io_new_available(lib):
        projected = False
        pb = str(path).encode("utf-8")
        if want is not None and hasattr(lib, "kbt_io_open_proj"):
            enc = [w.encode("utf-8") for w in want]
            if enc:
                names_arr = (ctypes.c_char_p * len(enc))(*enc)
                lens_arr = (ctypes.c_size_t * len(enc))(*[len(e) for e in enc])
                names_ptr = ctypes.cast(names_arr, ctypes.c_void_p)
                lens_ptr = ctypes.cast(lens_arr, ctypes.c_void_p)
            else:
                names_ptr = lens_ptr = 0
            handle = lib.kbt_io_open_proj(pb, _FMT_CODE[fmt], names_ptr, lens_ptr, len(enc))
            projected = True
        else:
            handle = lib.kbt_io_open(pb, _FMT_CODE[fmt])
        if not handle:
            raise ValueError(f"Rust binary {fmt} read failed")
        owner = _IoOwner(lib, handle)
        out: dict[str, Any] = {}
        try:
            ncols = int(lib.kbt_io_table_ncols(handle))
            for ci in range(ncols):
                np_ptr = lib.kbt_io_col_name_ptr(handle, ci)
                np_len = int(lib.kbt_io_col_name_len(handle, ci))
                name = ctypes.string_at(np_ptr, np_len).decode("utf-8")
                ctype = int(lib.kbt_io_col_type(handle, ci))
                n = int(lib.kbt_io_col_len(handle, ci))
                ptr = int(lib.kbt_io_col_ptr(handle, ci) or 0)
                if ctype == 1:
                    if n == 0 or not ptr:
                        out[name] = np.empty(0, dtype=np.int64)
                        continue
                    out[name] = _owned_view(ptr, n, np.int64, owner)
                else:
                    if n == 0 or not ptr:
                        out[name] = np.empty(0, dtype=np.float64)
                        continue
                    out[name] = _owned_view(ptr, n, np.float64, owner)
        except Exception:
            raise
        if want is not None and not projected:
            out = {k: v for k, v in out.items() if k in want}
        return out
    import json
    fn_name = _FMT_FN.get(fmt)
    if lib is None or fn_name is None or not hasattr(lib, fn_name):
        raise RuntimeError(f"Rust binary {fmt} IO unavailable")
    if not getattr(lib, "_kbt_bin_cfg", False):
        fn_args = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)]
        for n in set(_FMT_FN.values()):
            if hasattr(lib, n):
                getattr(lib, n).argtypes = fn_args
                getattr(lib, n).restype = ctypes.c_int
        lib.kbt_io_free_bin.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.kbt_io_free_bin.restype = None
        lib._kbt_bin_cfg = True
    fn = getattr(lib, fn_name)
    ptr = ctypes.c_void_p(0); length = ctypes.c_size_t(0)
    rc = fn(str(path).encode("utf-8"), ctypes.byref(ptr), ctypes.byref(length))
    if rc != 0 or not ptr.value:
        raise ValueError(f"Rust binary {fmt} read failed (code {rc})")
    try:
        base = int(ptr.value)
        hlen = int.from_bytes(ctypes.string_at(base, 4), "little")
        header = json.loads(ctypes.string_at(base + 4, hlen).decode("utf-8"))
        data0 = base + 4 + hlen
        out = {}
        for col in header["cols"]:
            n = int(col["n"]); off = data0 + int(col["off"])
            if col["type"] == "i64":
                arr = np.ctypeslib.as_array(ctypes.cast(ctypes.c_void_p(off), ctypes.POINTER(ctypes.c_int64)), shape=(n,)).copy()
                out[col["name"]] = arr.astype(np.int64, copy=False)
            else:
                arr = np.ctypeslib.as_array(ctypes.cast(ctypes.c_void_p(off), ctypes.POINTER(ctypes.c_double)), shape=(n,)).copy()
                out[col["name"]] = arr.astype(np.float64, copy=False)
        return out
    finally:
        lib.kbt_io_free_bin(ptr, length)
