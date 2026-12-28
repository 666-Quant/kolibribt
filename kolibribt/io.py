"""Data loading and bar-frame helpers for KolibriBT.

A bar frame is simply a dict of 1-D numpy arrays: ``open``, ``high``, ``low``,
``close`` are required; any extra numeric columns are features available to
rule expressions (e.g. ``microprice_dev``, ``delta_norm``). Optional
``ts_event`` holds int64 nanoseconds since epoch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
import json

import numpy as np

from . import _rust

__all__ = [
    "load_csv",
    "load_parquet",
    "load_arrow_chunks",
    "load_scid",
    "load_scid_ticks",
    "load_scid_continuous",
    "load_depth",
    "to_frame",
    "trading_day_arrays",
    "day_end_from_day_ids",
]

_REQUIRED = ("open", "high", "low", "close")
_TS_NAMES = ("ts_event", "timestamp", "ts", "time", "datetime", "date")


def _normalize_columns(raw: dict[str, Any], *, drop: Iterable[str] = ()) -> dict[str, np.ndarray]:
    drop_set = set(drop)
    out: dict[str, np.ndarray] = {}
    for k, v in raw.items():
        name = str(k)
        if name in drop_set:
            continue
        lname = name.lower()
        if lname in _TS_NAMES and name != "ts_event":
            name = "ts_event"
        try:
            arr = np.asarray(v)
        except Exception:  # pragma: no cover
            continue
        if arr.ndim != 1:
            continue
        kind = arr.dtype.kind
        if kind in ("i", "u", "f", "b"):
            if name == "ts_event":
                out[name] = np.ascontiguousarray(arr, dtype=np.int64).reshape(-1)
            else:
                out[name] = np.ascontiguousarray(arr, dtype=np.float64)
        elif kind == "M" and name == "ts_event":
            out[name] = np.ascontiguousarray(arr.astype("datetime64[ns]").astype(np.int64))
    return out


def to_frame(data: Any) -> dict[str, np.ndarray]:
    """Convert a pandas DataFrame / dict of arrays to a normalized bar frame."""
    if isinstance(data, dict):
        frame = _normalize_columns(data)
    elif hasattr(data, "columns") and hasattr(data, "to_dict"):
        raw = {str(c): data[c].to_numpy() for c in data.columns}
        frame = _normalize_columns(raw)
    else:
        raise TypeError("data must be a dict of arrays or a pandas DataFrame")
    if "ts_event" in frame and not np.issubdtype(frame["ts_event"].dtype, np.integer):
        frame["ts_event"] = frame["ts_event"].astype(np.int64)
    for key in _REQUIRED:
        if key not in frame:
            raise ValueError(f"bar frame is missing required column {key!r}")
        arr = frame[key]
        if arr.dtype != np.float64 or not arr.flags.c_contiguous:
            frame[key] = np.ascontiguousarray(arr, dtype=np.float64)
    n = frame["close"].shape[0]
    for key in _REQUIRED:
        if frame[key].shape[0] != n:
            raise ValueError(f"column {key!r} length {frame[key].shape[0]} != {n}")
    for key in list(frame.keys()):
        if frame[key].shape[0] != n:
            raise ValueError(f"column {key!r} length {frame[key].shape[0]} != {n}")
    return frame


def _use_rust_io() -> bool:
    return _rust.backend() == "rust" and _rust.io_bin_available()


def _read_table(path: str | Path, *, format: str | None = None, columns: Iterable[str] | None = None) -> dict[str, Any]:
    p = Path(path)
    fmt = (format or p.suffix.lstrip(".")).lower()
    if fmt in ("csv", "parquet", "pq", "arrow", "feather", "ipc") and _use_rust_io():
        want = None if columns is None else list(dict.fromkeys(str(c) for c in columns))
        raw = _rust.io_table_to_arrays(str(p), fmt, columns=want)
        out: dict[str, Any] = {}
        for k in list(raw.keys()):
            v = raw.pop(k)
            if str(k).lower() in _TS_NAMES:
                out["ts_event"] = np.asarray(v, dtype=np.int64)
            else:
                out[str(k)] = np.asarray(v, dtype=np.float64)
        return out
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pandas is required for load_csv/load_parquet (pip install kolibribt[pandas])") from exc
    if columns is not None:
        want = list(dict.fromkeys(list(columns)))
    else:
        want = None
    if fmt in ("parquet", "pq"):
        df = pd.read_parquet(p, columns=want)
    elif fmt == "csv":
        df = pd.read_csv(p, usecols=want) if want else pd.read_csv(p)
    elif fmt in ("arrow", "feather", "ipc"):
        df = pd.read_feather(p, columns=want) if want else pd.read_feather(p)
    else:
        raise ValueError(f"unsupported file format: {fmt!r}")
    raw: dict[str, Any] = {}
    for c in df.columns:
        if str(c).lower() in _TS_NAMES:
            raw["ts_event"] = df[c].to_numpy()
        else:
            raw[str(c)] = df[c].to_numpy()
    return raw


def load_csv(path: str | Path, *, columns: Iterable[str] | None = None) -> dict[str, np.ndarray]:
    """Load bars from a CSV file (timestamp column auto-detected)."""
    raw = _read_table(path, format="csv", columns=columns)
    return to_frame(raw)


def load_parquet(path: str | Path, *, columns: Iterable[str] | None = None) -> dict[str, np.ndarray]:
    """Load bars from a Parquet file (optionally only the given columns)."""
    raw = _read_table(path, format="parquet", columns=columns)
    return to_frame(raw)


def load_arrow_chunks(
    path: str | Path,
    *,
    format: str | None = None,
    columns: Iterable[str] | None = None,
) -> list[dict[str, np.ndarray]]:
    """Load Arrow IPC/Feather/Parquet columns as zero-copy per-batch chunks.

    Unlike :func:`load_parquet` (which returns one contiguous NumPy column per
    field and therefore must concatenate multi-batch Arrow files), this keeps
    each Arrow record batch as a separate zero-copy NumPy view. Returns a list
    of chunk frames (one dict per chunk) aligned across columns; arrays do not
    own their data and stay alive through the Rust table owner.
    """
    p = Path(path)
    fmt = (format or p.suffix.lstrip(".")).lower()
    if fmt not in ("parquet", "pq", "arrow", "feather", "ipc"):
        raise ValueError(f"unsupported chunked Arrow format: {fmt!r}")
    if not _use_rust_io() or not hasattr(_rust, "io_table_to_chunks"):
        raise RuntimeError("Rust chunked Arrow reader unavailable")
    raw = _rust.io_table_to_chunks(str(p), fmt, columns=None if columns is None else list(columns))
    if not raw:
        return []
    names = list(raw.keys())
    counts = {len(raw[k]) for k in names}
    if len(counts) != 1:
        raise ValueError("Arrow chunk columns have inconsistent chunk counts")
    n_chunks = counts.pop()
    frames: list[dict[str, np.ndarray]] = []
    for k in range(n_chunks):
        frame: dict[str, np.ndarray] = {}
        for name in names:
            arr = raw[name][k]
            key = "ts_event" if name.lower() in _TS_NAMES else name
            frame[key] = arr if key == "ts_event" else np.asarray(arr, dtype=np.float64)
        frames.append(frame)
    return frames


def _parse_timeframe_ns(timeframe: Any) -> int:
    if isinstance(timeframe, (int, np.integer)):
        tf = int(timeframe)
        if tf <= 0:
            raise ValueError("timeframe must be positive")
        return tf
    text = str(timeframe).strip().lower()
    if not text:
        raise ValueError("timeframe must be non-empty")
    mult = {"s": 1_000_000_000, "m": 60_000_000_000, "h": 3_600_000_000_000}
    unit = text[-1]
    if unit not in mult:
        raise ValueError(f"unsupported timeframe {timeframe!r} (use e.g. '1s', '5s', '1m')")
    body = text[:-1]
    try:
        value = int(body)
    except ValueError as exc:
        raise ValueError(f"invalid timeframe {timeframe!r}") from exc
    if value <= 0:
        raise ValueError("timeframe must be positive")
    return value * mult[unit]


def load_scid(
    path: str | Path,
    *,
    timeframe: str | int = "1s",
    start: int = 0,
    limit: int | None = None,
    columns: Iterable[str] | None = None,
) -> dict[str, np.ndarray]:
    """Load a Sierra Chart `.scid` file natively via the Rust core into bars.

    Aggregation matches the existing golden harness: per-timeframe bucket
    OHLC (open is the first record's open with fallback to close, raw
    high/low extended by high=max and low=min updates, close is the last
    record), summed volume/buy_vol/sell_vol/num_trades/delta and
    ``flow = delta / max(volume, 1)`` when volume > 0. ``start``/``limit``
    slice raw records (not bars). ``ts_event`` is the first record timestamp
    in each bucket.
    """
    tf_ns = _parse_timeframe_ns(timeframe)
    raw = _rust.scid_to_arrays(str(Path(path)), tf_ns, int(start), limit, columns=columns)
    return to_frame(raw)


def load_scid_ticks(
    path: str | Path,
    *,
    start: int = 0,
    limit: int | None = None,
    columns: Iterable[str] | None = None,
) -> dict[str, np.ndarray]:
    """Load raw Sierra Chart `.scid` records as a tick-event table.

    One row per raw record with ``ts_event`` (int64 ns), ``open``, ``high``,
    ``low``, ``close``, ``num_trades``, ``volume``, ``bid_vol``, ``ask_vol``,
    signed ``delta = ask_vol - bid_vol`` and ``flow = delta / max(volume, 1)``
    when volume > 0. ``open`` falls back to ``close`` when the raw open is
    non-positive (matching the bar loader). ``start``/``limit`` slice raw
    records; malformed/truncated files, invalid closes and non-monotonic
    timestamps fail closed.
    """
    raw = _rust.scid_ticks_to_arrays(
        str(Path(path)), int(start), limit, columns=columns,
    )
    out = _normalize_columns(raw)
    if "ts_event" not in out:
        raise ValueError("Rust scid tick loader returned no timestamps")
    return out


def load_scid_continuous(
    paths: Iterable[str | Path],
    roll_dates: Iterable[Any],
    *,
    timeframe: str | int = "1s",
    roll_hour: int = 17,
    adjust: str = "ratio",
    roll_ref: str = "open",
) -> dict[str, np.ndarray]:
    """Load ordered `.scid` contracts and return a stitched continuous frame."""
    from .continuous import load_scid_continuous as _impl

    return _impl(
        list(paths), list(roll_dates), timeframe=timeframe, roll_hour=roll_hour,
        adjust=adjust, roll_ref=roll_ref,
    )


def load_depth(
    path: str | Path,
    *,
    levels: int = 10,
    timeframe: str | int | None = None,
    price_multiplier: float = 1.0,
    start: int = 0,
    limit: int | None = None,
) -> dict[str, np.ndarray]:
    """Load a Sierra Chart `.depth` file natively into L2 snapshot arrays.

    Returns ``{"bid_px", "bid_sz", "ask_px", "ask_sz", "timestamps"}`` with
    shapes ``(n_snapshots, levels)`` (and ``(n_snapshots,)``) usable directly
    with ``kolibribt.simulate_l2`` / ``l2_features``. Replays real
    clear/add/modify/delete commands; malformed/truncated files or invalid
    prices/timestamps fail closed. ``timeframe=None`` emits one snapshot per
    timestamp group; a timeframe emits the last valid book snapshot per bucket
    with bucket-start ``timestamps``. Missing lower levels are 0.0.
    """
    levels_i = int(levels)
    if levels_i <= 0:
        raise ValueError("levels must be positive")
    tf_ns = 0 if timeframe is None else _parse_timeframe_ns(timeframe)
    raw = _rust.depth_to_arrays(
        str(Path(path)), float(price_multiplier), levels_i, tf_ns,
        int(start), limit,
    )
    if "ts_event" not in raw:
        raise ValueError("Rust depth loader returned no timestamps")

    def stack(prefix: str, suffix: str) -> np.ndarray:
        cols = []
        for l in range(levels_i):
            name = f"{prefix}_{l}" if suffix is None else f"{prefix}_{l}_{suffix}"
            if name not in raw:
                raise ValueError(f"Rust depth loader missing column {name!r}")
            cols.append(np.asarray(raw[name], dtype=np.float64))
        n = len(cols[0]) if cols else 0
        if n == 0:
            return np.empty((0, levels_i), dtype=np.float64)
        return np.ascontiguousarray(np.column_stack(cols))

    return {
        "bid_px": stack("bid_px", None),
        "bid_sz": stack("bid_sz", None),
        "ask_px": stack("ask_px", None),
        "ask_sz": stack("ask_sz", None),
        "timestamps": np.ascontiguousarray(raw["ts_event"], dtype=np.int64),
    }


def trading_day_arrays(
    ts_event: Any,
    *,
    tz: str = "America/Chicago",
    roll_hour: int = 17,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CME-style trading day grouping from epoch-ns timestamps.

    Returns ``(day_ids, day_end_idx, day_labels)`` where ``day_ids`` is an
    int64 per-bar trading-day number (0-based), ``day_end_idx`` the inclusive
    last bar index of each day and ``day_labels`` ISO date strings
    (``YYYY-MM-DD``).
    """
    ts = np.asarray(ts_event, dtype=np.int64).reshape(-1)
    if len(ts) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), []
    if tz == "America/Chicago" and (ts.min() >= 0):
        fast = _rust.trading_day_chicago(ts, int(roll_hour)) if hasattr(_rust, "trading_day_chicago") else None
        if fast is not None:
            day_ids, day_end, day_nums = fast
            from datetime import date, timedelta
            base = date(1970, 1, 1)
            labels = [str(base + timedelta(days=int(d))) for d in day_nums]
            return day_ids, day_end, labels
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pandas is required for timestamp-based trading days") from exc
    dt = pd.to_datetime(ts, unit="ns", utc=True).tz_convert(tz)
    shifted = (dt - pd.Timedelta(hours=int(roll_hour))).tz_localize(None).normalize()
    codes, uniques = pd.factorize(shifted)
    day_ids = codes.astype(np.int64)
    labels = [str((pd.Timestamp(u) + pd.Timedelta(hours=int(roll_hour))).date()) for u in uniques]
    # ISO date of the session day itself (after roll shift it is already that day)
    labels = [str(pd.Timestamp(u).date()) for u in uniques]
    n_days = len(uniques)
    day_end = np.empty(n_days, dtype=np.int64)
    # last index per day in order
    change = np.flatnonzero(np.diff(day_ids) != 0)
    day_end[:-1] = change
    day_end[-1] = len(day_ids) - 1
    return day_ids, day_end, labels


def day_end_from_day_ids(day_ids: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(day_end_idx, day_labels)`` from per-bar day ids/labels."""
    ids = np.asarray(day_ids).reshape(-1)
    if len(ids) == 0:
        return np.zeros(0, dtype=np.int64), []
    change = np.flatnonzero(ids[1:] != ids[:-1])
    day_end = np.concatenate((change, [len(ids) - 1])).astype(np.int64)
    labels = []
    for idx in day_end:
        v = ids[idx]
        try:
            labels.append(str(np.datetime64(v, "D")) if isinstance(v, (np.datetime64,)) else str(v))
        except Exception:  # pragma: no cover
            labels.append(str(v))
    return day_end, labels
