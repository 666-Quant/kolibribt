"""Continuous futures contract stitching and roll back-adjustment.

Build one continuous OHLCV frame from ordered per-contract frames sliced by
explicit CME trading-day roll dates. Supports ratio, difference (Panama-style
back-adjustment) and unadjusted concatenation. Stitching is deterministic and
only adjusts price columns; derived features must be recomputed on the stitched
frame.
"""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import io as _io

__all__ = ["stitch_contracts", "load_scid_continuous"]


def _roll_label(value: Any) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("roll_dates contains an empty date")
        try:
            return date.fromisoformat(text[:10]).isoformat()
        except ValueError as exc:
            raise ValueError(f"invalid roll date {value!r} (use YYYY-MM-DD)") from exc
    if isinstance(value, (int, np.integer)):
        # int64 ns timestamp -> CME trading day label (roll hour 17 Chicago)
        ts = np.array([int(value)], dtype=np.int64)
        _, _, labels = _io.trading_day_arrays(ts, roll_hour=17)
        return labels[0]
    raise TypeError(f"unsupported roll date type: {type(value).__name__}")


def _bar_labels(frame: Mapping[str, np.ndarray], roll_hour: int) -> np.ndarray:
    ts = np.asarray(frame["ts_event"], dtype=np.int64).reshape(-1)
    day_ids, _, labels = _io.trading_day_arrays(ts, roll_hour=roll_hour)
    lab_arr = np.asarray(labels, dtype=object)
    return lab_arr[day_ids]


def stitch_contracts(
    frames: Sequence[Mapping[str, Any]],
    roll_dates: Sequence[Any],
    *,
    roll_hour: int = 17,
    adjust: str = "ratio",
    roll_ref: str = "open",
    price_columns: Iterable[str] = ("open", "high", "low", "close"),
) -> dict[str, np.ndarray]:
    """Stitch ordered contract frames into a continuous back-adjusted frame.

    Parameters
    ----------
    frames:
        Ordered (oldest to newest) frames / dicts of equal numeric columns with
        int64 ``ts_event`` (epoch ns). Every frame must contain the required
        OHLC columns.
    roll_dates:
        ``len(frames) - 1`` CME trading-day roll boundaries (ISO ``YYYY-MM-DD``
        strings, dates, or epoch-ns timestamps). Contract ``i`` keeps bars whose
        CME trading-day label is ``>= roll_dates[i-1]`` and
        ``< roll_dates[i]`` (inclusive start, exclusive end); the newest
        contract runs to its last bar. Days must be strictly increasing.
    adjust:
        ``"ratio"`` multiplies earlier contracts by ``new_ref/old_ref``,
        ``"difference"`` adds ``new_ref-old_ref``, ``"none"`` concatenates
        unadjusted prices. Reference prices are the previous contract's last
        ``close`` and the next contract's first ``roll_ref`` (``"open"`` or
        ``"close"``) bar.
    """

    frames_n = list(frames)
    if not frames_n:
        raise ValueError("at least one contract frame is required")
    if adjust not in ("ratio", "difference", "none"):
        raise ValueError("adjust must be 'ratio', 'difference' or 'none'")
    if roll_ref not in ("open", "close"):
        raise ValueError("roll_ref must be 'open' or 'close'")
    if len(frames_n) == 1:
        if len(roll_dates) not in (0,):
            raise ValueError("roll_dates must be empty for a single contract frame")
        fr = _io.to_frame(frames_n[0])
        ts = fr["ts_event"]
        if len(ts) > 1 and np.any(np.diff(ts) <= 0):
            raise ValueError("contract frame timestamps must be strictly increasing")
        return fr
    if len(roll_dates) != len(frames_n) - 1:
        raise ValueError(
            f"roll_dates length {len(roll_dates)} != contracts-1 {len(frames_n)-1}"
        )
    rolls = [_roll_label(v) for v in roll_dates]
    if any(rolls[i] >= rolls[i + 1] for i in range(len(rolls) - 1)):
        raise ValueError("roll_dates must be strictly increasing")

    norm_frames = [_io.to_frame(fr) for fr in frames_n]
    keys = list(norm_frames[0].keys())
    for i, fr in enumerate(norm_frames[1:], start=1):
        if set(fr.keys()) != set(keys):
            raise ValueError(f"contract frame {i} columns do not match frame 0")
    for key in ("open", "high", "low", "close"):
        if key not in keys:
            raise ValueError(f"contract frame missing OHLC column {key!r}")
    price_cols = [c for c in price_columns if c in keys]
    if not price_cols:
        raise ValueError("no price_columns present in frames")

    segments: list[dict[str, np.ndarray]] = []
    for i, (fr, lab) in enumerate(zip(norm_frames, [_bar_labels(f, roll_hour) for f in norm_frames])):
        lo = rolls[i - 1] if i > 0 else None
        hi = rolls[i] if i < len(rolls) else None
        mask = np.ones(len(lab), dtype=bool)
        if lo is not None:
            mask &= lab >= lo
        if hi is not None:
            mask &= lab < hi
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            raise ValueError(
                f"contract frame {i} has no bars in its active range "
                f"[{lo or '-inf'}, {hi or '+inf'})"
            )
        for k in keys:
            arr = fr[k]
            if len(arr) != len(lab):
                raise ValueError(f"column {k!r} length mismatch in contract frame {i}")
        seg = {k: fr[k][idx] for k in keys}
        seg_ts = seg["ts_event"]
        if len(seg_ts) > 1 and np.any(np.diff(seg_ts) <= 0):
            raise ValueError(f"contract frame {i} timestamps must be strictly increasing")
        segments.append(seg)

    # Strictly increasing timestamps across the stitched segments.
    for i in range(len(segments) - 1):
        last_ts = int(segments[i]["ts_event"][-1])
        next_ts = int(segments[i + 1]["ts_event"][0])
        if next_ts <= last_ts:
            raise ValueError(
                f"contract frames {i} and {i+1} overlap or are out of order "
                f"({last_ts} >= {next_ts})"
            )

    if adjust != "none":
        n_seg = len(segments)
        offsets = [0.0] * n_seg
        ratios = [1.0] * n_seg
        for i in range(n_seg - 2, -1, -1):
            old_ref = float(segments[i]["close"][-1])
            new_ref = float(segments[i + 1][roll_ref][0])
            if not (np.isfinite(old_ref) and old_ref > 0.0):
                raise ValueError(f"invalid roll reference close in contract {i}")
            if not (np.isfinite(new_ref) and new_ref > 0.0):
                raise ValueError(f"invalid roll reference {roll_ref} in contract {i+1}")
            if adjust == "ratio":
                ratios[i] = ratios[i + 1] * (new_ref / old_ref)
            else:
                offsets[i] = offsets[i + 1] + (new_ref - old_ref)
        for i in range(n_seg):
            if adjust == "ratio" and ratios[i] != 1.0:
                for c in price_cols:
                    segments[i][c] = segments[i][c] * ratios[i]
            elif adjust == "difference" and offsets[i] != 0.0:
                for c in price_cols:
                    segments[i][c] = segments[i][c] + offsets[i]

    out: dict[str, np.ndarray] = {}
    for k in keys:
        if k == "ts_event":
            out[k] = np.ascontiguousarray(np.concatenate([s[k] for s in segments]), dtype=np.int64)
        else:
            out[k] = np.ascontiguousarray(np.concatenate([s[k] for s in segments]), dtype=np.float64)
    return _io.to_frame(out)


def load_scid_continuous(
    paths: Sequence[str | Path],
    roll_dates: Sequence[Any],
    *,
    timeframe: str | int = "1s",
    roll_hour: int = 17,
    adjust: str = "ratio",
    roll_ref: str = "open",
) -> dict[str, np.ndarray]:
    """Load multiple Sierra `.scid` contracts and stitch them continuously."""
    if len(paths) == 0:
        raise ValueError("at least one .scid path is required")
    frames = [_io.load_scid(p, timeframe=timeframe) for p in paths]
    return stitch_contracts(
        frames, roll_dates, roll_hour=roll_hour, adjust=adjust, roll_ref=roll_ref,
    )
