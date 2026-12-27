"""Real Sierra `.scid` golden-fixture runner for KolibriBT.

Extracts a deterministic 1-second OHLC/orderflow bar frame from a real
Sierra Chart `.scid` file and runs a fixed Strategy. Used by
``tests/test_real_data_golden.py`` and to regenerate the committed golden
snapshot:

    python benchmarks/real_data_golden.py --scid /path/FILE.scid --records 3000 \
        --out tests/real_data_golden.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import kolibribt as kbt  # noqa: E402

SCID_HEADER_LEN = 56
SCID_RECORD_LEN = 40
# Sierra Chart microseconds since 1899-12-30 -> Unix microseconds.
SIERRA_EPOCH_OFFSET_US = 25569 * 86400 * 1_000_000


def scid_meta(path: str | Path, max_records: int | None = None) -> dict[str, Any]:
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) < SCID_HEADER_LEN:
        raise ValueError("not a valid SCID file (too small)")
    sig, hsize, rsize, version = struct.unpack_from("<4sIII", raw, 0)
    if sig != b"SCID":
        raise ValueError("not a SCID file (bad signature)")
    header_size = hsize if SCID_HEADER_LEN <= hsize <= 4096 else SCID_HEADER_LEN
    record_size = rsize if rsize in (0, SCID_RECORD_LEN) else rsize
    if record_size != SCID_RECORD_LEN:
        raise ValueError(f"unsupported SCID record size {record_size}")
    total = max(0, (len(raw) - header_size) // record_size)
    take = total if max_records is None else min(total, int(max_records))
    used_end = header_size + take * record_size
    return {
        "path": p,
        "header_size": header_size,
        "record_size": record_size,
        "version": int(version),
        "total_records": int(total),
        "take_records": int(take),
        "sha256": hashlib.sha256(raw[:used_end]).hexdigest(),
    }


def scid_to_frame(path: str | Path, max_records: int = 3000):
    """Aggregate the first ``max_records`` SCID records into 1-second bars."""
    meta = scid_meta(path, max_records)
    p = meta["path"]
    raw = p.read_bytes()
    hs, rs, take = meta["header_size"], meta["record_size"], meta["take_records"]
    bars: dict[int, list[float]] = {}
    for i in range(take):
        off = hs + i * rs
        ts_us, o, hi, lo, c, _nt, vol, bid_vol, ask_vol = struct.unpack_from("<q4f4I", raw, off)
        ts_ns = (int(ts_us) - SIERRA_EPOCH_OFFSET_US) * 1000
        sec = ts_ns // 1_000_000_000
        op = float(o) if o > 0.0 else float(c)
        b = bars.get(sec)
        signed = float(int(ask_vol) - int(bid_vol))
        if b is None:
            bars[sec] = [float(ts_ns), op, float(hi), float(lo), float(c), float(vol), signed]
        else:
            if ts_ns < b[0]:
                b[0] = float(ts_ns)
            if hi > b[2]:
                b[2] = float(hi)
            if lo < b[3]:
                b[3] = float(lo)
            b[4] = float(c)
            b[5] += float(vol)
            b[6] += signed
    if not bars:
        raise ValueError("SCID file produced no bars")
    secs = sorted(bars)
    arr = np.asarray([bars[s] for s in secs], dtype=np.float64)
    ts_ns = arr[:, 0].astype(np.int64)
    open_ = arr[:, 1]
    high = arr[:, 2]
    low = arr[:, 3]
    close = arr[:, 4]
    vol = arr[:, 5]
    flow = np.where(vol > 0.0, arr[:, 6] / np.maximum(vol, 1.0), 0.0)
    frame = {
        "open": open_, "high": high, "low": low, "close": close,
        "flow": flow, "ts_event": ts_ns,
    }
    return frame, meta


def build_strategy() -> kbt.Strategy:
    return (
        kbt.Strategy.create("real_scid")
        .long_entry("flow > 0.5").short_entry("flow < -0.5")
        .long_exit("flow < 0.0").short_exit("flow > 0.0")
        .stop_loss(ticks=4, tick_size=0.1)
        .take_profit(ticks=8, tick_size=0.1)
        .fees(frac=0.00005)
        .slippage(frac=0.00002)
    )


def _arr_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()


def run_real_golden(path: str | Path, max_records: int = 3000) -> dict[str, Any]:
    frame, meta = scid_to_frame(path, max_records=max_records)
    res = build_strategy().run(frame)
    pnls = np.ascontiguousarray(res.pnls, dtype="<f8")
    eq = np.ascontiguousarray(res.day_eq, dtype="<f8")
    # include trade indices/side/reason in the trade-log hash
    ta = res.trade_arrays or {}
    trade_parts = []
    for k in ("entry_idx", "exit_idx", "entry_price", "exit_price", "side", "reason"):
        if k in ta:
            trade_parts.append(np.ascontiguousarray(ta[k]).tobytes())
    trade_hash = hashlib.sha256(b"".join(trade_parts)).hexdigest() if trade_parts else None
    return {
        "source_file": meta["path"].name,
        "source_format": "sierra_scid",
        "records": int(meta["take_records"]),
        "record_sha256": meta["sha256"],
        "strategy": {
            "long_entry": "flow > 0.5", "short_entry": "flow < -0.5",
            "long_exit": "flow < 0.0", "short_exit": "flow > 0.0",
            "stop_ticks": 4, "tick_size": 0.1, "target_ticks": 8,
            "fee_frac": 0.00005, "slip_frac": 0.00002,
        },
        "expected": {
            "n_bars": int(len(frame["close"])),
            "n_days": int(len(res.day_labels or [])),
            "first_day": (res.day_labels or [None])[0],
            "last_day": (res.day_labels or [None])[-1],
            "n_trades": int(res.n_trades),
            "final_equity": float(eq[-1]) if len(eq) else None,
            "sum_pnls": float(np.sum(pnls)) if len(pnls) else 0.0,
            "max_drawdown_pct": float(res.max_drawdown_pct),
            "max_drawdown_duration_bars": int(res.max_drawdown_duration_bars),
            "equity_sha256": _arr_sha(eq),
            "pnls_sha256": _arr_sha(pnls),
            "trades_sha256": trade_hash,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scid", required=True)
    ap.add_argument("--records", type=int, default=3000)
    ap.add_argument("--out")
    args = ap.parse_args()
    golden = run_real_golden(args.scid, max_records=args.records)
    txt = json.dumps(golden, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(txt, encoding="utf-8")
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
