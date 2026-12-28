from __future__ import annotations

import struct
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import kolibribt as kbt  # noqa: E402

SC_OFFSET = 25_569 * 86_400 * 1_000_000


def _ts(day: int) -> int:
    # 23:00 UTC = 17:00 Chicago (CME session roll); label equals the UTC date.
    return int(datetime(2026, 1, day, 23, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)


def _contract(days, closes, opens=None):
    c = np.asarray(closes, dtype=np.float64)
    o = c.copy() if opens is None else np.asarray(opens, dtype=np.float64)
    return {
        "ts_event": np.asarray([_ts(d) for d in days], dtype=np.int64),
        "open": o,
        "high": np.maximum(o, c) + 1.0,
        "low": np.minimum(o, c) - 1.0,
        "close": c,
        "volume": np.full(len(c), 10.0),
    }


def test_stitch_contracts_ratio_and_difference():
    a = _contract([5, 6], [100.0, 102.0], [99.0, 100.0])
    b = _contract([7, 8], [112.0, 114.0], [110.0, 111.0])
    ratio = kbt.stitch_contracts([a, b], ["2026-01-07"], adjust="ratio")
    assert ratio["ts_event"].tolist() == [int(_ts(5)), int(_ts(6)), int(_ts(7)), int(_ts(8))]
    f = 110.0 / 102.0  # next contract first open / old last close
    np.testing.assert_allclose(ratio["open"], [99.0 * f, 100.0 * f, 110.0, 111.0])
    np.testing.assert_allclose(ratio["close"], [100.0 * f, 102.0 * f, 112.0, 114.0])
    np.testing.assert_allclose(ratio["high"][:2], [101.0 * f, 103.0 * f])
    np.testing.assert_allclose(ratio["volume"], [10.0] * 4)

    diff = kbt.stitch_contracts([a, b], ["2026-01-07"], adjust="difference", roll_ref="open")
    np.testing.assert_allclose(diff["close"], [108.0, 110.0, 112.0, 114.0])
    np.testing.assert_allclose(diff["open"], [107.0, 108.0, 110.0, 111.0])

    none = kbt.stitch_contracts([a, b], ["2026-01-07"], adjust="none")
    np.testing.assert_allclose(none["close"], [100.0, 102.0, 112.0, 114.0])


def test_stitch_contracts_three_legs_and_validation():
    a = _contract([5, 6], [100.0, 102.0])
    b = _contract([7, 8], [110.0, 112.0])
    c = _contract([9], [121.0])
    out = kbt.stitch_contracts(
        [a, b, c], ["2026-01-07", "2026-01-09"], adjust="ratio", roll_ref="close"
    )
    f2 = 121.0 / 112.0
    f1 = f2 * (110.0 / 102.0)
    np.testing.assert_allclose(
        out["close"], [100.0 * f1, 102.0 * f1, 110.0 * f2, 112.0 * f2, 121.0],
        rtol=0, atol=1e-10,
    )
    with pytest.raises(ValueError):
        kbt.stitch_contracts([a, b], [], adjust="ratio")
    with pytest.raises(ValueError):
        kbt.stitch_contracts([a, b], ["2026-01-07"], adjust="bad")
    with pytest.raises(ValueError):
        kbt.stitch_contracts([a, b], ["2026-01-05"], adjust="ratio")  # empty segment
    with pytest.raises(ValueError):
        kbt.stitch_contracts([a, b], ["2026-01-07", "2026-01-07"], adjust="ratio")
    with pytest.raises(ValueError):
        kbt.stitch_contracts([a], ["2026-01-07"], adjust="ratio")


def test_stitch_contracts_single_and_duplicate_timestamp_rejected():
    a = _contract([5, 6], [100.0, 102.0])
    single = kbt.stitch_contracts([a], [], adjust="ratio")
    np.testing.assert_allclose(single["close"], [100.0, 102.0])
    # Duplicate/non-monotonic timestamps inside a contract fail closed.
    bad = _contract([5, 5], [100.0, 102.0])
    with pytest.raises(ValueError):
        kbt.stitch_contracts([bad], [], adjust="ratio")
    # Different columns across frames fail closed.
    b = _contract([7, 8], [110.0, 112.0])
    b2 = dict(b)
    b2["extra"] = np.zeros(2)
    with pytest.raises(ValueError):
        kbt.stitch_contracts([a, b2], ["2026-01-07"], adjust="ratio")


def _write_scid(path: Path, rows):
    header = bytearray(56)
    header[0:4] = b"SCID"
    struct.pack_into("<III", header, 4, 56, 40, 1)
    data = bytearray(header)
    for ts_ns, o, h, l, c in rows:
        ts_us = ts_ns // 1000 + SC_OFFSET
        data.extend(struct.pack("<q4f4I", ts_us, o, h, l, c, 1, 10, 4, 6))
    path.write_bytes(bytes(data))


def test_load_scid_continuous(tmp_path):
    pa = tmp_path / "A.scid"
    pb = tmp_path / "B.scid"
    _write_scid(pa, [(_ts(5), 100.0, 101.0, 99.0, 100.0), (_ts(6), 100.0, 103.0, 99.5, 102.0)])
    _write_scid(pb, [(_ts(7), 110.0, 113.0, 109.0, 112.0)])
    out = kbt.io.load_scid_continuous([pa, pb], ["2026-01-07"], timeframe="1s", adjust="difference")
    np.testing.assert_allclose(out["close"], [108.0, 110.0, 112.0])
    np.testing.assert_allclose(out["open"], [108.0, 108.0, 110.0])
    assert out["ts_event"].dtype == np.int64
