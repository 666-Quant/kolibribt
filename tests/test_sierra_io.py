"""Native Sierra .scid and .depth loaders (synthetic parser fixtures)."""
from __future__ import annotations

import struct
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import kolibribt as kbt
from kolibribt import io as kio
from kolibribt import _rust

SC_OFFSET = 25_569 * 86_400 * 1_000_000


def _write_scid(path: Path, rows):
    header = bytearray(56)
    header[0:4] = b"SCID"
    struct.pack_into("<III", header, 4, 56, 40, 1)
    data = bytearray(header)
    for ts_us, o, h, l, c, nt, vol, bid_vol, ask_vol in rows:
        data.extend(struct.pack("<q4f4I", ts_us, o, h, l, c, nt, vol, bid_vol, ask_vol))
    path.write_bytes(bytes(data))


def test_native_scid_loader_matches_python_reference(tmp_path):
    rows = [
        (SC_OFFSET + 1_700_000_000_000_000, 100.0, 101.0, 99.5, 100.5, 1, 10, 4, 6),
        (SC_OFFSET + 1_700_000_000_200_000, 100.5, 101.5, 100.0, 101.0, 2, 20, 5, 15),
        (SC_OFFSET + 1_700_000_001_000_000, 101.0, 102.0, 100.5, 101.5, 3, 30, 10, 20),
    ]
    p = tmp_path / "sample.scid"
    _write_scid(p, rows)
    assert _rust.scid_to_arrays(str(p), 1_000_000_000)["close"].tolist() == [101.0, 101.5]
    frame = kio.load_scid(p)
    assert len(frame["close"]) == 2
    assert frame["ts_event"].dtype == np.int64
    np.testing.assert_allclose(frame["open"], [100.0, 101.0])
    np.testing.assert_allclose(frame["high"], [101.5, 102.0])
    np.testing.assert_allclose(frame["low"], [99.5, 100.5])
    np.testing.assert_allclose(frame["close"], [101.0, 101.5])
    np.testing.assert_allclose(frame["volume"], [30.0, 30.0])
    np.testing.assert_allclose(frame["buy_vol"], [21.0, 20.0])
    np.testing.assert_allclose(frame["sell_vol"], [9.0, 10.0])
    assert float(frame["num_trades"][0]) == 3.0
    np.testing.assert_allclose(frame["flow"], [12.0 / 30.0, 10.0 / 30.0])
    # 5s aggregation combines all records and start/limit slice raw records.
    f5 = kio.load_scid(p, timeframe="5s")
    assert len(f5["close"]) == 1 and f5["volume"][0] == 60.0
    limited = kio.load_scid(p, limit=2)
    assert len(limited["close"]) == 1 and limited["close"][0] == 101.0
    proj = _rust.scid_to_arrays(str(p), 1_000_000_000, columns=["ts_event", "close"])
    assert set(proj) == {"ts_event", "close"}
    # Integration with Strategy + trading_day_arrays
    res = (kbt.Strategy.create("scid").long_entry("flow > 0.3").long_exit("flow < 0.0")
           .short_entry("flow < -0.3").short_exit("flow > 0.0").run(frame))
    assert res.n_trades >= 0
    day_ids, day_end, labels = kio.trading_day_arrays(frame["ts_event"])
    assert len(labels) == len(day_end)
    # raw tick-event table keeps every record and exposes signed flow fields
    ticks = kio.load_scid_ticks(p)
    assert len(ticks["close"]) == 3
    assert ticks["ts_event"].dtype == np.int64
    np.testing.assert_allclose(ticks["open"], [100.0, 100.5, 101.0])
    np.testing.assert_allclose(ticks["high"], [101.0, 101.5, 102.0])
    np.testing.assert_allclose(ticks["low"], [99.5, 100.0, 100.5])
    np.testing.assert_allclose(ticks["close"], [100.5, 101.0, 101.5])
    np.testing.assert_allclose(ticks["num_trades"], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(ticks["volume"], [10.0, 20.0, 30.0])
    np.testing.assert_allclose(ticks["bid_vol"], [4.0, 5.0, 10.0])
    np.testing.assert_allclose(ticks["ask_vol"], [6.0, 15.0, 20.0])
    np.testing.assert_allclose(ticks["delta"], [2.0, 10.0, 10.0])
    np.testing.assert_allclose(ticks["flow"], [0.2, 0.5, 10.0 / 30.0])
    tick_slice = kio.load_scid_ticks(p, start=1, limit=1, columns=["ts_event", "delta"])
    assert set(tick_slice) == {"ts_event", "delta"}
    np.testing.assert_allclose(tick_slice["delta"], [10.0])
    # malformed files fail closed
    bad = tmp_path / "bad.scid"
    bad.write_bytes(b"not-a-scid")
    with pytest.raises(ValueError):
        kio.load_scid(bad)
    with pytest.raises(ValueError):
        kio.load_scid_ticks(bad)


def _depth_record(ts_us, cmd, price=0.0, qty=0):
    return struct.pack("<qBBHfII", ts_us, cmd, 0, 0, price, qty, 0)


def _write_depth(path: Path, records):
    out = bytearray(64)
    for rec in records:
        out.extend(_depth_record(*rec))
    path.write_bytes(bytes(out))


def test_native_depth_loader_and_l2_integration(tmp_path):
    base = SC_OFFSET + 1_700_000_000_000_000
    recs = [
        (base, 1, 0.0, 0),
        (base, 2, 100.0, 5),
        (base, 2, 99.5, 7),
        (base, 3, 100.5, 4),
        (base, 3, 101.0, 9),
        (base + 500_000, 4, 99.5, 11),
        (base + 500_000, 7, 101.0, 0),
        (base + 500_000, 2, 100.0, 6),
        (base + 1_000_000, 2, 100.25, 2),
    ]
    p = tmp_path / "sample.depth"
    _write_depth(p, recs)
    d = kio.load_depth(p, levels=2)
    assert d["bid_px"].shape == (3, 2)
    assert d["timestamps"].dtype == np.int64
    np.testing.assert_allclose(d["bid_px"][0], [100.0, 99.5])
    np.testing.assert_allclose(d["bid_sz"][0], [5.0, 7.0])
    np.testing.assert_allclose(d["ask_px"][0], [100.5, 101.0])
    np.testing.assert_allclose(d["bid_px"][1], [100.0, 99.5])
    np.testing.assert_allclose(d["bid_sz"][1], [6.0, 11.0])
    np.testing.assert_allclose(d["ask_px"][1], [100.5, 0.0])
    np.testing.assert_allclose(d["bid_px"][2], [100.25, 100.0])
    # native load_l2 dispatch and l2_features integration
    d2 = kbt.load_l2(p, levels=2)
    np.testing.assert_allclose(d2["ask_sz"], d["ask_sz"])
    feats = kbt.l2_features(d["bid_px"], d["bid_sz"], d["ask_px"], d["ask_sz"], tick_size=0.25)
    assert len(feats["mid"]) == 3 and np.isfinite(feats["obi"]).all()
    n = len(d["timestamps"])
    le = np.zeros(n, bool); le[0] = True
    lx = np.zeros(n, bool); lx[1] = True
    sim = kbt.simulate_l2(
        d["bid_px"], d["bid_sz"], d["ask_px"], d["ask_sz"],
        le, lx, np.zeros(n, bool), np.zeros(n, bool),
        timestamps=d["timestamps"], tick_size=0.25, contracts=1.0,
        fee_per_side_usd=0.0, init_cash=10_000.0,
    )
    assert sim.n_trades == 1
    # bucket mode keeps last book state per timeframe bucket
    db = kio.load_depth(p, levels=2, timeframe="1s")
    assert len(db["timestamps"]) == 2
    np.testing.assert_allclose(db["bid_px"][0], [100.0, 99.5])
    np.testing.assert_allclose(db["bid_px"][1], [100.25, 100.0])
    # price multiplier scales prices
    dm = kio.load_depth(p, levels=1, price_multiplier=0.01)
    np.testing.assert_allclose(dm["bid_px"][0], [1.0])
    # malformed/truncated fail closed
    bad = tmp_path / "bad.depth"
    bad.write_bytes(bytes(64) + b"\x00" * 10)
    with pytest.raises(ValueError):
        kio.load_depth(bad)
