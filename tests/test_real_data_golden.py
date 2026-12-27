"""Golden regression on a real Sierra Chart `.scid` file.

The real data file is intentionally not committed (CME redistribution /
size). Set ``KOLIBRIBT_REAL_SCID`` to a local `.scid` matching the committed
golden metadata to run locally; otherwise the test skips with a clear message.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from real_data_golden import run_real_golden, scid_meta  # noqa: E402

GOLDEN_PATH = Path(__file__).with_name("real_data_golden.json")


def test_real_scid_golden():
    if not GOLDEN_PATH.exists():
        pytest.skip("real-data golden manifest missing")
    env_path = os.environ.get("KOLIBRIBT_REAL_SCID")
    if not env_path:
        pytest.skip("set KOLIBRIBT_REAL_SCID=/path/to/real.scid to run the real-data golden test")
    p = Path(env_path)
    if not p.exists():
        pytest.skip(f"KOLIBRIBT_REAL_SCID does not exist: {p}")
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    if p.name != golden["source_file"]:
        pytest.skip(f"real data file {p.name!r} does not match golden fixture {golden['source_file']!r}")
    meta = scid_meta(p, golden["records"])
    if meta["sha256"] != golden["record_sha256"]:
        pytest.skip("real SCID content hash does not match committed golden fixture")
    got = run_real_golden(p, max_records=int(golden["records"]))
    exp = golden["expected"]
    actual = got["expected"]
    for k in ("n_bars", "n_days", "first_day", "last_day", "n_trades",
              "max_drawdown_duration_bars", "equity_sha256", "pnls_sha256", "trades_sha256"):
        assert actual[k] == exp[k], k
    for k in ("final_equity", "sum_pnls", "max_drawdown_pct"):
        assert actual[k] == pytest.approx(exp[k], rel=0, abs=1e-12), k
    # Native Rust .scid loader must reproduce the same real-data golden result.
    import hashlib
    import kolibribt as kbt
    from real_data_golden import build_strategy
    native_frame = kbt.io.load_scid(p, start=0, limit=int(golden["records"]))
    native_res = build_strategy().run(native_frame)
    assert len(native_frame["close"]) == exp["n_bars"]
    assert len(native_res.day_labels or []) == exp["n_days"]
    assert native_res.n_trades == exp["n_trades"]
    assert native_res.day_eq[-1] == pytest.approx(exp["final_equity"], rel=0, abs=1e-12)
    assert native_res.max_drawdown_pct == pytest.approx(exp["max_drawdown_pct"], rel=0, abs=1e-12)
    assert native_res.max_drawdown_duration_bars == exp["max_drawdown_duration_bars"]
    eq_sha = hashlib.sha256(np.ascontiguousarray(native_res.day_eq, dtype="<f8").tobytes()).hexdigest()
    pnl_sha = hashlib.sha256(np.ascontiguousarray(native_res.pnls, dtype="<f8").tobytes()).hexdigest()
    assert eq_sha == exp["equity_sha256"]
    assert pnl_sha == exp["pnls_sha256"]
