"""Optional real CME Globex validation (native `.depth` + options surface).

Skipped unless ``KOLIBRIBT_REAL_CME_DEPTH`` and ``KOLIBRIBT_REAL_CME_OPTIONS``
point to the real data snapshots described in ``tests/real_data_cme.json``
(``KOLIBRIBT_REAL_CME_BARS`` optionally adds the 1s bars parquet). See
``benchmarks/cme_real_data.py`` and ``docs/real_data_validation.md``.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import cme_real_data as cme  # noqa: E402


def _expected():
    return json.loads((ROOT / "tests" / "real_data_cme.json").read_text(encoding="utf-8"))


def test_real_cme_l2_validation_when_env_set():
    depth = os.environ.get("KOLIBRIBT_REAL_CME_DEPTH")
    if not depth:
        pytest.skip("KOLIBRIBT_REAL_CME_DEPTH not set (optional real CME L2 test)")
    bars = os.environ.get("KOLIBRIBT_REAL_CME_BARS")
    bars_path = Path(bars) if bars else Path(depth).with_name("__no_bars__.parquet")
    got = cme.run_l2(Path(depth), bars_path, price_multiplier=0.01)
    exp = _expected()["l2"]
    assert got["source"]["depth_records"] == exp["source"]["depth_records"]
    if bars:
        assert got["source"]["depth_sha256"] == exp["source"]["depth_sha256"]
        assert got["source"]["bars_sha256"] == exp["source"]["bars_sha256"]
    ge, ee = got["expected"], exp["expected"]
    assert ge["snapshots"] == ee["snapshots"]
    assert ge["first_ts"] == ee["first_ts"] and ge["last_ts"] == ee["last_ts"]
    for key in ("first_bid", "first_ask", "last_bid", "last_ask", "max_top_spread", "final_equity", "max_drawdown_pct"):
        assert ge[key] == pytest.approx(ee[key], rel=1e-12, abs=1e-9), key
    assert ge["features_all_finite"] is True
    assert ge["trades"] == ee["trades"]


def test_real_cme_options_validation_when_env_set():
    options = os.environ.get("KOLIBRIBT_REAL_CME_OPTIONS")
    if not options:
        pytest.skip("KOLIBRIBT_REAL_CME_OPTIONS not set (optional real CME options test)")
    got = cme.run_options(Path(options))
    exp = _expected()["options"]
    assert got["source"]["quote_rows"] == exp["source"]["quote_rows"]
    assert got["source"]["contracts"] == exp["source"]["contracts"]
    assert got["source"]["options_sha256"] == exp["source"]["options_sha256"]
    ge, ee = got["expected"], exp["expected"]
    assert ge["chain_len"] == ee["chain_len"]
    assert ge["chain_iv_min"] == pytest.approx(ee["chain_iv_min"], abs=1e-6)
    assert ge["chain_iv_max"] == pytest.approx(ee["chain_iv_max"], abs=1e-6)
    assert ge["surface_times"] == pytest.approx(ee["surface_times"], abs=1e-12)
    assert ge["surface_iv_at_ref"] == pytest.approx(ee["surface_iv_at_ref"], abs=1e-6)
    assert ge["smile_iv_at_atm"] == pytest.approx(ee["smile_iv_at_atm"], abs=1e-6)
    for sym, er in ee["contracts"].items():
        gr = ge["contracts"][sym]
        assert gr["ts_ns"] == er["ts_ns"]
        assert gr["implied_vol"] == pytest.approx(er["implied_vol"], abs=1e-6)
        assert gr["model_price"] == pytest.approx(gr["mid"], abs=1e-4)
        assert gr["model_price"] == pytest.approx(er["model_price"], abs=1e-4)
        assert gr["delta"] == pytest.approx(er["delta"], abs=1e-6)
        assert gr["gamma"] == pytest.approx(er["gamma"], abs=1e-9)
        assert gr["vega"] == pytest.approx(er["vega"], abs=1e-3)
        assert 0.05 < gr["implied_vol"] < 1.0 and math.isfinite(gr["implied_vol"])
