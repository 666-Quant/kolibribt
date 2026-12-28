"""Real CME Globex data validation for KolibriBT.

Validates the native `.depth` L2 loader and the options/vol-surface module on
real CME Globex ESZ5 data obtained from the public Databento GLBX.MDP3 sample
(the CME DataMine market-depth sample files are listed on the CME Client
Systems Wiki, but cmegroup.com blocks scripted downloads from this host with
HTTP 403; see docs/real_data_validation.md for the source URLs).

Inputs (produced by the Leviathan CME validation builder):
  --depth   Sierra-style `.depth` file replayed from real ESZ5 MBP-10 snapshots
  --bars    real ESZ5 1s OHLCV parquet bars (used for the underlying context)
  --options JSON with real CME ESZ5 option quote snapshots

Writes a deterministic JSON snapshot to --out (or stdout):

    python benchmarks/cme_real_data.py \
        --depth /path/esz5_cme_l2.depth \
        --bars /path/esz5_1s.parquet \
        --options /path/options.json \
        --out tests/real_data_cme.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import kolibribt as kbt  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_l2(depth_path: Path, bars_path: Path, price_multiplier: float = 0.01) -> dict[str, Any]:
    d = kbt.io.load_depth(depth_path, levels=10, price_multiplier=price_multiplier)
    n = len(d["timestamps"])
    if n == 0:
        raise ValueError("CME depth file produced no snapshots")
    bpx, bsz, apx, asz = d["bid_px"], d["bid_sz"], d["ask_px"], d["ask_sz"]
    if np.any(~np.isfinite(bpx)) or np.any(~np.isfinite(apx)):
        raise ValueError("non-finite prices in L2 snapshots")
    if np.any(bpx[:, 0] <= 0.0) or np.any(apx[:, 0] <= 0.0):
        raise ValueError("empty top of book in L2 snapshots")
    feats = kbt.l2_features(bpx, bsz, apx, asz, tick_size=0.25)
    finite = all(bool(np.isfinite(v).all()) for v in feats.values())
    idx = np.arange(n, dtype=np.int64)
    le = (feats["obi"] > 0.0) & (idx % 50 == 0)
    se = (feats["obi"] < 0.0) & (idx % 50 == 25)
    lx = idx % 50 == 25
    sx = idx % 50 == 0
    sim = kbt.simulate_l2(
        bpx, bsz, apx, asz, le, lx, se, sx,
        timestamps=d["timestamps"], day_end=np.array([n - 1], dtype=np.int64),
        tick_size=0.25, contracts=1.0, stop_ticks=40, target_ticks=80,
        slippage_ticks=1, latency_events=2, fee_per_side_usd=2.5,
        multiplier=50.0, init_cash=100_000.0,
    )
    eq = np.asarray(sim.equity(pandas=False), dtype=np.float64)
    bars = kbt.io.load_parquet(bars_path) if bars_path.exists() else None
    out: dict[str, Any] = {
        "source": {
            "venue": "CME Globex ESZ5 (E-mini S&P 500 Dec 2025)",
            "raw_url": "https://hist.databento.com/v0/dataset/sample/download/glbx.mdp3/mbp-10?sample_type=futures",
            "depth_file": depth_path.name,
            "depth_sha256": _sha256(depth_path),
            "depth_bytes": int(depth_path.stat().st_size),
            "depth_records": int((depth_path.stat().st_size - 64) // 24),
            "price_multiplier": price_multiplier,
        },
        "expected": {
            "snapshots": int(n),
            "first_ts": int(d["timestamps"][0]),
            "last_ts": int(d["timestamps"][-1]),
            "first_bid": float(bpx[0, 0]),
            "first_ask": float(apx[0, 0]),
            "last_bid": float(bpx[-1, 0]),
            "last_ask": float(apx[-1, 0]),
            "max_top_spread": float(np.max(apx[:, 0] - bpx[:, 0])),
            "features_all_finite": finite,
            "trades": int(sim.n_trades),
            "final_equity": float(eq[-1]),
            "max_drawdown_pct": float(sim.max_drawdown_pct),
        },
    }
    if bars is not None:
        out["source"]["bars_sha256"] = _sha256(bars_path)
        out["expected_bars_context"] = {"n_bars": int(len(bars["close"]))}
    return out


def run_options(options_path: Path) -> dict[str, Any]:
    doc = json.loads(options_path.read_text(encoding="utf-8"))
    expiry_ns = None
    contracts: dict[str, dict[str, Any]] = {}
    for pos in doc["positions"]:
        c = pos["contract"]
        expiry_ns = int(c["expiry_ns"])
        contracts[c["symbol"]] = {
            "strike": float(c["strike"]),
            "right": str(c["right"]),
            "multiplier": float(c.get("multiplier", 50.0)),
            "future_style": bool(c.get("futures_style", True)),
        }
    rate = float(doc.get("pricing", {}).get("rate", 0.04))
    if expiry_ns is None or not contracts:
        raise ValueError("options JSON has no contracts")
    quotes = [q for q in doc["quotes"] if q.get("symbol") in contracts]
    quotes.sort(key=lambda q: (int(q["ts_ns"]), str(q["symbol"])))
    last_quote: dict[str, dict[str, Any]] = {}
    for q in quotes:
        last_quote[str(q["symbol"])] = q
    rows: dict[str, Any] = {}
    chain_quotes: list[dict[str, Any]] = []
    for sym in sorted(contracts):
        c = contracts[sym]
        q = last_quote[sym]
        bid, ask = float(q["bid"]), float(q["ask"])
        mid = 0.5 * (bid + ask)
        t = (expiry_ns - int(q["ts_ns"])) / 1e9 / (365.25 * 86400.0)
        spot = float(q["underlying_price"])
        # CME equity-index options are futures-style European options: Black-76
        # = Black-Scholes with S=F and continuous yield q=r.
        iv = float(kbt.implied_volatility(mid, spot, c["strike"], t, rate, c["right"], rate))
        model = float(kbt.bs_price(spot, c["strike"], t, rate, iv, c["right"], rate))
        greeks = kbt.bs_greeks(spot, c["strike"], t, rate, iv, c["right"], rate)
        rows[sym] = {
            "ts_ns": int(q["ts_ns"]),
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "underlying": spot,
            "time_to_expiry": t,
            "implied_vol": iv,
            "model_price": model,
            "delta": float(greeks["delta"]),
            "gamma": float(greeks["gamma"]),
            "vega": float(greeks["vega"]),
        }
        chain_quotes.append({
            "symbol": sym, "expiry": t, "strike": c["strike"], "right": c["right"],
            "bid": bid, "ask": ask,
        })
    # Use the common last snapshot timestamp/underlying across contracts for a
    # consistent same-time chain surface fit.
    t_ref = max(rows.values(), key=lambda r: r["ts_ns"])["time_to_expiry"]
    spot_ref = rows[sorted(rows)[0]]["underlying"]
    chain = kbt.OptionChain.from_quotes(chain_quotes)
    chain_ivs = chain.implied_vols(spot_ref, rate=rate, dividend=rate)
    surf, _ = chain.fit_surface(spot_ref, rate=rate, dividend=rate, degree=2)
    atm = float(np.mean([c["strike"] for c in contracts.values()]))
    return {
        "source": {
            "venue": "CME Globex ESZ5 options (European futures-style)",
            "raw_url": "https://hist.databento.com/v0/dataset/sample/download/glbx.mdp3/mbp-1?sample_type=options",
            "options_file": options_path.name,
            "options_sha256": _sha256(options_path),
            "quote_rows": len(quotes),
            "contracts": len(contracts),
            "expiry_assumption": "2025-12-19T14:30:00Z CME third-Friday ES settlement",
            "pricing": "Black-76 as Black-Scholes(S=F, dividend=rate)",
            "rate": rate,
        },
        "expected": {
            "contracts": rows,
            "chain_len": len(chain),
            "chain_iv_min": float(np.nanmin(chain_ivs)),
            "chain_iv_max": float(np.nanmax(chain_ivs)),
            "surface_times": list(surf.times),
            "surface_iv_at_ref": float(surf.iv(spot_ref, t_ref)),
            "smile_iv_at_atm": float(surf.iv(atm, t_ref)),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth")
    ap.add_argument("--bars")
    ap.add_argument("--options")
    ap.add_argument("--price-multiplier", type=float, default=0.01)
    ap.add_argument("--out")
    args = ap.parse_args()
    result: dict[str, Any] = {
        "source_file": "real CME Globex ESZ5 validation",
        "source_format": "cme_globex_real_data",
        "l2": run_l2(Path(args.depth), Path(args.bars), args.price_multiplier) if args.depth else None,
        "options": run_options(Path(args.options)) if args.options else None,
    }
    txt = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(txt, encoding="utf-8")
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
