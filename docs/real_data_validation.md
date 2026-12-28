# Real-data validation (CME Globex ESZ5)

KolibriBT includes optional, env-gated validation against real CME Globex data:

- **L2 market depth**: `KOLIBRIBT_REAL_CME_DEPTH` points to a Sierra-style
  `.depth` file built from real CME Globex ESZ5 (E-mini S&P 500 Dec 2025)
  MBP-10 snapshots; `kbt.io.load_depth(..., price_multiplier=0.01)` replays it
  and `l2_features` / `simulate_l2` run on the real book.
- **Options**: `KOLIBRIBT_REAL_CME_OPTIONS` points to a JSON snapshot of real
  ESZ5 option quotes (futures-style European options). Implied vols, Black-76
  repricing (Black-Scholes with `spot=forward`, `dividend=rate`), greeks,
  multi-strike smile and surface calibration are checked against stored
  expected values. IVs agree with Leviathan's independent CME validation to
  `1e-5`.
- **Bars context** (`KOLIBRIBT_REAL_CME_BARS`, optional): real ESZ5 1-second
  OHLCV parquet bars.

The validation snapshot is `tests/real_data_cme.json` and the runner is
`benchmarks/cme_real_data.py`:

```bash
KOLIBRIBT_REAL_CME_DEPTH=esz5_cme_l2.depth \
KOLIBRIBT_REAL_CME_BARS=esz5_1s.parquet \
KOLIBRIBT_REAL_CME_OPTIONS=options.json \
python -m pytest tests/test_real_data_cme.py -q
```

## Data sources

Web research located two CME L2 sources:

1. **CME DataMine Market Depth sample files** (official CME Group Client
   Systems Wiki, `Market Depth` page): FIX/MDP 3.0 sample depth files such as
   `xcme_md_es_fut_20130715-r-00020.gz` and `xcme_md_es_fut_20200312-r-00348.gz`
   (plus options samples). CME's `cmegroup.com` Akamai edge returns HTTP 403
   "IP address is blocked due to suspected web scraping activity" for scripted
   downloads from this host, so those official FIX files could not be fetched
   here. The MBO FIX sample files were not used (MBO replay is out of scope).
2. **Public Databento GLBX.MDP3 free samples** (CME Globex real data):
   - MBP-10 futures sample:
     <https://hist.databento.com/v0/dataset/sample/download/glbx.mdp3/mbp-10?sample_type=futures>
   - MBP-1 options sample:
     <https://hist.databento.com/v0/dataset/sample/download/glbx.mdp3/mbp-1?sample_type=options>
   - 1-second OHLCV futures sample:
     <https://hist.databento.com/v0/dataset/sample/download/glbx.mdp3/ohlcv-1s?sample_type=futures>

The real CME MBP-10 snapshots (2025-09-22 00:00–00:10 UTC, ESZ5) were converted
to `.depth` commands (clear + top-10 real bid/ask levels per snapshot; prices
scaled by 100 with `price_multiplier=0.01`) for the L2 check. Option quotes are
real ESZ5 MBP-1 rows for four contracts (`C6700`, `P6700`, `C6800`, `P6600`)
with expiry assumed `2025-12-19T14:30:00Z` (CME third-Friday ES settlement)
and `rate=0.04`.

Results from the stored snapshot:

- L2: 237,447 depth records, 10,295 valid snapshots, all L2 features finite,
  145 simulated trades, final equity `0.937375`, max drawdown `6.2625%`.
- Options: IVs `0.131255`–`0.150197`, model mid repricing error `< 1e-4`,
  ATM smile IV `0.139955`; matches Leviathan's independent CME validation
  (`0.139869`, `0.140041`, `0.131255`, `0.150197`).

This is a parser/engine validation on a short real sample, not a trading
performance claim.
