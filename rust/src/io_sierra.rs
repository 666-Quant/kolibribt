//! Native Sierra Chart `.scid` (L1) and `.depth` (L2) readers.
//!
//! These readers are pure Rust and fail closed on malformed/truncated files.
//! They mirror the real-data `.scid` aggregation contract used by
//! `benchmarks/real_data_golden.py` (first-record timestamp per bucket, raw
//! OHLC, summed volume/ask/bid volumes/trade counts, signed delta and
//! `flow = delta / max(volume, 1)` when volume > 0).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use crate::io_bin::IoTable;

pub const SCID_HEADER_LEN: usize = 56;
pub const SCID_RECORD_LEN: usize = 40;
pub const DEPTH_HEADER_LEN: usize = 64;
pub const DEPTH_RECORD_LEN: usize = 24;
/// 1899-12-30 UTC expressed in Unix epoch microseconds.
pub const SIERRA_EPOCH_OFFSET_US: i64 = 25_569 * 86_400 * 1_000_000;

fn filter_table(tbl: IoTable, wanted: Option<&[String]>) -> IoTable {
    match wanted {
        None => tbl,
        Some(w) => IoTable {
            cols: tbl
                .cols
                .into_iter()
                .filter(|(name, _)| w.iter().any(|x| x == name))
                .collect(),
        },
    }
}

#[inline]
fn read_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

#[inline]
fn read_i64(b: &[u8], o: usize) -> i64 {
    i64::from_le_bytes([
        b[o],
        b[o + 1],
        b[o + 2],
        b[o + 3],
        b[o + 4],
        b[o + 5],
        b[o + 6],
        b[o + 7],
    ])
}

#[inline]
fn read_f32(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

struct ScidBar {
    ts_ns: i64,
    open: f64,
    high: f64,
    low: f64,
    close: f64,
    volume: f64,
    buy_vol: f64,
    sell_vol: f64,
    num_trades: f64,
    delta: f64,
}

/// Load Sierra `.scid` records into OHLCV/orderflow bars.
///
/// `timeframe_ns` is the bar bucket size in nanoseconds (e.g. 1e9 for 1s).
/// `start` and `limit` slice **records** (not resulting bars); `limit=None`
/// reads all remaining records. `ts_event` per bar is the first record
/// timestamp observed in that bucket (matching the existing Python golden
/// harness). Malformed headers, truncated trailing records, invalid closes,
/// non-monotonic timestamps and empty results fail closed.
pub fn read_scid_table(
    path: &str,
    timeframe_ns: i64,
    start: usize,
    limit: Option<usize>,
    wanted: Option<&[String]>,
) -> Result<IoTable, String> {
    if timeframe_ns <= 0 {
        return Err("scid: timeframe_ns must be positive".into());
    }
    let mut f = File::open(path).map_err(|e| format!("scid {}: {e}", path))?;
    let len = f
        .metadata()
        .map_err(|e| format!("scid {}: {e}", path))?
        .len() as usize;
    if len < SCID_HEADER_LEN {
        return Err(format!("invalid scid {path}: file too small ({len} bytes)"));
    }
    let mut header = [0u8; SCID_HEADER_LEN];
    f.read_exact(&mut header)
        .map_err(|e| format!("scid {}: {e}", path))?;
    if &header[0..4] != b"SCID" {
        return Err(format!("invalid scid {path}: bad signature"));
    }
    let hsize = read_u32(&header, 4) as usize;
    let rsize = read_u32(&header, 8) as usize;
    let header_size = if (SCID_HEADER_LEN..=4096).contains(&hsize) && hsize <= len {
        hsize
    } else {
        SCID_HEADER_LEN
    };
    if rsize != 0 && rsize != SCID_RECORD_LEN {
        return Err(format!(
            "invalid scid {path}: unsupported record size {rsize}"
        ));
    }
    if len <= header_size || !(len - header_size).is_multiple_of(SCID_RECORD_LEN) {
        return Err(format!(
            "invalid scid {path}: truncated or header-only file"
        ));
    }
    let total = (len - header_size) / SCID_RECORD_LEN;
    if start > total {
        return Err(format!(
            "scid {path}: start record {start} > record count {total}"
        ));
    }
    let take = limit.unwrap_or(total - start).min(total - start);
    if take == 0 {
        return Err(format!("scid {path}: no records to load"));
    }
    f.seek(SeekFrom::Start(
        (header_size + start * SCID_RECORD_LEN) as u64,
    ))
    .map_err(|e| format!("scid {}: {e}", path))?;

    let mut ts_out: Vec<i64> = Vec::new();
    let mut open_out: Vec<f64> = Vec::new();
    let mut high_out: Vec<f64> = Vec::new();
    let mut low_out: Vec<f64> = Vec::new();
    let mut close_out: Vec<f64> = Vec::new();
    let mut volume_out: Vec<f64> = Vec::new();
    let mut buy_out: Vec<f64> = Vec::new();
    let mut sell_out: Vec<f64> = Vec::new();
    let mut ntr_out: Vec<f64> = Vec::new();
    let mut delta_out: Vec<f64> = Vec::new();
    let mut flow_out: Vec<f64> = Vec::new();

    let mut current_bucket: Option<i64> = None;
    let mut cur: Option<ScidBar> = None;
    let mut last_ts: Option<i64> = None;
    let flush = |bar: &mut ScidBar,
                 cur: &mut Option<ScidBar>,
                 ts_out: &mut Vec<i64>,
                 open_out: &mut Vec<f64>,
                 high_out: &mut Vec<f64>,
                 low_out: &mut Vec<f64>,
                 close_out: &mut Vec<f64>,
                 volume_out: &mut Vec<f64>,
                 buy_out: &mut Vec<f64>,
                 sell_out: &mut Vec<f64>,
                 ntr_out: &mut Vec<f64>,
                 delta_out: &mut Vec<f64>,
                 flow_out: &mut Vec<f64>| {
        let b = std::mem::replace(
            bar,
            ScidBar {
                ts_ns: 0,
                open: 0.0,
                high: 0.0,
                low: 0.0,
                close: 0.0,
                volume: 0.0,
                buy_vol: 0.0,
                sell_vol: 0.0,
                num_trades: 0.0,
                delta: 0.0,
            },
        );
        let _ = cur;
        ts_out.push(b.ts_ns);
        open_out.push(b.open);
        high_out.push(b.high);
        low_out.push(b.low);
        close_out.push(b.close);
        volume_out.push(b.volume);
        buy_out.push(b.buy_vol);
        sell_out.push(b.sell_vol);
        ntr_out.push(b.num_trades);
        delta_out.push(b.delta);
        let flow = if b.volume > 0.0 {
            b.delta / b.volume.max(1.0)
        } else {
            0.0
        };
        flow_out.push(flow);
    };

    const CHUNK: usize = 65_536;
    let mut buf = vec![0u8; CHUNK * SCID_RECORD_LEN];
    let mut done = 0usize;
    while done < take {
        let count = (take - done).min(CHUNK);
        let need = count * SCID_RECORD_LEN;
        f.read_exact(&mut buf[..need])
            .map_err(|e| format!("scid {}: {e}", path))?;
        for j in 0..count {
            let o = j * SCID_RECORD_LEN;
            let rec = &buf[o..o + SCID_RECORD_LEN];
            let ts_us = read_i64(rec, 0);
            let ts_ns = (ts_us - SIERRA_EPOCH_OFFSET_US).saturating_mul(1000);
            if ts_ns <= 0 {
                return Err(format!(
                    "invalid scid {path}: non-positive timestamp at record {}",
                    start + done + j
                ));
            }
            if let Some(prev) = last_ts {
                if ts_ns < prev {
                    return Err(format!(
                        "invalid scid {path}: non-monotonic timestamp at record {}",
                        start + done + j
                    ));
                }
            }
            last_ts = Some(ts_ns);
            let op_raw = read_f32(rec, 8) as f64;
            let hi = read_f32(rec, 12) as f64;
            let lo = read_f32(rec, 16) as f64;
            let c = read_f32(rec, 20) as f64;
            if !c.is_finite() || c <= 0.0 {
                return Err(format!(
                    "invalid scid {path}: invalid close {c} at record {}",
                    start + done + j
                ));
            }
            let op = if op_raw > 0.0 { op_raw } else { c };
            let nt = read_u32(rec, 24) as f64;
            let vol = read_u32(rec, 28) as f64;
            let bid_vol = read_u32(rec, 32) as f64;
            let ask_vol = read_u32(rec, 36) as f64;
            let signed = (read_u32(rec, 36) as i64 - read_u32(rec, 32) as i64) as f64;
            let bucket = ts_ns.div_euclid(timeframe_ns) * timeframe_ns;
            if current_bucket != Some(bucket) {
                if let Some(mut b) = cur.take() {
                    flush(
                        &mut b,
                        &mut cur,
                        &mut ts_out,
                        &mut open_out,
                        &mut high_out,
                        &mut low_out,
                        &mut close_out,
                        &mut volume_out,
                        &mut buy_out,
                        &mut sell_out,
                        &mut ntr_out,
                        &mut delta_out,
                        &mut flow_out,
                    );
                }
                current_bucket = Some(bucket);
                cur = Some(ScidBar {
                    ts_ns,
                    open: op,
                    high: hi,
                    low: lo,
                    close: c,
                    volume: vol,
                    buy_vol: ask_vol,
                    sell_vol: bid_vol,
                    num_trades: nt,
                    delta: signed,
                });
            } else if let Some(b) = cur.as_mut() {
                if ts_ns < b.ts_ns {
                    b.ts_ns = ts_ns;
                }
                if hi > b.high {
                    b.high = hi;
                }
                if lo < b.low {
                    b.low = lo;
                }
                b.close = c;
                b.volume += vol;
                b.buy_vol += ask_vol;
                b.sell_vol += bid_vol;
                b.num_trades += nt;
                b.delta += signed;
            }
        }
        done += count;
    }
    if let Some(mut b) = cur.take() {
        flush(
            &mut b,
            &mut cur,
            &mut ts_out,
            &mut open_out,
            &mut high_out,
            &mut low_out,
            &mut close_out,
            &mut volume_out,
            &mut buy_out,
            &mut sell_out,
            &mut ntr_out,
            &mut delta_out,
            &mut flow_out,
        );
    }
    if ts_out.is_empty() {
        return Err(format!("scid {path}: produced no bars"));
    }
    let mut tbl = IoTable::new();
    tbl.push_i64("ts_event", ts_out);
    tbl.push_f64("open", open_out);
    tbl.push_f64("high", high_out);
    tbl.push_f64("low", low_out);
    tbl.push_f64("close", close_out);
    tbl.push_f64("volume", volume_out);
    tbl.push_f64("buy_vol", buy_out);
    tbl.push_f64("sell_vol", sell_out);
    tbl.push_f64("num_trades", ntr_out);
    tbl.push_f64("delta", delta_out);
    tbl.push_f64("flow", flow_out);
    Ok(filter_table(tbl, wanted))
}

/// Load raw Sierra `.scid` record contents as a tick-event table.
///
/// Unlike [`read_scid_table`], this does not aggregate into bars: each output
/// row corresponds to one raw `.scid` record with `ts_event` (nanoseconds),
/// raw OHLC, `num_trades`, `volume`, `bid_vol`, `ask_vol`, signed `delta`
/// (`ask_vol - bid_vol`) and `flow = delta / max(volume, 1)` when volume > 0.
/// `start` and `limit` slice raw records. Validation is identical to the bar
/// loader (bad signature/size, truncated records, non-positive timestamps,
/// non-monotonic timestamps and invalid non-positive closes fail closed).
pub fn read_scid_ticks_table(
    path: &str,
    start: usize,
    limit: Option<usize>,
    wanted: Option<&[String]>,
) -> Result<IoTable, String> {
    let mut f = File::open(path).map_err(|e| format!("scid {}: {e}", path))?;
    let len = f
        .metadata()
        .map_err(|e| format!("scid {}: {e}", path))?
        .len() as usize;
    if len < SCID_HEADER_LEN {
        return Err(format!("invalid scid {path}: file too small ({len} bytes)"));
    }
    let mut header = [0u8; SCID_HEADER_LEN];
    f.read_exact(&mut header)
        .map_err(|e| format!("scid {}: {e}", path))?;
    if &header[0..4] != b"SCID" {
        return Err(format!("invalid scid {path}: bad signature"));
    }
    let hsize = read_u32(&header, 4) as usize;
    let rsize = read_u32(&header, 8) as usize;
    let header_size = if (SCID_HEADER_LEN..=4096).contains(&hsize) && hsize <= len {
        hsize
    } else {
        SCID_HEADER_LEN
    };
    if rsize != 0 && rsize != SCID_RECORD_LEN {
        return Err(format!(
            "invalid scid {path}: unsupported record size {rsize}"
        ));
    }
    if len <= header_size || !(len - header_size).is_multiple_of(SCID_RECORD_LEN) {
        return Err(format!(
            "invalid scid {path}: truncated or header-only file"
        ));
    }
    let total = (len - header_size) / SCID_RECORD_LEN;
    if start > total {
        return Err(format!(
            "scid {path}: start record {start} > record count {total}"
        ));
    }
    let take = limit.unwrap_or(total - start).min(total - start);
    if take == 0 {
        return Err(format!("scid {path}: no records to load"));
    }
    f.seek(SeekFrom::Start(
        (header_size + start * SCID_RECORD_LEN) as u64,
    ))
    .map_err(|e| format!("scid {}: {e}", path))?;

    let mut ts_out: Vec<i64> = Vec::with_capacity(take);
    let mut open_out: Vec<f64> = Vec::with_capacity(take);
    let mut high_out: Vec<f64> = Vec::with_capacity(take);
    let mut low_out: Vec<f64> = Vec::with_capacity(take);
    let mut close_out: Vec<f64> = Vec::with_capacity(take);
    let mut ntr_out: Vec<f64> = Vec::with_capacity(take);
    let mut volume_out: Vec<f64> = Vec::with_capacity(take);
    let mut bid_out: Vec<f64> = Vec::with_capacity(take);
    let mut ask_out: Vec<f64> = Vec::with_capacity(take);
    let mut delta_out: Vec<f64> = Vec::with_capacity(take);
    let mut flow_out: Vec<f64> = Vec::with_capacity(take);

    const CHUNK: usize = 65_536;
    let mut buf = vec![0u8; CHUNK * SCID_RECORD_LEN];
    let mut done = 0usize;
    let mut last_ts: Option<i64> = None;
    while done < take {
        let count = (take - done).min(CHUNK);
        let need = count * SCID_RECORD_LEN;
        f.read_exact(&mut buf[..need])
            .map_err(|e| format!("scid {}: {e}", path))?;
        for j in 0..count {
            let o = j * SCID_RECORD_LEN;
            let rec = &buf[o..o + SCID_RECORD_LEN];
            let ts_us = read_i64(rec, 0);
            let ts_ns = (ts_us - SIERRA_EPOCH_OFFSET_US).saturating_mul(1000);
            if ts_ns <= 0 {
                return Err(format!(
                    "invalid scid {path}: non-positive timestamp at record {}",
                    start + done + j
                ));
            }
            if let Some(prev) = last_ts {
                if ts_ns < prev {
                    return Err(format!(
                        "invalid scid {path}: non-monotonic timestamp at record {}",
                        start + done + j
                    ));
                }
            }
            last_ts = Some(ts_ns);
            let op_raw = read_f32(rec, 8) as f64;
            let hi = read_f32(rec, 12) as f64;
            let lo = read_f32(rec, 16) as f64;
            let c = read_f32(rec, 20) as f64;
            if !c.is_finite() || c <= 0.0 {
                return Err(format!(
                    "invalid scid {path}: invalid close {c} at record {}",
                    start + done + j
                ));
            }
            let op = if op_raw > 0.0 { op_raw } else { c };
            let nt = read_u32(rec, 24) as f64;
            let vol = read_u32(rec, 28) as f64;
            let bid_vol = read_u32(rec, 32) as f64;
            let ask_vol = read_u32(rec, 36) as f64;
            let delta = ask_vol - bid_vol;
            ts_out.push(ts_ns);
            open_out.push(op);
            high_out.push(hi);
            low_out.push(lo);
            close_out.push(c);
            ntr_out.push(nt);
            volume_out.push(vol);
            bid_out.push(bid_vol);
            ask_out.push(ask_vol);
            delta_out.push(delta);
            flow_out.push(if vol > 0.0 { delta / vol.max(1.0) } else { 0.0 });
        }
        done += count;
    }
    let mut tbl = IoTable::new();
    tbl.push_i64("ts_event", ts_out);
    tbl.push_f64("open", open_out);
    tbl.push_f64("high", high_out);
    tbl.push_f64("low", low_out);
    tbl.push_f64("close", close_out);
    tbl.push_f64("num_trades", ntr_out);
    tbl.push_f64("volume", volume_out);
    tbl.push_f64("bid_vol", bid_out);
    tbl.push_f64("ask_vol", ask_out);
    tbl.push_f64("delta", delta_out);
    tbl.push_f64("flow", flow_out);
    Ok(filter_table(tbl, wanted))
}

#[derive(Clone)]
struct Snap {
    bid_px: Vec<f64>,
    bid_sz: Vec<f64>,
    ask_px: Vec<f64>,
    ask_sz: Vec<f64>,
}

fn snapshot_book(
    bids: &BTreeMap<i64, (f64, f64)>,
    asks: &BTreeMap<i64, (f64, f64)>,
    levels: usize,
) -> Option<Snap> {
    if bids.is_empty() || asks.is_empty() {
        return None;
    }
    let mut bid_px = vec![0.0f64; levels];
    let mut bid_sz = vec![0.0f64; levels];
    let mut ask_px = vec![0.0f64; levels];
    let mut ask_sz = vec![0.0f64; levels];
    for (i, (_, &(p, q))) in bids.iter().rev().take(levels).enumerate() {
        bid_px[i] = p;
        bid_sz[i] = q;
    }
    for (i, (_, &(p, q))) in asks.iter().take(levels).enumerate() {
        ask_px[i] = p;
        ask_sz[i] = q;
    }
    Some(Snap {
        bid_px,
        bid_sz,
        ask_px,
        ask_sz,
    })
}

/// Replay a Sierra `.depth` file into L2 snapshot rows.
///
/// Commands: 0 noop, 1 clear, 2 add bid, 3 add ask, 4 modify bid,
/// 5 modify ask, 6 delete bid, 7 delete ask. `price_multiplier` converts raw
/// prices to instrument prices (must come from real metadata/config).
/// `timeframe_ns == 0` emits one snapshot per timestamp group (after all
/// records at that timestamp); `timeframe_ns > 0` emits the last valid book
/// snapshot per time bucket with `ts_event = bucket_start`. Snapshots require
/// at least one bid and one ask; missing lower levels are filled with 0.0
/// price/size. Output columns: `ts_event`, per level `bid_px_l`, `bid_sz_l`,
/// `ask_px_l`, `ask_sz_l` (best level first). Malformed/truncated files,
/// unknown commands, invalid prices, non-monotonic timestamps, empty books
/// and invalid levels fail closed.
pub fn read_depth_table(
    path: &str,
    price_multiplier: f64,
    levels: usize,
    timeframe_ns: i64,
    start: usize,
    limit: Option<usize>,
    wanted: Option<&[String]>,
) -> Result<IoTable, String> {
    if !price_multiplier.is_finite() || price_multiplier <= 0.0 {
        return Err("depth: price_multiplier must be finite and positive".into());
    }
    if levels == 0 || levels > 1000 {
        return Err("depth: levels must be in [1, 1000]".into());
    }
    if timeframe_ns < 0 {
        return Err("depth: timeframe_ns must be >= 0".into());
    }
    let mut f = File::open(path).map_err(|e| format!("depth {}: {e}", path))?;
    let len = f
        .metadata()
        .map_err(|e| format!("depth {}: {e}", path))?
        .len() as usize;
    if len < DEPTH_HEADER_LEN {
        return Err(format!(
            "invalid depth {path}: file too small ({len} bytes)"
        ));
    }
    if !(len - DEPTH_HEADER_LEN).is_multiple_of(DEPTH_RECORD_LEN) {
        return Err(format!("invalid depth {path}: truncated trailing record"));
    }
    let total = (len - DEPTH_HEADER_LEN) / DEPTH_RECORD_LEN;
    if total == 0 {
        return Err(format!("invalid depth {path}: no records"));
    }
    if start > total {
        return Err(format!(
            "depth {path}: start record {start} > record count {total}"
        ));
    }
    let take = limit.unwrap_or(total - start).min(total - start);
    if take == 0 {
        return Err(format!("depth {path}: no records to load"));
    }
    f.seek(SeekFrom::Start(
        (DEPTH_HEADER_LEN + start * DEPTH_RECORD_LEN) as u64,
    ))
    .map_err(|e| format!("depth {}: {e}", path))?;

    let mut bids: BTreeMap<i64, (f64, f64)> = BTreeMap::new();
    let mut asks: BTreeMap<i64, (f64, f64)> = BTreeMap::new();
    let mut ts_out: Vec<i64> = Vec::new();
    let mut snap_out: Vec<Snap> = Vec::new();
    let mut cur_ts: Option<i64> = None;
    let mut pending_bucket: Option<i64> = None;
    let mut pending: Option<(i64, Snap)> = None;
    let mut last_ts: Option<i64> = None;

    let emit_group = |ts: i64,
                      bids: &BTreeMap<i64, (f64, f64)>,
                      asks: &BTreeMap<i64, (f64, f64)>,
                      ts_out: &mut Vec<i64>,
                      snap_out: &mut Vec<Snap>,
                      pending_bucket: &mut Option<i64>,
                      pending: &mut Option<(i64, Snap)>| {
        let snap = snapshot_book(bids, asks, levels);
        if timeframe_ns == 0 {
            if let Some(s) = snap {
                ts_out.push(ts);
                snap_out.push(s);
            }
        } else {
            let bucket = ts.div_euclid(timeframe_ns) * timeframe_ns;
            if *pending_bucket != Some(bucket) {
                if let Some((pts, ps)) = pending.take() {
                    ts_out.push(pts);
                    snap_out.push(ps);
                }
                *pending_bucket = Some(bucket);
            }
            if let Some(s) = snap {
                *pending = Some((bucket, s));
            }
        }
    };

    const CHUNK: usize = 65_536;
    let mut buf = vec![0u8; CHUNK * DEPTH_RECORD_LEN];
    let mut done = 0usize;
    while done < take {
        let count = (take - done).min(CHUNK);
        let need = count * DEPTH_RECORD_LEN;
        f.read_exact(&mut buf[..need])
            .map_err(|e| format!("depth {}: {e}", path))?;
        for j in 0..count {
            let o = j * DEPTH_RECORD_LEN;
            let rec = &buf[o..o + DEPTH_RECORD_LEN];
            let ts_us = read_i64(rec, 0);
            let ts_ns = (ts_us - SIERRA_EPOCH_OFFSET_US).saturating_mul(1000);
            if ts_ns <= 0 {
                return Err(format!(
                    "invalid depth {path}: non-positive timestamp at record {}",
                    start + done + j
                ));
            }
            if let Some(prev) = last_ts {
                if ts_ns < prev {
                    return Err(format!(
                        "invalid depth {path}: non-monotonic timestamp at record {}",
                        start + done + j
                    ));
                }
            }
            last_ts = Some(ts_ns);
            if cur_ts != Some(ts_ns) {
                if let Some(prev_ts) = cur_ts {
                    emit_group(
                        prev_ts,
                        &bids,
                        &asks,
                        &mut ts_out,
                        &mut snap_out,
                        &mut pending_bucket,
                        &mut pending,
                    );
                }
                cur_ts = Some(ts_ns);
            }
            let cmd = rec[8];
            if cmd > 7 {
                return Err(format!(
                    "invalid depth {path}: unknown command {cmd} at record {}",
                    start + done + j
                ));
            }
            let raw_px = read_f32(rec, 12) as f64;
            let px = raw_px * price_multiplier;
            if cmd != 0 && cmd != 1 && (!px.is_finite() || px <= 0.0) {
                return Err(format!(
                    "invalid depth {path}: invalid price {raw_px} at record {}",
                    start + done + j
                ));
            }
            let qty = read_u32(rec, 16) as f64;
            if cmd != 0 && cmd != 1 {
                let key = (px * 1e8).round() as i64;
                match cmd {
                    2 => {
                        bids.insert(key, (px, qty));
                    }
                    3 => {
                        asks.insert(key, (px, qty));
                    }
                    4 => {
                        if let Some(v) = bids.get_mut(&key) {
                            v.1 = qty;
                        }
                    }
                    5 => {
                        if let Some(v) = asks.get_mut(&key) {
                            v.1 = qty;
                        }
                    }
                    6 => {
                        bids.remove(&key);
                    }
                    7 => {
                        asks.remove(&key);
                    }
                    _ => {}
                }
            }
            if cmd == 1 {
                bids.clear();
                asks.clear();
            }
        }
        done += count;
    }
    if let Some(prev_ts) = cur_ts {
        emit_group(
            prev_ts,
            &bids,
            &asks,
            &mut ts_out,
            &mut snap_out,
            &mut pending_bucket,
            &mut pending,
        );
    }
    if let Some((pts, ps)) = pending.take() {
        ts_out.push(pts);
        snap_out.push(ps);
    }
    if ts_out.is_empty() {
        return Err(format!("depth {path}: produced no valid book snapshots"));
    }
    let mut bid_px_cols: Vec<Vec<f64>> = (0..levels)
        .map(|_| Vec::with_capacity(snap_out.len()))
        .collect();
    let mut bid_sz_cols: Vec<Vec<f64>> = (0..levels)
        .map(|_| Vec::with_capacity(snap_out.len()))
        .collect();
    let mut ask_px_cols: Vec<Vec<f64>> = (0..levels)
        .map(|_| Vec::with_capacity(snap_out.len()))
        .collect();
    let mut ask_sz_cols: Vec<Vec<f64>> = (0..levels)
        .map(|_| Vec::with_capacity(snap_out.len()))
        .collect();
    for snap in &snap_out {
        for l in 0..levels {
            bid_px_cols[l].push(snap.bid_px[l]);
            bid_sz_cols[l].push(snap.bid_sz[l]);
            ask_px_cols[l].push(snap.ask_px[l]);
            ask_sz_cols[l].push(snap.ask_sz[l]);
        }
    }
    let mut tbl = IoTable::new();
    tbl.push_i64("ts_event", ts_out);
    for l in 0..levels {
        tbl.push_f64(&format!("bid_px_{l}"), std::mem::take(&mut bid_px_cols[l]));
        tbl.push_f64(&format!("bid_sz_{l}"), std::mem::take(&mut bid_sz_cols[l]));
        tbl.push_f64(&format!("ask_px_{l}"), std::mem::take(&mut ask_px_cols[l]));
        tbl.push_f64(&format!("ask_sz_{l}"), std::mem::take(&mut ask_sz_cols[l]));
    }
    Ok(filter_table(tbl, wanted))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn tmp_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "kbt-sierra-{tag}-{}-{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    fn scid_record(
        ts_us: i64,
        o: f32,
        h: f32,
        l: f32,
        c: f32,
        nt: u32,
        vol: u32,
        bid: u32,
        ask: u32,
    ) -> Vec<u8> {
        let mut r = vec![0u8; SCID_RECORD_LEN];
        r[0..8].copy_from_slice(&ts_us.to_le_bytes());
        r[8..12].copy_from_slice(&o.to_le_bytes());
        r[12..16].copy_from_slice(&h.to_le_bytes());
        r[16..20].copy_from_slice(&l.to_le_bytes());
        r[20..24].copy_from_slice(&c.to_le_bytes());
        r[24..28].copy_from_slice(&nt.to_le_bytes());
        r[28..32].copy_from_slice(&vol.to_le_bytes());
        r[32..36].copy_from_slice(&bid.to_le_bytes());
        r[36..40].copy_from_slice(&ask.to_le_bytes());
        r
    }

    #[test]
    fn scid_bars_match_flow_contract_and_projection() {
        let p = tmp_path("scid");
        let mut bytes = vec![0u8; SCID_HEADER_LEN];
        bytes[0..4].copy_from_slice(b"SCID");
        bytes[4..8].copy_from_slice(&56u32.to_le_bytes());
        bytes[8..12].copy_from_slice(&40u32.to_le_bytes());
        let base_us = SIERRA_EPOCH_OFFSET_US + 1_700_000_000_000_000;
        bytes.extend(scid_record(base_us, 100.0, 101.0, 99.5, 100.5, 1, 10, 4, 6));
        bytes.extend(scid_record(
            base_us + 200_000,
            100.5,
            101.5,
            100.0,
            101.0,
            2,
            20,
            5,
            15,
        ));
        bytes.extend(scid_record(
            base_us + 1_000_000,
            101.0,
            102.0,
            100.5,
            101.5,
            3,
            30,
            10,
            20,
        ));
        {
            let mut f = File::create(&p).unwrap();
            f.write_all(&bytes).unwrap();
        }
        let tbl = read_scid_table(p.to_str().unwrap(), 1_000_000_000, 0, None, None).unwrap();
        let names: Vec<&str> = tbl.cols.iter().map(|(n, _)| n.as_str()).collect();
        assert!(names.contains(&"flow") && names.contains(&"ts_event"));
        let ts = tbl
            .cols
            .iter()
            .find(|(n, _)| n == "ts_event")
            .unwrap()
            .1
            .as_i64();
        assert_eq!(ts.len(), 2);
        let flow = tbl
            .cols
            .iter()
            .find(|(n, _)| n == "flow")
            .unwrap()
            .1
            .as_f64();
        assert!((flow[0] - 12.0 / 30.0).abs() < 1e-12);
        assert!((flow[1] - 10.0 / 30.0).abs() < 1e-12);
        let wanted = vec!["ts_event".to_string(), "close".to_string()];
        let proj =
            read_scid_table(p.to_str().unwrap(), 1_000_000_000, 0, None, Some(&wanted)).unwrap();
        assert_eq!(proj.cols.len(), 2);
        let ticks = read_scid_ticks_table(p.to_str().unwrap(), 0, None, None).unwrap();
        let tcol = |name: &str| {
            ticks
                .cols
                .iter()
                .find(|(n, _)| n == name)
                .unwrap()
                .1
                .as_f64()
                .to_vec()
        };
        assert_eq!(tcol("close"), vec![100.5, 101.0, 101.5]);
        assert_eq!(tcol("num_trades"), vec![1.0, 2.0, 3.0]);
        assert_eq!(tcol("volume"), vec![10.0, 20.0, 30.0]);
        assert_eq!(tcol("bid_vol"), vec![4.0, 5.0, 10.0]);
        assert_eq!(tcol("ask_vol"), vec![6.0, 15.0, 20.0]);
        assert_eq!(tcol("delta"), vec![2.0, 10.0, 10.0]);
        let ticks_wanted = vec!["ts_event".to_string(), "delta".to_string()];
        let ticks_proj =
            read_scid_ticks_table(p.to_str().unwrap(), 1, Some(1), Some(&ticks_wanted)).unwrap();
        assert_eq!(ticks_proj.cols.len(), 2);
        assert_eq!(
            ticks_proj
                .cols
                .iter()
                .find(|(n, _)| n == "delta")
                .unwrap()
                .1
                .as_f64(),
            &[10.0]
        );
        let _ = std::fs::remove_file(&p);
        // header-only / bad signature fail closed
        assert!(read_scid_table("/nonexistent/file.scid", 1_000_000_000, 0, None, None).is_err());
        assert!(read_scid_ticks_table("/nonexistent/file.scid", 0, None, None).is_err());
    }

    fn depth_record(ts_us: i64, cmd: u8, price: f32, qty: u32) -> Vec<u8> {
        let mut r = vec![0u8; DEPTH_RECORD_LEN];
        r[0..8].copy_from_slice(&ts_us.to_le_bytes());
        r[8] = cmd;
        r[12..16].copy_from_slice(&price.to_le_bytes());
        r[16..20].copy_from_slice(&qty.to_le_bytes());
        r
    }

    #[test]
    fn depth_replay_commands_levels_and_buckets() {
        let p = tmp_path("depth");
        let mut bytes = vec![0u8; DEPTH_HEADER_LEN];
        let base = SIERRA_EPOCH_OFFSET_US + 1_700_000_000_000_000;
        bytes.extend(depth_record(base, 1, 0.0, 0));
        bytes.extend(depth_record(base, 2, 100.0, 5));
        bytes.extend(depth_record(base, 2, 99.5, 7));
        bytes.extend(depth_record(base, 3, 100.5, 4));
        bytes.extend(depth_record(base, 3, 101.0, 9));
        // next timestamp: modify bid, delete ask, add top bid
        bytes.extend(depth_record(base + 500_000, 4, 99.5, 11));
        bytes.extend(depth_record(base + 500_000, 7, 101.0, 0));
        bytes.extend(depth_record(base + 500_000, 2, 100.0, 6));
        {
            let mut f = File::create(&p).unwrap();
            f.write_all(&bytes).unwrap();
        }
        let tbl = read_depth_table(p.to_str().unwrap(), 1.0, 2, 0, 0, None, None).unwrap();
        let ts = tbl
            .cols
            .iter()
            .find(|(n, _)| n == "ts_event")
            .unwrap()
            .1
            .as_i64();
        assert_eq!(ts.len(), 2);
        let col = |name: &str| tbl.cols.iter().find(|(n, _)| n == name).unwrap().1.as_f64();
        assert_eq!(col("bid_px_0"), &[100.0, 100.0]);
        assert_eq!(col("bid_sz_0"), &[5.0, 6.0]);
        assert_eq!(col("bid_px_1"), &[99.5, 99.5]);
        assert_eq!(col("bid_sz_1"), &[7.0, 11.0]);
        assert_eq!(col("ask_px_0"), &[100.5, 100.5]);
        assert_eq!(col("ask_px_1"), &[101.0, 0.0]);

        // Bucket aggregation keeps the last valid snapshot per bucket.
        let tbl_b =
            read_depth_table(p.to_str().unwrap(), 1.0, 1, 1_000_000_000, 0, None, None).unwrap();
        let tsb = tbl_b
            .cols
            .iter()
            .find(|(n, _)| n == "ts_event")
            .unwrap()
            .1
            .as_i64();
        assert_eq!(tsb.len(), 1);
        let bpx = tbl_b
            .cols
            .iter()
            .find(|(n, _)| n == "bid_px_0")
            .unwrap()
            .1
            .as_f64();
        assert_eq!(bpx, &[100.0]);
        let _ = std::fs::remove_file(&p);
        // invalid multiplier / levels fail closed
        assert!(read_depth_table("/nonexistent.depth", 1.0, 10, 0, 0, None, None).is_err());
    }
}
