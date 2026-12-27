//! High-level strategy runners: single-symbol, multi-symbol portfolio and
//! walk-forward optimisation, all executing rule evaluation + simulation in
//! Rust with parallel workers.
use crate::rules;
use crate::simulate_advanced_core;
use std::ffi::CStr;
use std::os::raw::c_char;
use std::slice;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

unsafe fn cstr(p: *const c_char) -> Result<String, String> {
    if p.is_null() {
        return Err("null string".into());
    }
    CStr::from_ptr(p)
        .to_str()
        .map(|s| s.to_string())
        .map_err(|_| "invalid UTF-8".into())
}
unsafe fn set_err(buf: *mut u8, cap: usize, msg: &str) {
    if buf.is_null() || cap == 0 {
        return;
    }
    let m = msg.len().min(cap - 1);
    std::ptr::copy_nonoverlapping(msg.as_bytes().as_ptr(), buf, m);
    *buf.add(m) = 0;
}
fn leak_vec<T>(mut v: Vec<T>) -> *mut T {
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

unsafe fn slice_f64<'a>(p: *const f64, n: usize) -> &'a [f64] {
    if n == 0 || p.is_null() {
        &[]
    } else {
        slice::from_raw_parts(p, n)
    }
}
unsafe fn slice_i64<'a>(p: *const i64, n: usize) -> &'a [i64] {
    if n == 0 || p.is_null() {
        &[]
    } else {
        slice::from_raw_parts(p, n)
    }
}

fn block_summary(high: &[f64], low: &[f64], block_size: usize) -> (Vec<f64>, Vec<f64>) {
    let n = high.len();
    let bs = block_size.max(1);
    let nb = (n + bs - 1) / bs;
    let mut hi = vec![0.0f64; nb];
    let mut lo = vec![0.0f64; nb];
    for b in 0..nb {
        let s0 = b * bs;
        let e = (s0 + bs).min(n);
        let mut hm = high[s0];
        let mut lm = low[s0];
        for i in (s0 + 1)..e {
            if high[i] > hm {
                hm = high[i];
            }
            if low[i] < lm {
                lm = low[i];
            }
        }
        hi[b] = hm;
        lo[b] = lm;
    }
    (hi, lo)
}

/// Result of one complete strategy run.
pub struct StrategyOutput {
    pub day_eq: Vec<f64>,
    pub pnls: Vec<f64>,
    pub entry_idx: Vec<i64>,
    pub exit_idx: Vec<i64>,
    pub entry_price: Vec<f64>,
    pub exit_price: Vec<f64>,
    pub side: Vec<i32>,
    pub reason: Vec<i32>,
    pub n_trades: usize,
    pub dd: f64,
    pub dur: i64,
    pub cap: usize,
}

/// Core single-symbol strategy execution shared by the one-shot, multi-symbol
/// and walk-forward C ABI entry points.
#[allow(clippy::too_many_arguments)]
pub fn run_strategy_core(
    exprs: &[String; 4],
    col_names: &[String],
    col_arrays: &[&[f64]],
    n: usize,
    pnames: &[String],
    pvals: &[f64],
    de: &[i64],
    contracts: f64,
    sl_stop: f64,
    tp_stop: f64,
    fee_frac: f64,
    slip_frac: f64,
    init_cash: f64,
    trail_frac: f64,
    be_trigger_frac: f64,
    max_bars: i64,
    sizing_mode: i32,
    size_value: f64,
    entry_order_type: i32,
    entry_offset_frac: f64,
    entry_ttl: i64,
    partial_frac: f64,
    tp2_frac: f64,
    record_trades: bool,
    precomputed: Option<(&[f64], &[f64], usize)>,
    precomputed_rules: Option<&[Option<&[u64]>; 4]>,
    prepared_rules: Option<&[Option<rules::PreparedRule>; 4]>,
) -> Result<StrategyOutput, String> {
    if col_arrays.len() < 4 {
        return Err("open/high/low/close columns required".into());
    }
    if col_arrays.iter().any(|c| c.len() < n) {
        return Err("column length mismatch".into());
    }
    let n_words = (n + 63) / 64;
    let mut owned_rules: [Option<Vec<u64>>; 4] = [None, None, None, None];
    for idx in 0..4 {
        if let Some(pre) = precomputed_rules {
            if pre[idx].is_some() {
                continue;
            }
        }
        let expr = &exprs[idx];
        if expr.is_empty() {
            owned_rules[idx] = Some(vec![0u64; n_words]);
        } else if let Some(pr) = prepared_rules.and_then(|p| p[idx].as_ref()) {
            owned_rules[idx] = Some(rules::eval_prepared_bits(pr, col_arrays, pvals, n)?);
        } else {
            owned_rules[idx] = Some(rules::eval_rule_bits(
                expr, col_names, col_arrays, pnames, pvals, n,
            )?);
        }
    }
    let get_rule = |idx: usize| -> &[u64] {
        if let Some(pre) = precomputed_rules {
            if let Some(b) = pre[idx] {
                return b;
            }
        }
        owned_rules[idx].as_deref().unwrap_or(&[])
    };
    let le = get_rule(0);
    let lx = get_rule(1);
    let se = get_rule(2);
    let sx = get_rule(3);
    let mut lb = vec![0u64; n_words];
    let mut sb = vec![0u64; n_words];
    for w in 0..n_words {
        lb[w] = le[w] & !se[w];
        sb[w] = se[w] & !le[w];
    }
    let entries: usize = lb.iter().map(|w| w.count_ones() as usize).sum::<usize>()
        + sb.iter().map(|w| w.count_ones() as usize).sum::<usize>();
    let cap = (entries * (if partial_frac > 0.0 { 2 } else { 1 }) + 2).max(2);
    let mut day_eq = vec![0.0f64; de.len()];
    let mut pnls = vec![0.0f64; cap];
    let mut te: Vec<i64> = if record_trades {
        vec![0i64; cap]
    } else {
        Vec::new()
    };
    let mut tx: Vec<i64> = if record_trades {
        vec![0i64; cap]
    } else {
        Vec::new()
    };
    let mut ep: Vec<f64> = if record_trades {
        vec![0.0f64; cap]
    } else {
        Vec::new()
    };
    let mut xp: Vec<f64> = if record_trades {
        vec![0.0f64; cap]
    } else {
        Vec::new()
    };
    let mut side: Vec<i32> = if record_trades {
        vec![0i32; cap]
    } else {
        Vec::new()
    };
    let mut reason: Vec<i32> = if record_trades {
        vec![0i32; cap]
    } else {
        Vec::new()
    };
    let r = simulate_advanced_core(
        col_arrays[0],
        col_arrays[1],
        col_arrays[2],
        col_arrays[3],
        &lb,
        &sb,
        lx,
        sx,
        de,
        contracts,
        sl_stop,
        tp_stop,
        fee_frac,
        slip_frac,
        init_cash,
        trail_frac,
        be_trigger_frac,
        max_bars,
        sizing_mode,
        size_value,
        entry_order_type,
        entry_offset_frac,
        entry_ttl,
        partial_frac,
        tp2_frac,
        record_trades,
        precomputed,
        &mut day_eq,
        &mut pnls,
        &mut te,
        &mut tx,
        &mut ep,
        &mut xp,
        &mut side,
        &mut reason,
    );
    Ok(StrategyOutput {
        day_eq,
        pnls,
        entry_idx: te,
        exit_idx: tx,
        entry_price: ep,
        exit_price: xp,
        side,
        reason,
        n_trades: r.n_trades,
        dd: r.max_dd_pct,
        dur: r.max_dur,
        cap,
    })
}

#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn kbt_strategy_run(
    le_ptr: *const u8,
    le_len: usize,
    lx_ptr: *const u8,
    lx_len: usize,
    se_ptr: *const u8,
    se_len: usize,
    sx_ptr: *const u8,
    sx_len: usize,
    n: usize,
    n_cols: usize,
    col_names: *const *const c_char,
    col_ptrs: *const *const f64,
    n_params: usize,
    param_names: *const *const c_char,
    param_vals: *const f64,
    day_end: *const i64,
    nd: usize,
    contracts: f64,
    sl_stop: f64,
    tp_stop: f64,
    fee_frac: f64,
    slip_frac: f64,
    init_cash: f64,
    trail_frac: f64,
    be_trigger_frac: f64,
    max_bars: i64,
    sizing_mode: i32,
    size_value: f64,
    entry_order_type: i32,
    entry_offset_frac: f64,
    entry_ttl: i64,
    partial_frac: f64,
    tp2_frac: f64,
    record_trades: i32,
    hi_max: *const f64,
    lo_min: *const f64,
    n_blocks: usize,
    block_size: usize,
    out_day_eq: *mut *mut f64,
    out_pnls: *mut *mut f64,
    out_entry_idx: *mut *mut i64,
    out_exit_idx: *mut *mut i64,
    out_epx: *mut *mut f64,
    out_xpx: *mut *mut f64,
    out_side: *mut *mut i32,
    out_reason: *mut *mut i32,
    out_nt: *mut i64,
    out_dd: *mut f64,
    out_dur: *mut i64,
    out_cap: *mut usize,
    err: *mut u8,
    err_cap: usize,
) -> i32 {
    let get_expr = |p: *const u8, len: usize| -> Result<String, String> {
        if p.is_null() || len == 0 {
            return Ok(String::new());
        }
        std::str::from_utf8(slice::from_raw_parts(p, len))
            .map(|s| s.to_string())
            .map_err(|_| "invalid UTF-8 rule".to_string())
    };
    let exprs = match (
        get_expr(le_ptr, le_len),
        get_expr(lx_ptr, lx_len),
        get_expr(se_ptr, se_len),
        get_expr(sx_ptr, sx_len),
    ) {
        (Ok(a), Ok(b), Ok(c), Ok(d)) => [a, b, c, d],
        (Err(e), _, _, _) | (_, Err(e), _, _) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
            set_err(err, err_cap, &e);
            return 1;
        }
    };
    let mut cols_names = Vec::with_capacity(n_cols);
    let mut col_arrays: Vec<&[f64]> = Vec::with_capacity(n_cols);
    let names_c = if n_cols > 0 {
        slice::from_raw_parts(col_names, n_cols)
    } else {
        &[]
    };
    let ptrs = if n_cols > 0 {
        slice::from_raw_parts(col_ptrs, n_cols)
    } else {
        &[]
    };
    for i in 0..n_cols {
        match cstr(names_c[i]) {
            Ok(s) => cols_names.push(s),
            Err(e) => {
                set_err(err, err_cap, &e);
                return 1;
            }
        }
        if ptrs[i].is_null() {
            set_err(err, err_cap, "null column pointer");
            return 1;
        }
        col_arrays.push(slice::from_raw_parts(ptrs[i], n));
    }
    let mut pnames = Vec::with_capacity(n_params);
    let pnames_c = if n_params > 0 {
        slice::from_raw_parts(param_names, n_params)
    } else {
        &[]
    };
    for p in pnames_c {
        match cstr(*p) {
            Ok(s) => pnames.push(s),
            Err(e) => {
                set_err(err, err_cap, &e);
                return 1;
            }
        }
    }
    let pvals: Vec<f64> = if n_params > 0 {
        slice::from_raw_parts(param_vals, n_params).to_vec()
    } else {
        Vec::new()
    };
    let de = slice_i64(day_end, nd);
    let precomputed = if hi_max.is_null() || lo_min.is_null() || n_blocks == 0 {
        None
    } else {
        Some((
            slice::from_raw_parts(hi_max, n_blocks),
            slice::from_raw_parts(lo_min, n_blocks),
            block_size,
        ))
    };
    match run_strategy_core(
        &exprs,
        &cols_names,
        &col_arrays,
        n,
        &pnames,
        &pvals,
        de,
        contracts,
        sl_stop,
        tp_stop,
        fee_frac,
        slip_frac,
        init_cash,
        trail_frac,
        be_trigger_frac,
        max_bars,
        sizing_mode,
        size_value,
        entry_order_type,
        entry_offset_frac,
        entry_ttl,
        partial_frac,
        tp2_frac,
        record_trades != 0,
        precomputed,
        None,
        None,
    ) {
        Ok(o) => {
            let cap = o.cap;
            let nt = o.n_trades as i64;
            let dd = o.dd;
            let dur = o.dur;
            *out_day_eq = leak_vec(o.day_eq);
            *out_pnls = leak_vec(o.pnls);
            *out_entry_idx = leak_vec(o.entry_idx);
            *out_exit_idx = leak_vec(o.exit_idx);
            *out_epx = leak_vec(o.entry_price);
            *out_xpx = leak_vec(o.exit_price);
            *out_side = leak_vec(o.side);
            *out_reason = leak_vec(o.reason);
            *out_nt = nt;
            *out_dd = dd;
            *out_dur = dur;
            *out_cap = cap;
            0
        }
        Err(e) => {
            set_err(err, err_cap, &e);
            1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_free_f64(p: *mut f64, len: usize) {
    if !p.is_null() && len > 0 {
        let _ = Vec::from_raw_parts(p, len, len);
    }
}
#[no_mangle]
pub unsafe extern "C" fn kbt_free_i64(p: *mut i64, len: usize) {
    if !p.is_null() && len > 0 {
        let _ = Vec::from_raw_parts(p, len, len);
    }
}
#[no_mangle]
pub unsafe extern "C" fn kbt_free_i32(p: *mut i32, len: usize) {
    if !p.is_null() && len > 0 {
        let _ = Vec::from_raw_parts(p, len, len);
    }
}

/// Walk-forward rolling/anchored window index pairs.
/// Returns number of pairs written, or -1 on invalid input.
#[no_mangle]
pub unsafe extern "C" fn kbt_walk_forward_splits(
    n_days: i64,
    train_days: i64,
    test_days: i64,
    anchored: i32,
    out_train_start: *mut i64,
    out_train_len: *mut i64,
    out_test_start: *mut i64,
    out_test_len: *mut i64,
    cap: usize,
) -> i64 {
    if train_days < 1 || test_days < 1 || n_days < 1 {
        return -1;
    }
    let mut count = 0usize;
    let mut test_start = train_days;
    while test_start < n_days {
        let test_end = (test_start + test_days).min(n_days);
        if test_start >= test_end {
            break;
        }
        if count >= cap {
            break;
        }
        let (ts, tl) = if anchored != 0 {
            (0, test_start)
        } else {
            (
                (test_start - train_days).max(0),
                test_start - (test_start - train_days).max(0),
            )
        };
        *out_train_start.add(count) = ts;
        *out_train_len.add(count) = tl;
        *out_test_start.add(count) = test_start;
        *out_test_len.add(count) = test_end - test_start;
        count += 1;
        test_start += test_days;
        if test_end >= n_days {
            break;
        }
    }
    count as i64
}

// ---------------------------------------------------------------------------
// Multi-symbol portfolio runner (Rust outer symbol loop + parallel execution)
// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn kbt_multi_run(
    n_symbols: usize,
    sym_n: *const usize,
    sym_ncols: *const usize,
    sym_col_names: *const *const c_char,
    sym_col_ptrs: *const *const f64,
    sym_day_end_ptrs: *const *const i64,
    sym_day_end_lens: *const usize,
    le_ptr: *const u8,
    le_len: usize,
    lx_ptr: *const u8,
    lx_len: usize,
    se_ptr: *const u8,
    se_len: usize,
    sx_ptr: *const u8,
    sx_len: usize,
    n_params: usize,
    param_names: *const *const c_char,
    param_vals: *const f64,
    weights: *const f64,
    contracts: f64,
    init_cash: f64,
    max_bars: i64,
    sizing_mode: i32,
    size_value: f64,
    entry_order_type: i32,
    entry_ttl: i64,
    partial_frac: f64,
    sl_sym: *const f64,
    tp_sym: *const f64,
    fee_sym: *const f64,
    slip_sym: *const f64,
    trail_sym: *const f64,
    be_sym: *const f64,
    off_sym: *const f64,
    tp2_sym: *const f64,
    record_trades: i32,
    out_day_eq: *mut *mut f64,
    out_pnls: *mut *mut f64,
    out_entry_idx: *mut *mut i64,
    out_exit_idx: *mut *mut i64,
    out_epx: *mut *mut f64,
    out_xpx: *mut *mut f64,
    out_side: *mut *mut i32,
    out_reason: *mut *mut i32,
    out_sym_nt: *mut *mut i64,
    out_nt: *mut i64,
    out_dd: *mut f64,
    out_dur: *mut i64,
    out_cap: *mut usize,
    out_nd: *mut usize,
    err: *mut u8,
    err_cap: usize,
) -> i32 {
    if n_symbols == 0 {
        set_err(err, err_cap, "no symbols");
        return 1;
    }
    let get_expr = |p: *const u8, len: usize| -> Result<String, String> {
        if p.is_null() || len == 0 {
            return Ok(String::new());
        }
        std::str::from_utf8(slice::from_raw_parts(p, len))
            .map(|s| s.to_string())
            .map_err(|_| "invalid UTF-8 rule".to_string())
    };
    let exprs = match (
        get_expr(le_ptr, le_len),
        get_expr(lx_ptr, lx_len),
        get_expr(se_ptr, se_len),
        get_expr(sx_ptr, sx_len),
    ) {
        (Ok(a), Ok(b), Ok(c), Ok(d)) => [a, b, c, d],
        (Err(e), _, _, _) | (_, Err(e), _, _) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
            set_err(err, err_cap, &e);
            return 1;
        }
    };
    let mut pnames = Vec::with_capacity(n_params);
    let pnames_c = if n_params > 0 {
        slice::from_raw_parts(param_names, n_params)
    } else {
        &[]
    };
    for p in pnames_c {
        match cstr(*p) {
            Ok(s) => pnames.push(s),
            Err(e) => {
                set_err(err, err_cap, &e);
                return 1;
            }
        }
    }
    let pvals: Vec<f64> = if n_params > 0 {
        slice::from_raw_parts(param_vals, n_params).to_vec()
    } else {
        Vec::new()
    };
    let ns = slice::from_raw_parts(sym_n, n_symbols);
    let ncs = slice::from_raw_parts(sym_ncols, n_symbols);
    let de_ptrs = slice::from_raw_parts(sym_day_end_ptrs, n_symbols);
    let de_lens = slice::from_raw_parts(sym_day_end_lens, n_symbols);
    let mut total_cols = 0usize;
    for s in 0..n_symbols {
        total_cols += ncs[s];
    }
    let names_flat = if total_cols > 0 {
        slice::from_raw_parts(sym_col_names, total_cols)
    } else {
        &[]
    };
    let ptrs_flat = if total_cols > 0 {
        slice::from_raw_parts(sym_col_ptrs, total_cols)
    } else {
        &[]
    };
    let mut sym_names: Vec<Vec<String>> = Vec::with_capacity(n_symbols);
    let mut sym_cols: Vec<Vec<&[f64]>> = Vec::with_capacity(n_symbols);
    let mut sym_de: Vec<&[i64]> = Vec::with_capacity(n_symbols);
    let mut off = 0usize;
    for s in 0..n_symbols {
        let n = ns[s];
        let nc = ncs[s];
        let mut names = Vec::with_capacity(nc);
        let mut cols = Vec::with_capacity(nc);
        for c in 0..nc {
            match cstr(names_flat[off + c]) {
                Ok(nm) => names.push(nm),
                Err(e) => {
                    set_err(err, err_cap, &e);
                    return 1;
                }
            }
            if ptrs_flat[off + c].is_null() {
                set_err(err, err_cap, "null column pointer");
                return 1;
            }
            cols.push(slice::from_raw_parts(ptrs_flat[off + c], n));
        }
        off += nc;
        if de_ptrs[s].is_null() {
            set_err(err, err_cap, "null day_end pointer");
            return 1;
        }
        sym_names.push(names);
        sym_cols.push(cols);
        sym_de.push(slice::from_raw_parts(de_ptrs[s], de_lens[s]));
    }
    let sl_s = slice_f64(sl_sym, n_symbols);
    let tp_s = slice_f64(tp_sym, n_symbols);
    let fee_s = slice_f64(fee_sym, n_symbols);
    let slip_s = slice_f64(slip_sym, n_symbols);
    let trail_s = slice_f64(trail_sym, n_symbols);
    let be_s = slice_f64(be_sym, n_symbols);
    let off_s = slice_f64(off_sym, n_symbols);
    let tp2_s = slice_f64(tp2_sym, n_symbols);
    let w_raw = slice_f64(weights, n_symbols);
    let w_sum: f64 = w_raw.iter().sum();
    if !(w_sum > 0.0) {
        set_err(err, err_cap, "weights must sum to a positive value");
        return 1;
    }
    let wts: Vec<f64> = w_raw.iter().map(|v| v / w_sum).collect();

    // run each symbol concurrently in Rust scoped threads
    let results: Vec<Result<StrategyOutput, String>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_symbols);
        for s in 0..n_symbols {
            let names = &sym_names[s];
            let cols = &sym_cols[s];
            let de = sym_de[s];
            let n = ns[s];
            let exprs_ref = &exprs;
            let pnames_ref = &pnames;
            let pvals_ref = &pvals;
            let sl = sl_s[s];
            let tp = tp_s[s];
            let fee = fee_s[s];
            let slip = slip_s[s];
            let trail = trail_s[s];
            let be = be_s[s];
            let offv = off_s[s];
            let tp2 = tp2_s[s];
            handles.push(scope.spawn(move || -> Result<StrategyOutput, String> {
                if cols.len() < 4 {
                    return Err("open/high/low/close columns required".into());
                }
                let (hi, lo) = block_summary(cols[1], cols[2], 128);
                run_strategy_core(
                    exprs_ref,
                    names,
                    cols,
                    n,
                    pnames_ref,
                    pvals_ref,
                    de,
                    contracts,
                    sl,
                    tp,
                    fee,
                    slip,
                    init_cash,
                    trail,
                    be,
                    max_bars,
                    sizing_mode,
                    size_value,
                    entry_order_type,
                    offv,
                    entry_ttl,
                    partial_frac,
                    tp2,
                    record_trades != 0,
                    Some((&hi, &lo, 128)),
                    None,
                    None,
                )
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err("worker panicked".into())))
            .collect()
    });
    let mut outs: Vec<StrategyOutput> = Vec::with_capacity(n_symbols);
    for r in results {
        match r {
            Ok(o) => outs.push(o),
            Err(e) => {
                set_err(err, err_cap, &e);
                return 1;
            }
        }
    }
    let nd = outs[0].day_eq.len();
    if outs.iter().any(|o| o.day_eq.len() != nd) {
        set_err(
            err,
            err_cap,
            "multi-symbol runs must share the same number of trading days",
        );
        return 1;
    }
    if nd == 0 {
        set_err(err, err_cap, "empty day_end");
        return 1;
    }
    // combined weighted portfolio equity
    let mut port_d = vec![0.0f64; nd];
    let mut ret_buf = vec![0.0f64; nd];
    for (s, o) in outs.iter().enumerate() {
        let norm: Vec<f64> = o.day_eq.iter().map(|v| v / init_cash).collect();
        crate::simd::daily_returns(&norm, 1.0, &mut ret_buf);
        let w = wts[s];
        for i in 0..nd {
            port_d[i] += ret_buf[i] * w;
        }
    }
    let mut port_eq = vec![0.0f64; nd];
    let mut cum = 1.0f64;
    for i in 0..nd {
        cum *= 1.0 + port_d[i];
        port_eq[i] = cum;
    }
    if port_eq[0] != 0.0 && !port_eq[0].is_nan() {
        let base = port_eq[0];
        for v in port_eq.iter_mut() {
            *v /= base;
        }
    }
    let dd = crate::metrics::max_drawdown(&port_eq);
    let dur = crate::metrics::drawdown_duration(&port_eq);
    let total_nt: usize = outs.iter().map(|o| o.n_trades).sum();
    let mut pnls = Vec::with_capacity(total_nt);
    let rt = record_trades != 0;
    let mut te = Vec::with_capacity(if rt { total_nt } else { 0 });
    let mut tx = Vec::with_capacity(if rt { total_nt } else { 0 });
    let mut ep = Vec::with_capacity(if rt { total_nt } else { 0 });
    let mut xp = Vec::with_capacity(if rt { total_nt } else { 0 });
    let mut sd = Vec::with_capacity(if rt { total_nt } else { 0 });
    let mut rs = Vec::with_capacity(if rt { total_nt } else { 0 });
    let mut sym_nt = Vec::with_capacity(n_symbols);
    for o in &outs {
        let k = o.n_trades;
        sym_nt.push(k as i64);
        pnls.extend_from_slice(&o.pnls[..k]);
        if rt {
            te.extend_from_slice(&o.entry_idx[..k]);
            tx.extend_from_slice(&o.exit_idx[..k]);
            ep.extend_from_slice(&o.entry_price[..k]);
            xp.extend_from_slice(&o.exit_price[..k]);
            sd.extend_from_slice(&o.side[..k]);
            rs.extend_from_slice(&o.reason[..k]);
        }
    }
    *out_day_eq = leak_vec(port_eq);
    *out_pnls = leak_vec(pnls);
    *out_entry_idx = leak_vec(te);
    *out_exit_idx = leak_vec(tx);
    *out_epx = leak_vec(ep);
    *out_xpx = leak_vec(xp);
    *out_side = leak_vec(sd);
    *out_reason = leak_vec(rs);
    *out_sym_nt = leak_vec(sym_nt);
    *out_nt = total_nt as i64;
    *out_dd = dd;
    *out_dur = dur;
    *out_cap = total_nt;
    *out_nd = nd;
    0
}

// ---------------------------------------------------------------------------
// Parallel walk-forward optimisation (Rust outer windows/combos loop)
// ---------------------------------------------------------------------------
#[inline]
fn round4(x: f64) -> Option<f64> {
    if x.is_finite() {
        Some((x * 10000.0).round_ties_even() / 10000.0)
    } else {
        None
    }
}

struct ObjectiveScratch {
    norm: Vec<f64>,
    ret: Vec<f64>,
}

impl ObjectiveScratch {
    fn new() -> Self {
        Self {
            norm: Vec::new(),
            ret: Vec::new(),
        }
    }
    fn objective(
        &mut self,
        code: i32,
        day_eq_raw: &[f64],
        pnls: &[f64],
        dd_kernel: f64,
        n_trades: usize,
        init_cash: f64,
    ) -> Option<f64> {
        if day_eq_raw.is_empty() {
            return None;
        }
        self.norm.clear();
        self.norm.extend(day_eq_raw.iter().map(|v| v / init_cash));
        self.ret.resize(self.norm.len(), 0.0);
        crate::metrics::daily_returns(&self.norm, 1.0, &mut self.ret);
        let v = match code {
            0 => crate::metrics::sharpe(&self.ret, 252.0, 0.0),
            1 => crate::metrics::total_return(&self.norm),
            2 => crate::metrics::profit_factor(pnls),
            3 => crate::metrics::calmar(&self.norm, 252.0),
            4 => crate::metrics::sortino(&self.ret, 252.0),
            5 => dd_kernel,
            6 => n_trades as f64,
            _ => return None,
        };
        round4(v)
    }
}

fn median_slice(x: &[f64]) -> f64 {
    if x.is_empty() {
        return f64::NAN;
    }
    if x.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let mut v = x.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn slice_bounds(
    day_end: &[i64],
    d0: i64,
    d1_excl: i64,
    n: usize,
) -> Result<(usize, usize), String> {
    if d0 < 0 || d1_excl <= d0 || d1_excl as usize > day_end.len() {
        return Err("invalid walk-forward window day range".into());
    }
    let d1 = (d1_excl - 1) as usize;
    let start = if d0 == 0 {
        0usize
    } else {
        (day_end[(d0 - 1) as usize] + 1) as usize
    };
    let end = (day_end[d1] + 1) as usize;
    if start > end || end > n {
        return Err("invalid walk-forward bar slice".into());
    }
    Ok((start, end))
}

#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn kbt_walk_forward_run(
    n: usize,
    n_cols: usize,
    col_names: *const *const c_char,
    col_ptrs: *const *const f64,
    day_end: *const i64,
    nd: usize,
    n_windows: usize,
    w_train_start: *const i64,
    w_train_len: *const i64,
    w_test_start: *const i64,
    w_test_len: *const i64,
    n_combos: usize,
    n_params: usize,
    param_names: *const *const c_char,
    param_vals: *const f64,
    le_ptr: *const u8,
    le_len: usize,
    lx_ptr: *const u8,
    lx_len: usize,
    se_ptr: *const u8,
    se_len: usize,
    sx_ptr: *const u8,
    sx_len: usize,
    contracts: f64,
    init_cash: f64,
    max_bars: i64,
    sizing_mode: i32,
    size_value: f64,
    entry_order_type: i32,
    entry_ttl: i64,
    partial_frac: f64,
    sl_c: *const f64,
    sl_s: *const f64,
    tp_c: *const f64,
    tp_s: *const f64,
    fee_c: *const f64,
    fee_s: *const f64,
    slip_c: *const f64,
    slip_s: *const f64,
    trail_c: *const f64,
    trail_s: *const f64,
    be_c: *const f64,
    be_s: *const f64,
    off_c: *const f64,
    off_s: *const f64,
    tp2_c: *const f64,
    tp2_s: *const f64,
    objective: i32,
    workers: usize,
    out_selected: *mut i64,
    out_train_obj: *mut f64,
    out_test_ret: *mut f64,
    out_test_sharpe: *mut f64,
    out_test_trades: *mut i64,
    out_combined: *mut *mut f64,
    out_combined_len: *mut usize,
    err: *mut u8,
    err_cap: usize,
) -> i32 {
    let get_expr = |p: *const u8, len: usize| -> Result<String, String> {
        if p.is_null() || len == 0 {
            return Ok(String::new());
        }
        std::str::from_utf8(slice::from_raw_parts(p, len))
            .map(|s| s.to_string())
            .map_err(|_| "invalid UTF-8 rule".to_string())
    };
    let exprs = match (
        get_expr(le_ptr, le_len),
        get_expr(lx_ptr, lx_len),
        get_expr(se_ptr, se_len),
        get_expr(sx_ptr, sx_len),
    ) {
        (Ok(a), Ok(b), Ok(c), Ok(d)) => [a, b, c, d],
        (Err(e), _, _, _) | (_, Err(e), _, _) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
            set_err(err, err_cap, &e);
            return 1;
        }
    };
    let mut names = Vec::with_capacity(n_cols);
    let mut full_cols: Vec<&[f64]> = Vec::with_capacity(n_cols);
    let names_c = if n_cols > 0 {
        slice::from_raw_parts(col_names, n_cols)
    } else {
        &[]
    };
    let ptrs = if n_cols > 0 {
        slice::from_raw_parts(col_ptrs, n_cols)
    } else {
        &[]
    };
    for i in 0..n_cols {
        match cstr(names_c[i]) {
            Ok(s) => names.push(s),
            Err(e) => {
                set_err(err, err_cap, &e);
                return 1;
            }
        }
        if ptrs[i].is_null() {
            set_err(err, err_cap, "null column pointer");
            return 1;
        }
        full_cols.push(slice::from_raw_parts(ptrs[i], n));
    }
    if full_cols.len() < 4 {
        set_err(err, err_cap, "open/high/low/close columns required");
        return 1;
    }
    let mut pnames = Vec::with_capacity(n_params);
    let pnames_c = if n_params > 0 {
        slice::from_raw_parts(param_names, n_params)
    } else {
        &[]
    };
    for p in pnames_c {
        match cstr(*p) {
            Ok(s) => pnames.push(s),
            Err(e) => {
                set_err(err, err_cap, &e);
                return 1;
            }
        }
    }
    let pvals_all = slice_f64(param_vals, n_combos * n_params);
    let de_full = slice_i64(day_end, nd);
    let tr_s = slice_i64(w_train_start, n_windows);
    let tr_l = slice_i64(w_train_len, n_windows);
    let te_s = slice_i64(w_test_start, n_windows);
    let te_l = slice_i64(w_test_len, n_windows);
    let slc = slice_f64(sl_c, n_combos);
    let sls = slice_f64(sl_s, n_combos);
    let tpc = slice_f64(tp_c, n_combos);
    let tps = slice_f64(tp_s, n_combos);
    let fec = slice_f64(fee_c, n_combos);
    let fes = slice_f64(fee_s, n_combos);
    let sic = slice_f64(slip_c, n_combos);
    let sis = slice_f64(slip_s, n_combos);
    let trc = slice_f64(trail_c, n_combos);
    let trs = slice_f64(trail_s, n_combos);
    let bec = slice_f64(be_c, n_combos);
    let bes = slice_f64(be_s, n_combos);
    let ofc = slice_f64(off_c, n_combos);
    let ofs = slice_f64(off_s, n_combos);
    let t2c = slice_f64(tp2_c, n_combos);
    let t2s = slice_f64(tp2_s, n_combos);
    if n_combos == 0 {
        set_err(err, err_cap, "empty parameter grid");
        return 1;
    }
    let full_med = median_slice(full_cols[3]);
    let mut combined: Vec<f64> = Vec::new();

    for w in 0..n_windows {
        let (tr_start, tr_end) = match slice_bounds(de_full, tr_s[w], tr_s[w] + tr_l[w], n) {
            Ok(v) => v,
            Err(e) => {
                set_err(err, err_cap, &e);
                return 1;
            }
        };
        let (te_start, te_end) = match slice_bounds(de_full, te_s[w], te_s[w] + te_l[w], n) {
            Ok(v) => v,
            Err(e) => {
                set_err(err, err_cap, &e);
                return 1;
            }
        };
        let tr_cols: Vec<&[f64]> = full_cols.iter().map(|c| &c[tr_start..tr_end]).collect();
        let tr_de: Vec<i64> = de_full[tr_s[w] as usize..(tr_s[w] + tr_l[w]) as usize]
            .iter()
            .map(|&v| v - tr_start as i64)
            .collect();
        let mut med_tr = median_slice(tr_cols[3]);
        if !(med_tr.is_finite() && med_tr > 0.0) {
            med_tr = full_med;
        }
        let (tr_hi, tr_lo) = block_summary(tr_cols[1], tr_cols[2], 128);
        let (tr_static, tr_prepared) = match precompute_static_rules(
            &exprs,
            &names,
            &tr_cols,
            &pnames,
            tr_end - tr_start,
            n_params,
        ) {
            Ok(b) => b,
            Err(e) => {
                set_err(err, err_cap, &e);
                return 1;
            }
        };
        let tr_static_refs: [Option<&[u64]>; 4] = [
            tr_static[0].as_deref(),
            tr_static[1].as_deref(),
            tr_static[2].as_deref(),
            tr_static[3].as_deref(),
        ];

        // parallel combos via Rust scoped worker pool
        let results: Vec<Mutex<Result<Option<f64>, String>>> =
            (0..n_combos).map(|_| Mutex::new(Ok(None))).collect();
        let next = AtomicUsize::new(0);
        let nw = if workers == 0 {
            1
        } else {
            workers.min(n_combos).max(1)
        };
        let eval_combo =
            |k: usize, scratch: &mut ObjectiveScratch| -> Result<Option<f64>, String> {
                let pv = if n_params > 0 {
                    &pvals_all[k * n_params..(k + 1) * n_params]
                } else {
                    &[][..]
                };
                let sl = slc[k] + sls[k] / med_tr;
                let tp = tpc[k] + tps[k] / med_tr;
                let fee = fec[k] + fes[k] / med_tr;
                let slip = sic[k] + sis[k] / med_tr;
                let trail = trc[k] + trs[k] / med_tr;
                let be = bec[k] + bes[k] / med_tr;
                let offv = ofc[k] + ofs[k] / med_tr;
                let tp2 = t2c[k] + t2s[k] / med_tr;
                let o = run_strategy_core(
                    &exprs,
                    &names,
                    &tr_cols,
                    tr_end - tr_start,
                    &pnames,
                    pv,
                    &tr_de,
                    contracts,
                    sl,
                    tp,
                    fee,
                    slip,
                    init_cash,
                    trail,
                    be,
                    max_bars,
                    sizing_mode,
                    size_value,
                    entry_order_type,
                    offv,
                    entry_ttl,
                    partial_frac,
                    tp2,
                    false,
                    Some((&tr_hi, &tr_lo, 128)),
                    Some(&tr_static_refs),
                    Some(&tr_prepared),
                )?;
                Ok(scratch.objective(objective, &o.day_eq, &o.pnls, o.dd, o.n_trades, init_cash))
            };
        if nw <= 1 {
            let mut scratch = ObjectiveScratch::new();
            for k in 0..n_combos {
                let mut slot = results[k].lock().unwrap();
                *slot = eval_combo(k, &mut scratch);
            }
        } else {
            std::thread::scope(|scope| {
                for _ in 0..nw {
                    let results_ref = &results;
                    let next_ref = &next;
                    let eval_ref = &eval_combo;
                    scope.spawn(move || {
                        let mut scratch = ObjectiveScratch::new();
                        loop {
                            let k = next_ref.fetch_add(1, Ordering::Relaxed);
                            if k >= n_combos {
                                break;
                            }
                            let outcome = eval_ref(k, &mut scratch);
                            *results_ref[k].lock().unwrap() = outcome;
                        }
                    });
                }
            });
        }
        let mut vals: Vec<Option<f64>> = Vec::with_capacity(n_combos);
        for slot in &results {
            match &*slot.lock().unwrap() {
                Ok(v) => vals.push(*v),
                Err(e) => {
                    set_err(err, err_cap, e);
                    return 1;
                }
            }
        }
        let mut best_idx = 0usize;
        let mut best_val: Option<f64> = vals[0];
        for k in 1..n_combos {
            let v = vals[k];
            let better = match (best_val, v) {
                (None, Some(_)) => true,
                (Some(b), Some(x)) => x > b,
                _ => false,
            };
            if better {
                best_idx = k;
                best_val = v;
            }
        }
        // test on selected combo using test-slice median
        let te_cols: Vec<&[f64]> = full_cols.iter().map(|c| &c[te_start..te_end]).collect();
        let te_de: Vec<i64> = de_full[te_s[w] as usize..(te_s[w] + te_l[w]) as usize]
            .iter()
            .map(|&v| v - te_start as i64)
            .collect();
        let mut med_te = median_slice(te_cols[3]);
        if !(med_te.is_finite() && med_te > 0.0) {
            med_te = full_med;
        }
        let (te_hi, te_lo) = block_summary(te_cols[1], te_cols[2], 128);
        let (te_static, te_prepared) = match precompute_static_rules(
            &exprs,
            &names,
            &te_cols,
            &pnames,
            te_end - te_start,
            n_params,
        ) {
            Ok(b) => b,
            Err(e) => {
                set_err(err, err_cap, &e);
                return 1;
            }
        };
        let te_static_refs: [Option<&[u64]>; 4] = [
            te_static[0].as_deref(),
            te_static[1].as_deref(),
            te_static[2].as_deref(),
            te_static[3].as_deref(),
        ];
        let k = best_idx;
        let pv = if n_params > 0 {
            &pvals_all[k * n_params..(k + 1) * n_params]
        } else {
            &[][..]
        };
        let sl = slc[k] + sls[k] / med_te;
        let tp = tpc[k] + tps[k] / med_te;
        let fee = fec[k] + fes[k] / med_te;
        let slip = sic[k] + sis[k] / med_te;
        let trail = trc[k] + trs[k] / med_te;
        let be = bec[k] + bes[k] / med_te;
        let offv = ofc[k] + ofs[k] / med_te;
        let tp2 = t2c[k] + t2s[k] / med_te;
        let test_out = match run_strategy_core(
            &exprs,
            &names,
            &te_cols,
            te_end - te_start,
            &pnames,
            pv,
            &te_de,
            contracts,
            sl,
            tp,
            fee,
            slip,
            init_cash,
            trail,
            be,
            max_bars,
            sizing_mode,
            size_value,
            entry_order_type,
            offv,
            entry_ttl,
            partial_frac,
            tp2,
            false,
            Some((&te_hi, &te_lo, 128)),
            Some(&te_static_refs),
            Some(&te_prepared),
        ) {
            Ok(o) => o,
            Err(e) => {
                set_err(err, err_cap, &e);
                return 1;
            }
        };
        let test_norm: Vec<f64> = test_out.day_eq.iter().map(|v| v / init_cash).collect();
        let test_ret = round4(crate::metrics::total_return(&test_norm));
        let mut test_rets = vec![0.0f64; test_norm.len()];
        crate::metrics::daily_returns(&test_norm, 1.0, &mut test_rets);
        let test_sharpe = round4(crate::metrics::sharpe(&test_rets, 252.0, 0.0));
        *out_selected.add(w) = k as i64;
        *out_train_obj.add(w) = best_val.unwrap_or(f64::NAN);
        *out_test_ret.add(w) = test_ret.unwrap_or(f64::NAN);
        *out_test_sharpe.add(w) = test_sharpe.unwrap_or(f64::NAN);
        *out_test_trades.add(w) = test_out.n_trades as i64;
        if !combined.is_empty() {
            let start_val = *combined.last().unwrap();
            if test_norm[0] != 0.0 && !test_norm[0].is_nan() {
                let scale = start_val / test_norm[0];
                for v in &test_norm {
                    combined.push(*v * scale);
                }
            } else {
                combined.extend_from_slice(&test_norm);
            }
        } else {
            combined.extend_from_slice(&test_norm);
        }
    }
    if combined.is_empty() {
        *out_combined = std::ptr::null_mut();
        *out_combined_len = 0;
    } else {
        *out_combined_len = combined.len();
        *out_combined = leak_vec(combined);
    }
    0
}

// ---------------------------------------------------------------------------
// Generic parallel strategy sweep (single-symbol, arbitrary rules/features)
// ---------------------------------------------------------------------------
pub struct StrategySweepItem {
    pub day_eq: Vec<f64>,
    pub pnls: Vec<f64>,
    pub n_trades: usize,
    pub dd: f64,
    pub dur: i64,
}

pub struct StrategySweepHandle {
    pub items: Vec<StrategySweepItem>,
}

fn precompute_static_rules(
    exprs: &[String; 4],
    names: &[String],
    cols: &[&[f64]],
    pnames: &[String],
    n: usize,
    n_params: usize,
) -> Result<([Option<Vec<u64>>; 4], [Option<rules::PreparedRule>; 4]), String> {
    let mut bits: [Option<Vec<u64>>; 4] = [None, None, None, None];
    let mut prepared: [Option<rules::PreparedRule>; 4] = [None, None, None, None];
    let zeros = vec![0.0f64; n_params];
    for idx in 0..4 {
        let expr = &exprs[idx];
        if expr.is_empty() {
            bits[idx] = Some(vec![0u64; (n + 63) / 64]);
            continue;
        }
        let pr = rules::prepare_rule(expr, names, pnames)?;
        if pr.used_params().is_empty() {
            bits[idx] = Some(rules::eval_prepared_bits(&pr, cols, &zeros, n)?);
        }
        prepared[idx] = Some(pr);
    }
    Ok((bits, prepared))
}

#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn kbt_strategy_sweep_run(
    n: usize,
    n_cols: usize,
    col_names: *const *const c_char,
    col_ptrs: *const *const f64,
    day_end: *const i64,
    nd: usize,
    n_combos: usize,
    n_params: usize,
    param_names: *const *const c_char,
    param_vals: *const f64,
    le_ptr: *const u8,
    le_len: usize,
    lx_ptr: *const u8,
    lx_len: usize,
    se_ptr: *const u8,
    se_len: usize,
    sx_ptr: *const u8,
    sx_len: usize,
    contracts: f64,
    init_cash: f64,
    max_bars: i64,
    sizing_mode: i32,
    size_value: f64,
    entry_order_type: i32,
    entry_ttl: i64,
    partial_frac: f64,
    sl_c: *const f64,
    sl_s: *const f64,
    tp_c: *const f64,
    tp_s: *const f64,
    fee_c: *const f64,
    fee_s: *const f64,
    slip_c: *const f64,
    slip_s: *const f64,
    trail_c: *const f64,
    trail_s: *const f64,
    be_c: *const f64,
    be_s: *const f64,
    off_c: *const f64,
    off_s: *const f64,
    tp2_c: *const f64,
    tp2_s: *const f64,
    med_close: f64,
    workers: usize,
    err: *mut u8,
    err_cap: usize,
) -> *mut StrategySweepHandle {
    let get_expr = |p: *const u8, len: usize| -> Result<String, String> {
        if p.is_null() || len == 0 {
            return Ok(String::new());
        }
        std::str::from_utf8(slice::from_raw_parts(p, len))
            .map(|s| s.to_string())
            .map_err(|_| "invalid UTF-8 rule".to_string())
    };
    let exprs = match (
        get_expr(le_ptr, le_len),
        get_expr(lx_ptr, lx_len),
        get_expr(se_ptr, se_len),
        get_expr(sx_ptr, sx_len),
    ) {
        (Ok(a), Ok(b), Ok(c), Ok(d)) => [a, b, c, d],
        (Err(e), _, _, _) | (_, Err(e), _, _) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
            set_err(err, err_cap, &e);
            return std::ptr::null_mut();
        }
    };
    let mut names = Vec::with_capacity(n_cols);
    let mut cols: Vec<&[f64]> = Vec::with_capacity(n_cols);
    let names_c = if n_cols > 0 {
        slice::from_raw_parts(col_names, n_cols)
    } else {
        &[]
    };
    let ptrs = if n_cols > 0 {
        slice::from_raw_parts(col_ptrs, n_cols)
    } else {
        &[]
    };
    for i in 0..n_cols {
        match cstr(names_c[i]) {
            Ok(s) => names.push(s),
            Err(e) => {
                set_err(err, err_cap, &e);
                return std::ptr::null_mut();
            }
        }
        if ptrs[i].is_null() {
            set_err(err, err_cap, "null column pointer");
            return std::ptr::null_mut();
        }
        cols.push(slice::from_raw_parts(ptrs[i], n));
    }
    if cols.len() < 4 {
        set_err(err, err_cap, "open/high/low/close columns required");
        return std::ptr::null_mut();
    }
    let mut pnames = Vec::with_capacity(n_params);
    let pnames_c = if n_params > 0 {
        slice::from_raw_parts(param_names, n_params)
    } else {
        &[]
    };
    for p in pnames_c {
        match cstr(*p) {
            Ok(s) => pnames.push(s),
            Err(e) => {
                set_err(err, err_cap, &e);
                return std::ptr::null_mut();
            }
        }
    }
    if n_combos == 0 {
        set_err(err, err_cap, "empty parameter grid");
        return std::ptr::null_mut();
    }
    let pvals_all = slice_f64(param_vals, n_combos * n_params);
    let de = slice_i64(day_end, nd);
    let slc = slice_f64(sl_c, n_combos);
    let sls = slice_f64(sl_s, n_combos);
    let tpc = slice_f64(tp_c, n_combos);
    let tps = slice_f64(tp_s, n_combos);
    let fec = slice_f64(fee_c, n_combos);
    let fes = slice_f64(fee_s, n_combos);
    let sic = slice_f64(slip_c, n_combos);
    let sis = slice_f64(slip_s, n_combos);
    let trc = slice_f64(trail_c, n_combos);
    let trs = slice_f64(trail_s, n_combos);
    let bec = slice_f64(be_c, n_combos);
    let bes = slice_f64(be_s, n_combos);
    let ofc = slice_f64(off_c, n_combos);
    let ofs = slice_f64(off_s, n_combos);
    let t2c = slice_f64(tp2_c, n_combos);
    let t2s = slice_f64(tp2_s, n_combos);
    let (hi, lo) = block_summary(cols[1], cols[2], 128);
    let (static_bits, prepared_rules) =
        match precompute_static_rules(&exprs, &names, &cols, &pnames, n, n_params) {
            Ok(b) => b,
            Err(e) => {
                set_err(err, err_cap, &e);
                return std::ptr::null_mut();
            }
        };
    let static_refs: [Option<&[u64]>; 4] = [
        static_bits[0].as_deref(),
        static_bits[1].as_deref(),
        static_bits[2].as_deref(),
        static_bits[3].as_deref(),
    ];
    let results: Vec<Mutex<Result<StrategySweepItem, String>>> = (0..n_combos)
        .map(|_| Mutex::new(Err("unset".into())))
        .collect();
    let next = AtomicUsize::new(0);
    let nw = if workers == 0 {
        1
    } else {
        workers.min(n_combos).max(1)
    };
    let eval_combo = |k: usize| -> Result<StrategySweepItem, String> {
        let pv = if n_params > 0 {
            &pvals_all[k * n_params..(k + 1) * n_params]
        } else {
            &[][..]
        };
        let sl = slc[k] + sls[k] / med_close;
        let tp = tpc[k] + tps[k] / med_close;
        let fee = fec[k] + fes[k] / med_close;
        let slip = sic[k] + sis[k] / med_close;
        let trail = trc[k] + trs[k] / med_close;
        let be = bec[k] + bes[k] / med_close;
        let offv = ofc[k] + ofs[k] / med_close;
        let tp2 = t2c[k] + t2s[k] / med_close;
        let o = run_strategy_core(
            &exprs,
            &names,
            &cols,
            n,
            &pnames,
            pv,
            de,
            contracts,
            sl,
            tp,
            fee,
            slip,
            init_cash,
            trail,
            be,
            max_bars,
            sizing_mode,
            size_value,
            entry_order_type,
            offv,
            entry_ttl,
            partial_frac,
            tp2,
            false,
            Some((&hi, &lo, 128)),
            Some(&static_refs),
            Some(&prepared_rules),
        )?;
        let day_eq: Vec<f64> = o.day_eq.iter().map(|v| v / init_cash).collect();
        Ok(StrategySweepItem {
            day_eq,
            pnls: o.pnls[..o.n_trades].to_vec(),
            n_trades: o.n_trades,
            dd: o.dd,
            dur: o.dur,
        })
    };
    if nw <= 1 {
        for k in 0..n_combos {
            *results[k].lock().unwrap() = eval_combo(k);
        }
    } else {
        std::thread::scope(|scope| {
            for _ in 0..nw {
                let results_ref = &results;
                let next_ref = &next;
                let eval_ref = &eval_combo;
                scope.spawn(move || loop {
                    let k = next_ref.fetch_add(1, Ordering::Relaxed);
                    if k >= n_combos {
                        break;
                    }
                    *results_ref[k].lock().unwrap() = eval_ref(k);
                });
            }
        });
    }
    let mut items = Vec::with_capacity(n_combos);
    for slot in results {
        match slot.into_inner().unwrap() {
            Ok(item) => items.push(item),
            Err(e) => {
                set_err(err, err_cap, &e);
                return std::ptr::null_mut();
            }
        }
    }
    Box::into_raw(Box::new(StrategySweepHandle { items }))
}

#[no_mangle]
pub unsafe extern "C" fn kbt_strategy_sweep_len(h: *const StrategySweepHandle) -> usize {
    if h.is_null() {
        return 0;
    }
    let hh = &*h;
    hh.items.len()
}

#[no_mangle]
pub unsafe extern "C" fn kbt_strategy_sweep_meta(
    h: *const StrategySweepHandle,
    idx: usize,
    out_nt: *mut i64,
    out_dd: *mut f64,
    out_dur: *mut i64,
) {
    if h.is_null() {
        return;
    }
    let hh = &*h;
    let it = &hh.items[idx];
    *out_nt = it.n_trades as i64;
    *out_dd = it.dd;
    *out_dur = it.dur;
}

#[no_mangle]
pub unsafe extern "C" fn kbt_strategy_sweep_copy_day_eq(
    h: *const StrategySweepHandle,
    idx: usize,
    out: *mut f64,
) {
    if h.is_null() {
        return;
    }
    let hh = &*h;
    let it = &hh.items[idx];
    std::ptr::copy_nonoverlapping(it.day_eq.as_ptr(), out, it.day_eq.len());
}

#[no_mangle]
pub unsafe extern "C" fn kbt_strategy_sweep_copy_pnls(
    h: *const StrategySweepHandle,
    idx: usize,
    out: *mut f64,
    cap: usize,
) -> usize {
    if h.is_null() {
        return 0;
    }
    let hh = &*h;
    let it = &hh.items[idx];
    let k = it.pnls.len().min(cap);
    std::ptr::copy_nonoverlapping(it.pnls.as_ptr(), out, k);
    k
}

#[no_mangle]
pub unsafe extern "C" fn kbt_strategy_sweep_day_eq_ptr(
    h: *const StrategySweepHandle,
    idx: usize,
) -> *const f64 {
    if h.is_null() {
        return std::ptr::null();
    }
    let hh = &*h;
    hh.items[idx].day_eq.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn kbt_strategy_sweep_pnls_ptr(
    h: *const StrategySweepHandle,
    idx: usize,
) -> *const f64 {
    if h.is_null() {
        return std::ptr::null();
    }
    let hh = &*h;
    hh.items[idx].pnls.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn kbt_strategy_sweep_free(h: *mut StrategySweepHandle) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

// ---------------------------------------------------------------------------
// Multi-symbol generic sweep (Rust combo loop + per-symbol simulation)
// ---------------------------------------------------------------------------
struct MultiSweepSym<'a> {
    n: usize,
    names: Vec<String>,
    cols: Vec<&'a [f64]>,
    de: &'a [i64],
    hi: Vec<f64>,
    lo: Vec<f64>,
    static_bits: [Option<Vec<u64>>; 4],
    prepared: [Option<rules::PreparedRule>; 4],
    med: f64,
}

#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn kbt_multi_sweep_run(
    n_symbols: usize,
    sym_n: *const usize,
    sym_ncols: *const usize,
    sym_col_names: *const *const c_char,
    sym_col_ptrs: *const *const f64,
    sym_day_end_ptrs: *const *const i64,
    sym_day_end_lens: *const usize,
    n_combos: usize,
    n_params: usize,
    param_names: *const *const c_char,
    param_vals: *const f64,
    le_ptr: *const u8,
    le_len: usize,
    lx_ptr: *const u8,
    lx_len: usize,
    se_ptr: *const u8,
    se_len: usize,
    sx_ptr: *const u8,
    sx_len: usize,
    weights: *const f64,
    sym_med: *const f64,
    contracts: f64,
    init_cash: f64,
    max_bars: i64,
    sizing_mode: i32,
    size_value: f64,
    entry_order_type: i32,
    entry_ttl: i64,
    partial_frac: f64,
    sl_c: *const f64,
    sl_s: *const f64,
    tp_c: *const f64,
    tp_s: *const f64,
    fee_c: *const f64,
    fee_s: *const f64,
    slip_c: *const f64,
    slip_s: *const f64,
    trail_c: *const f64,
    trail_s: *const f64,
    be_c: *const f64,
    be_s: *const f64,
    off_c: *const f64,
    off_s: *const f64,
    tp2_c: *const f64,
    tp2_s: *const f64,
    workers: usize,
    err: *mut u8,
    err_cap: usize,
) -> *mut StrategySweepHandle {
    if n_symbols == 0 {
        set_err(err, err_cap, "no symbols");
        return std::ptr::null_mut();
    }
    if n_combos == 0 {
        set_err(err, err_cap, "empty parameter grid");
        return std::ptr::null_mut();
    }
    let get_expr = |p: *const u8, len: usize| -> Result<String, String> {
        if p.is_null() || len == 0 {
            return Ok(String::new());
        }
        std::str::from_utf8(slice::from_raw_parts(p, len))
            .map(|s| s.to_string())
            .map_err(|_| "invalid UTF-8 rule".to_string())
    };
    let exprs = match (
        get_expr(le_ptr, le_len),
        get_expr(lx_ptr, lx_len),
        get_expr(se_ptr, se_len),
        get_expr(sx_ptr, sx_len),
    ) {
        (Ok(a), Ok(b), Ok(c), Ok(d)) => [a, b, c, d],
        (Err(e), _, _, _) | (_, Err(e), _, _) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
            set_err(err, err_cap, &e);
            return std::ptr::null_mut();
        }
    };
    let mut pnames = Vec::with_capacity(n_params);
    let pnames_c = if n_params > 0 {
        slice::from_raw_parts(param_names, n_params)
    } else {
        &[]
    };
    for p in pnames_c {
        match cstr(*p) {
            Ok(s) => pnames.push(s),
            Err(e) => {
                set_err(err, err_cap, &e);
                return std::ptr::null_mut();
            }
        }
    }
    let ns = slice::from_raw_parts(sym_n, n_symbols);
    let ncs = slice::from_raw_parts(sym_ncols, n_symbols);
    let de_ptrs = slice::from_raw_parts(sym_day_end_ptrs, n_symbols);
    let de_lens = slice::from_raw_parts(sym_day_end_lens, n_symbols);
    let meds = slice_f64(sym_med, n_symbols);
    let w_raw = slice_f64(weights, n_symbols);
    let w_sum: f64 = w_raw.iter().sum();
    if !(w_sum > 0.0) {
        set_err(err, err_cap, "weights must sum to a positive value");
        return std::ptr::null_mut();
    }
    let wts: Vec<f64> = w_raw.iter().map(|v| v / w_sum).collect();
    let mut total_cols = 0usize;
    for s in 0..n_symbols {
        total_cols += ncs[s];
    }
    let names_flat = if total_cols > 0 {
        slice::from_raw_parts(sym_col_names, total_cols)
    } else {
        &[]
    };
    let ptrs_flat = if total_cols > 0 {
        slice::from_raw_parts(sym_col_ptrs, total_cols)
    } else {
        &[]
    };
    let mut syms: Vec<MultiSweepSym> = Vec::with_capacity(n_symbols);
    let mut off = 0usize;
    let mut nd_ref = 0usize;
    for s in 0..n_symbols {
        let n = ns[s];
        let nc = ncs[s];
        let mut names = Vec::with_capacity(nc);
        let mut cols = Vec::with_capacity(nc);
        for c in 0..nc {
            match cstr(names_flat[off + c]) {
                Ok(nm) => names.push(nm),
                Err(e) => {
                    set_err(err, err_cap, &e);
                    return std::ptr::null_mut();
                }
            }
            if ptrs_flat[off + c].is_null() {
                set_err(err, err_cap, "null column pointer");
                return std::ptr::null_mut();
            }
            cols.push(slice::from_raw_parts(ptrs_flat[off + c], n));
        }
        off += nc;
        if cols.len() < 4 {
            set_err(err, err_cap, "open/high/low/close columns required");
            return std::ptr::null_mut();
        }
        if de_ptrs[s].is_null() {
            set_err(err, err_cap, "null day_end pointer");
            return std::ptr::null_mut();
        }
        let de = slice::from_raw_parts(de_ptrs[s], de_lens[s]);
        if s == 0 {
            nd_ref = de.len();
        } else if de.len() != nd_ref {
            set_err(
                err,
                err_cap,
                "multi-symbol runs must share the same number of trading days",
            );
            return std::ptr::null_mut();
        }
        let (hi, lo) = block_summary(cols[1], cols[2], 128);
        let (static_bits, prepared) =
            match precompute_static_rules(&exprs, &names, &cols, &pnames, n, n_params) {
                Ok(v) => v,
                Err(e) => {
                    set_err(err, err_cap, &e);
                    return std::ptr::null_mut();
                }
            };
        syms.push(MultiSweepSym {
            n,
            names,
            cols,
            de,
            hi,
            lo,
            static_bits,
            prepared,
            med: meds[s],
        });
    }
    let pvals_all = slice_f64(param_vals, n_combos * n_params);
    let slc = slice_f64(sl_c, n_combos);
    let sls = slice_f64(sl_s, n_combos);
    let tpc = slice_f64(tp_c, n_combos);
    let tps = slice_f64(tp_s, n_combos);
    let fec = slice_f64(fee_c, n_combos);
    let fes = slice_f64(fee_s, n_combos);
    let sic = slice_f64(slip_c, n_combos);
    let sis = slice_f64(slip_s, n_combos);
    let trc = slice_f64(trail_c, n_combos);
    let trs = slice_f64(trail_s, n_combos);
    let bec = slice_f64(be_c, n_combos);
    let bes = slice_f64(be_s, n_combos);
    let ofc = slice_f64(off_c, n_combos);
    let ofs = slice_f64(off_s, n_combos);
    let t2c = slice_f64(tp2_c, n_combos);
    let t2s = slice_f64(tp2_s, n_combos);
    let eval_combo = |k: usize| -> Result<StrategySweepItem, String> {
        let pv = if n_params > 0 {
            &pvals_all[k * n_params..(k + 1) * n_params]
        } else {
            &[][..]
        };
        let nd = nd_ref;
        let mut port_d = vec![0.0f64; nd];
        let mut ret_buf = vec![0.0f64; nd];
        let mut norm_buf = vec![0.0f64; nd];
        let mut pnls: Vec<f64> = Vec::new();
        let mut total_nt = 0usize;
        for (s, sym) in syms.iter().enumerate() {
            let med = sym.med;
            let sl = slc[k] + sls[k] / med;
            let tp = tpc[k] + tps[k] / med;
            let fee = fec[k] + fes[k] / med;
            let slip = sic[k] + sis[k] / med;
            let trail = trc[k] + trs[k] / med;
            let be = bec[k] + bes[k] / med;
            let offv = ofc[k] + ofs[k] / med;
            let tp2 = t2c[k] + t2s[k] / med;
            let srefs: [Option<&[u64]>; 4] = [
                sym.static_bits[0].as_deref(),
                sym.static_bits[1].as_deref(),
                sym.static_bits[2].as_deref(),
                sym.static_bits[3].as_deref(),
            ];
            let o = run_strategy_core(
                &exprs,
                &sym.names,
                &sym.cols,
                sym.n,
                &pnames,
                pv,
                sym.de,
                contracts,
                sl,
                tp,
                fee,
                slip,
                init_cash,
                trail,
                be,
                max_bars,
                sizing_mode,
                size_value,
                entry_order_type,
                offv,
                entry_ttl,
                partial_frac,
                tp2,
                false,
                Some((&sym.hi, &sym.lo, 128)),
                Some(&srefs),
                Some(&sym.prepared),
            )?;
            if o.day_eq.len() != nd {
                return Err("symbol day_eq length mismatch".into());
            }
            for i in 0..nd {
                norm_buf[i] = o.day_eq[i] / init_cash;
            }
            crate::simd::daily_returns(&norm_buf, 1.0, &mut ret_buf);
            let w = wts[s];
            for i in 0..nd {
                port_d[i] += ret_buf[i] * w;
            }
            pnls.extend_from_slice(&o.pnls[..o.n_trades]);
            total_nt += o.n_trades;
        }
        let mut port_eq = vec![0.0f64; nd];
        let mut cum = 1.0f64;
        for i in 0..nd {
            cum *= 1.0 + port_d[i];
            port_eq[i] = cum;
        }
        if port_eq[0] != 0.0 {
            let base = port_eq[0];
            for v in port_eq.iter_mut() {
                *v /= base;
            }
        }
        let dd = crate::metrics::max_drawdown(&port_eq);
        let dur = crate::metrics::drawdown_duration(&port_eq);
        Ok(StrategySweepItem {
            day_eq: port_eq,
            pnls,
            n_trades: total_nt,
            dd,
            dur,
        })
    };
    let results: Vec<Mutex<Result<StrategySweepItem, String>>> = (0..n_combos)
        .map(|_| Mutex::new(Err("unset".into())))
        .collect();
    let next = AtomicUsize::new(0);
    let nw = if workers == 0 {
        1
    } else {
        workers.min(n_combos).max(1)
    };
    if nw <= 1 {
        for k in 0..n_combos {
            *results[k].lock().unwrap() = eval_combo(k);
        }
    } else {
        std::thread::scope(|scope| {
            for _ in 0..nw {
                let results_ref = &results;
                let next_ref = &next;
                let eval_ref = &eval_combo;
                scope.spawn(move || loop {
                    let k = next_ref.fetch_add(1, Ordering::Relaxed);
                    if k >= n_combos {
                        break;
                    }
                    *results_ref[k].lock().unwrap() = eval_ref(k);
                });
            }
        });
    }
    let mut items = Vec::with_capacity(n_combos);
    for slot in results {
        match slot.into_inner().unwrap() {
            Ok(item) => items.push(item),
            Err(e) => {
                set_err(err, err_cap, &e);
                return std::ptr::null_mut();
            }
        }
    }
    Box::into_raw(Box::new(StrategySweepHandle { items }))
}
