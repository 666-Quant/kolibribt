//! Options pricing, greeks, implied volatility and multi-leg backtesting (pure Rust).
//! Matches `kolibribt/options.py` semantics.

const SQRT2: f64 = std::f64::consts::SQRT_2;
const INV_SQRT_2PI: f64 = 0.398942280401432677939946059934;

#[inline]
fn norm_cdf(x: f64) -> f64 {
    0.5 * (1.0 + libm::erf(x / SQRT2))
}

#[inline]
fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() * INV_SQRT_2PI
}

pub fn bs_price_one(s: f64, k: f64, t: f64, r: f64, sigma: f64, q: f64, is_call: bool) -> f64 {
    if !(s.is_finite() && k.is_finite() && t.is_finite() && r.is_finite() && sigma.is_finite()) {
        return f64::NAN;
    }
    if s <= 0.0 || k <= 0.0 {
        return f64::NAN;
    }
    if t <= 0.0 || sigma <= 0.0 {
        if t <= 0.0 {
            return if is_call {
                (s - k).max(0.0)
            } else {
                (k - s).max(0.0)
            };
        }
        return if is_call {
            (s - k).max(0.0)
        } else {
            (k - s).max(0.0)
        };
    }
    let sqrt_t = t.sqrt();
    let d1 = ((s / k).ln() + (r - q + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t);
    let d2 = d1 - sigma * sqrt_t;
    let disc_q = (-q * t).exp();
    let disc_r = (-r * t).exp();
    let fwd_s = s * disc_q;
    let fwd_k = k * disc_r;
    if is_call {
        if fwd_s > fwd_k {
            let put = fwd_k * norm_cdf(-d2) - fwd_s * norm_cdf(-d1);
            put + fwd_s - fwd_k
        } else {
            fwd_s * norm_cdf(d1) - fwd_k * norm_cdf(d2)
        }
    } else if fwd_k > fwd_s {
        let call = fwd_s * norm_cdf(d1) - fwd_k * norm_cdf(d2);
        call - fwd_s + fwd_k
    } else {
        fwd_k * norm_cdf(-d2) - fwd_s * norm_cdf(-d1)
    }
}

#[inline]
fn bs_price_precomp(
    s: f64,
    k: f64,
    t: f64,
    sqrt_t: f64,
    disc_q: f64,
    disc_r: f64,
    sigma: f64,
    r: f64,
    q: f64,
    is_call: bool,
) -> f64 {
    if !(s.is_finite() && k.is_finite() && t.is_finite() && r.is_finite() && sigma.is_finite()) {
        return f64::NAN;
    }
    if s <= 0.0 || k <= 0.0 {
        return f64::NAN;
    }
    if t <= 0.0 || sigma <= 0.0 {
        return if is_call {
            (s - k).max(0.0)
        } else {
            (k - s).max(0.0)
        };
    }
    let d1 = ((s / k).ln() + (r - q + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t);
    let d2 = d1 - sigma * sqrt_t;
    let fwd_s = s * disc_q;
    let fwd_k = k * disc_r;
    if is_call {
        if fwd_s > fwd_k {
            let put = fwd_k * norm_cdf(-d2) - fwd_s * norm_cdf(-d1);
            put + fwd_s - fwd_k
        } else {
            fwd_s * norm_cdf(d1) - fwd_k * norm_cdf(d2)
        }
    } else if fwd_k > fwd_s {
        let call = fwd_s * norm_cdf(d1) - fwd_k * norm_cdf(d2);
        call - fwd_s + fwd_k
    } else {
        fwd_k * norm_cdf(-d2) - fwd_s * norm_cdf(-d1)
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn model_prices_range(
    s: &[f64],
    strikes: &[f64],
    is_call: &[u8],
    vols: &[f64],
    expiries: &[i64],
    n_legs: usize,
    n: usize,
    rate: f64,
    dividend: f64,
    periods_per_year: f64,
    t_ov: Option<&[f64]>,
    shared_t: bool,
    out: *mut f64,
    start: usize,
    end: usize,
) {
    const BLOCK: usize = 8192;
    if shared_t {
        let mut t_buf = vec![0.0f64; BLOCK];
        let mut sqrt_buf = vec![0.0f64; BLOCK];
        let mut dq_buf = vec![0.0f64; BLOCK];
        let mut dr_buf = vec![0.0f64; BLOCK];
        let e0 = expiries[0];
        let mut b = start;
        while b < end {
            let len = (end - b).min(BLOCK);
            for j in 0..len {
                let i = b + j;
                let t = match t_ov {
                    Some(tv) => tv[i],
                    None => ((e0 as f64 - i as f64) / periods_per_year).max(0.0),
                };
                t_buf[j] = t;
                sqrt_buf[j] = t.sqrt();
                dq_buf[j] = (-dividend * t).exp();
                dr_buf[j] = (-rate * t).exp();
            }
            for k in 0..n_legs {
                let e = expiries[k].clamp(0, n.saturating_sub(1) as i64) as usize;
                let strike = strikes[k];
                let ic = is_call[k] != 0;
                let vol = vols[k];
                let iv = model_intrinsic(s[e], strike, ic);
                for j in 0..len {
                    let i = b + j;
                    let v = if i < e {
                        bs_price_precomp(
                            s[i],
                            strike,
                            t_buf[j],
                            sqrt_buf[j],
                            dq_buf[j],
                            dr_buf[j],
                            vol,
                            rate,
                            dividend,
                            ic,
                        )
                    } else {
                        iv
                    };
                    *out.add(k * n + i) = v;
                }
            }
            b += len;
        }
    } else {
        let mut t_buf = vec![0.0f64; BLOCK];
        let mut sqrt_buf = vec![0.0f64; BLOCK];
        let mut dq_buf = vec![0.0f64; BLOCK];
        let mut dr_buf = vec![0.0f64; BLOCK];
        for k in 0..n_legs {
            let e = expiries[k].clamp(0, n.saturating_sub(1) as i64) as usize;
            let strike = strikes[k];
            let ic = is_call[k] != 0;
            let vol = vols[k];
            let iv = model_intrinsic(s[e], strike, ic);
            let mut b = start;
            while b < end {
                let len = (end - b).min(BLOCK);
                for j in 0..len {
                    let i = b + j;
                    let t = ((expiries[k] as f64 - i as f64) / periods_per_year).max(0.0);
                    t_buf[j] = t;
                    sqrt_buf[j] = t.sqrt();
                    dq_buf[j] = (-dividend * t).exp();
                    dr_buf[j] = (-rate * t).exp();
                }
                for j in 0..len {
                    let i = b + j;
                    let v = if i < e {
                        bs_price_precomp(
                            s[i],
                            strike,
                            t_buf[j],
                            sqrt_buf[j],
                            dq_buf[j],
                            dr_buf[j],
                            vol,
                            rate,
                            dividend,
                            ic,
                        )
                    } else {
                        iv
                    };
                    *out.add(k * n + i) = v;
                }
                b += len;
            }
        }
    }
}

pub struct Greeks {
    pub delta: f64,
    pub gamma: f64,
    pub vega: f64,
    pub theta: f64,
    pub rho: f64,
}

pub fn bs_greeks_one(s: f64, k: f64, t: f64, r: f64, sigma: f64, q: f64, is_call: bool) -> Greeks {
    if !(s.is_finite() && k.is_finite() && t.is_finite() && r.is_finite() && sigma.is_finite())
        || s <= 0.0
        || k <= 0.0
    {
        let n = f64::NAN;
        return Greeks {
            delta: n,
            gamma: n,
            vega: n,
            theta: n,
            rho: n,
        };
    }
    if t <= 0.0 || sigma <= 0.0 {
        let delta = if is_call {
            if s > k {
                1.0
            } else {
                0.0
            }
        } else if s < k {
            -1.0
        } else {
            0.0
        };
        return Greeks {
            delta,
            gamma: 0.0,
            vega: 0.0,
            theta: 0.0,
            rho: 0.0,
        };
    }
    let sqrt_t = t.sqrt();
    let d1 = ((s / k).ln() + (r - q + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t);
    let d2 = d1 - sigma * sqrt_t;
    let nd1 = norm_cdf(d1);
    let nd2 = norm_cdf(d2);
    let pdf = norm_pdf(d1);
    let disc_q = (-q * t).exp();
    let disc_r = (-r * t).exp();
    let (delta, theta, rho) = if is_call {
        (
            disc_q * nd1,
            -s * disc_q * pdf * sigma / (2.0 * sqrt_t) - r * k * disc_r * nd2
                + q * s * disc_q * nd1,
            k * t * disc_r * nd2,
        )
    } else {
        (
            disc_q * (nd1 - 1.0),
            -s * disc_q * pdf * sigma / (2.0 * sqrt_t) + r * k * disc_r * norm_cdf(-d2)
                - q * s * disc_q * norm_cdf(-d1),
            -k * t * disc_r * norm_cdf(-d2),
        )
    };
    let gamma = disc_q * pdf / (s * sigma * sqrt_t);
    let vega = s * disc_q * pdf * sqrt_t;
    Greeks {
        delta,
        gamma,
        vega,
        theta,
        rho,
    }
}

#[inline]
fn bs_vega_scalar(s: f64, k: f64, t: f64, r: f64, sigma: f64, q: f64) -> f64 {
    if !(s.is_finite() && k.is_finite() && t.is_finite() && r.is_finite() && sigma.is_finite())
        || s <= 0.0
        || k <= 0.0
        || t <= 0.0
        || sigma <= 0.0
    {
        return 0.0;
    }
    let sqrt_t = t.sqrt();
    let d1 = ((s / k).ln() + (r - q + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t);
    s * (-q * t).exp() * norm_pdf(d1) * sqrt_t
}

pub fn implied_vol_one(price: f64, s: f64, k: f64, t: f64, r: f64, q: f64, is_call: bool) -> f64 {
    if !(price.is_finite() && s.is_finite() && k.is_finite() && t.is_finite() && r.is_finite()) {
        return f64::NAN;
    }
    if price <= 0.0 || s <= 0.0 || k <= 0.0 || t <= 0.0 {
        return f64::NAN;
    }
    let disc_q = (-q * t).exp();
    let disc_r = (-r * t).exp();
    let (intrinsic, upper) = if is_call {
        ((s * disc_q - k * disc_r).max(0.0), s * disc_q)
    } else {
        ((k * disc_r - s * disc_q).max(0.0), k * disc_r)
    };
    if price < intrinsic - 1e-9 || price > upper + 1e-9 {
        return f64::NAN;
    }
    if price <= intrinsic + 1e-12 {
        return 0.0;
    }
    let mut lo = 1e-5f64;
    let mut hi = 5.0f64;
    let mut f_hi = bs_price_one(s, k, t, r, hi, q, is_call);
    while f_hi < price && hi < 20.0 {
        hi *= 2.0;
        f_hi = bs_price_one(s, k, t, r, hi, q, is_call);
    }
    let mut vol = (2.0 * std::f64::consts::PI / t).sqrt() * price / s;
    if !(vol.is_finite() && vol > lo) {
        vol = 0.5 * (lo + hi);
    }
    if vol >= hi {
        vol = 0.5 * (lo + hi);
    }
    let tol = 1e-12 * price.max(1e-12);
    for _ in 0..80 {
        let val = bs_price_one(s, k, t, r, vol, q, is_call);
        let diff = val - price;
        if diff.abs() <= tol {
            return vol;
        }
        if diff > 0.0 {
            hi = vol;
        } else {
            lo = vol;
        }
        if hi - lo <= 1e-10 {
            break;
        }
        let vega = bs_vega_scalar(s, k, t, r, vol, q);
        if vega > 1e-12 {
            let nxt = vol - diff / vega;
            if nxt > lo && nxt < hi {
                vol = nxt;
            } else {
                vol = 0.5 * (lo + hi);
            }
        } else {
            vol = 0.5 * (lo + hi);
        }
    }
    0.5 * (lo + hi)
}

// ---------------------------------------------------------------------------
// Multi-leg options backtest
// ---------------------------------------------------------------------------
pub struct OptionSimResult {
    pub n_trades: usize,
    pub max_dd_pct: f64,
    pub max_dd_dur: i64,
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_options_core(
    premiums: &[f64], // leg-major [n_legs * n]
    signs: &[i32],
    qty_abs: &[f64],
    mults: &[f64],
    expiries: &[i64],
    n_legs: usize,
    n: usize,
    ent: &[u8],
    ext: &[u8],
    day_end: &[i64],
    init_cash: f64,
    fee_one_side: f64,
    slippage_frac: f64,
    latency_events: i32,
    out_day_eq: &mut [f64],
    out_pnls: &mut [f64],
    out_entry_idx: &mut [i64],
    out_exit_idx: &mut [i64],
    out_reason: &mut [i32],
    out_entry_val: &mut [f64],
    out_exit_val: &mut [f64],
    out_fees: &mut [f64],
) -> OptionSimResult {
    let nd = day_end.len();
    let max_expiry = expiries.iter().copied().max().unwrap_or((n - 1) as i64);
    let mut closed_pnl = 0.0f64;
    let mut position = false;
    let mut entry_idx: i64 = -1;
    let mut entry_cost = 0.0f64;
    let mut entry_fees = 0.0f64;
    // Precompute weighted premium marks across legs with AVX2:
    // mark_plain[i] = sum_k raw_k[i] * sign_k * qty_k * mult_k
    // mark_exit[i]  = same with adverse exit slippage applied per leg.
    let mut w_entry = vec![0.0f64; n_legs];
    let mut w_plain = vec![0.0f64; n_legs];
    let mut w_exit = vec![0.0f64; n_legs];
    for k in 0..n_legs {
        let sign = signs[k] as f64;
        let qm = qty_abs[k] * mults[k];
        let w = sign * qm;
        let entry_factor = if signs[k] > 0 {
            1.0 + slippage_frac
        } else {
            1.0 - slippage_frac
        };
        let exit_factor = if signs[k] > 0 {
            1.0 - slippage_frac
        } else {
            1.0 + slippage_frac
        };
        w_plain[k] = w;
        w_entry[k] = w * entry_factor;
        w_exit[k] = w * exit_factor;
    }
    // Dense signal streams benefit from AVX2-precomputed leg-weighted marks;
    // sparse strategies evaluate marks on demand to avoid O(n_legs * n) work.
    let signals = ent.iter().filter(|&&v| v != 0).count() + ext.iter().filter(|&&v| v != 0).count();
    let use_marks = signals * 8 >= n;
    let mut mark_plain = Vec::new();
    let mut mark_exit = Vec::new();
    if use_marks {
        mark_plain = vec![0.0f64; n];
        mark_exit = vec![0.0f64; n];
        for k in 0..n_legs {
            let leg = &premiums[k * n..(k + 1) * n];
            crate::simd::weighted_add(&mut mark_plain, leg, w_plain[k]);
            crate::simd::weighted_add(&mut mark_exit, leg, w_exit[k]);
        }
    }
    let entry_cost_at = |i: usize| -> f64 {
        let mut c = 0.0;
        for k in 0..n_legs {
            c += premiums[k * n + i] * w_entry[k];
        }
        c
    };
    let plain_at = |i: usize| -> f64 {
        if use_marks {
            return mark_plain[i];
        }
        let mut c = 0.0;
        for k in 0..n_legs {
            c += premiums[k * n + i] * w_plain[k];
        }
        c
    };
    let exit_at = |i: usize| -> f64 {
        if use_marks {
            return mark_exit[i];
        }
        let mut c = 0.0;
        for k in 0..n_legs {
            c += premiums[k * n + i] * w_exit[k];
        }
        c
    };
    let mut pending_entry_at: i64 = -1;
    let mut pending_exit_at: i64 = -1;
    let mut nt = 0usize;
    let mut day_k = 0usize;
    let mut peak = init_cash;
    let mut peak_i: i64 = 0;
    let mut max_dd = 0.0f64;
    let mut max_dd_dur: i64 = 0;

    for i in 0..n {
        let i64i = i as i64;
        let mut just_closed = false;
        if pending_exit_at == i64i && position {
            // close at signal exit price (adverse slippage)
            let net_entry = entry_cost;
            let net_exit = exit_at(i);
            let pnl = net_exit - net_entry - entry_fees - fee_one_side;
            closed_pnl += pnl;
            if nt < out_pnls.len() {
                out_entry_idx[nt] = entry_idx;
                out_exit_idx[nt] = i64i;
                out_reason[nt] = 1;
                out_entry_val[nt] = net_entry;
                out_exit_val[nt] = net_exit;
                out_fees[nt] = entry_fees + fee_one_side;
                out_pnls[nt] = pnl;
                nt += 1;
            }
            position = false;
            entry_idx = -1;
            entry_fees = 0.0;
            pending_exit_at = -1;
            just_closed = true;
            let eqn = init_cash + closed_pnl;
            if eqn > peak {
                peak = eqn;
                peak_i = i64i;
            } else {
                if peak > 0.0 {
                    let dd = (peak - eqn) / peak * 100.0;
                    if dd > max_dd {
                        max_dd = dd;
                    }
                }
                let dur = i64i - peak_i;
                if dur > max_dd_dur {
                    max_dd_dur = dur;
                }
            }
        }
        if pending_entry_at == i64i && !position {
            entry_idx = i64i;
            entry_fees = fee_one_side;
            entry_cost = entry_cost_at(i);
            position = true;
            pending_entry_at = -1;
        }
        if position && !just_closed && i64i >= max_expiry && i64i > entry_idx {
            // settle at expiry intrinsic (no slippage)
            let net_entry = entry_cost;
            let net_exit = plain_at(i);
            let pnl = net_exit - net_entry - entry_fees - fee_one_side;
            closed_pnl += pnl;
            if nt < out_pnls.len() {
                out_entry_idx[nt] = entry_idx;
                out_exit_idx[nt] = i64i;
                out_reason[nt] = 2;
                out_entry_val[nt] = net_entry;
                out_exit_val[nt] = net_exit;
                out_fees[nt] = entry_fees + fee_one_side;
                out_pnls[nt] = pnl;
                nt += 1;
            }
            position = false;
            entry_idx = -1;
            entry_fees = 0.0;
            pending_exit_at = -1;
            let eqn = init_cash + closed_pnl;
            if eqn > peak {
                peak = eqn;
                peak_i = i64i;
            } else {
                if peak > 0.0 {
                    let dd = (peak - eqn) / peak * 100.0;
                    if dd > max_dd {
                        max_dd = dd;
                    }
                }
                let dur = i64i - peak_i;
                if dur > max_dd_dur {
                    max_dd_dur = dur;
                }
            }
        }
        if !position && pending_entry_at < 0 && ent[i] != 0 {
            pending_entry_at = i64i + 1 + latency_events as i64;
        }
        if position && pending_exit_at < 0 && ext[i] != 0 {
            pending_exit_at = i64i + 1 + latency_events as i64;
        }
        let mut eq = if position {
            let u = plain_at(i) - entry_cost;
            init_cash + closed_pnl + u - entry_fees
        } else {
            init_cash + closed_pnl
        };
        if eq > peak {
            peak = eq;
            peak_i = i64i;
        } else {
            if peak > 0.0 {
                let dd = (peak - eq) / peak * 100.0;
                if dd > max_dd {
                    max_dd = dd;
                }
            }
            let dur = i64i - peak_i;
            if dur > max_dd_dur {
                max_dd_dur = dur;
            }
        }
        if day_k < nd && day_end[day_k] == i64i {
            out_day_eq[day_k] = eq / init_cash;
            day_k += 1;
        }
        if i == n - 1 && position {
            // end-of-data at last modelled premium, no slippage
            let net_entry = entry_cost;
            let net_exit = plain_at(i);
            let pnl = net_exit - net_entry - entry_fees - fee_one_side;
            closed_pnl += pnl;
            if nt < out_pnls.len() {
                out_entry_idx[nt] = entry_idx;
                out_exit_idx[nt] = i64i;
                out_reason[nt] = 3;
                out_entry_val[nt] = net_entry;
                out_exit_val[nt] = net_exit;
                out_fees[nt] = entry_fees + fee_one_side;
                out_pnls[nt] = pnl;
                nt += 1;
            }
            position = false;
            eq = init_cash + closed_pnl;
            if day_k > 0 && day_end[day_k - 1] == i64i {
                out_day_eq[day_k - 1] = eq / init_cash;
            } else if nd > 0 && day_end[nd - 1] == i64i {
                out_day_eq[nd - 1] = eq / init_cash;
            }
        }
    }
    // fill any unset day_eq (should normally all be set)
    let mut last = 1.0f64;
    for j in 0..nd {
        if !out_day_eq[j].is_finite() {
            out_day_eq[j] = last;
        }
        last = out_day_eq[j];
    }
    OptionSimResult {
        n_trades: nt,
        max_dd_pct: max_dd,
        max_dd_dur,
    }
}

// ---------------------------------------------------------------------------
// Right-string mask + model premium path helpers (C ABI)
// ---------------------------------------------------------------------------
#[inline]
fn right_classify_bytes(raw: &[u8]) -> i32 {
    let mut a = 0usize;
    let mut e = raw.len();
    while a < e && (raw[a].is_ascii_whitespace() || raw[a] == 0) {
        a += 1;
    }
    while e > a && (raw[e - 1].is_ascii_whitespace() || raw[e - 1] == 0) {
        e -= 1;
    }
    let mut buf = [0u8; 8];
    let len = e - a;
    if len > 8 {
        return -1;
    }
    for i in 0..len {
        let b = raw[a + i];
        buf[i] = if b.is_ascii_uppercase() { b + 32 } else { b };
    }
    let cur = &buf[..len];
    if cur == b"call" || cur == b"c" {
        1
    } else if cur == b"put" || cur == b"p" {
        0
    } else {
        -1
    }
}

#[inline]
fn right_classify_unicode(raw_u32: &[u32]) -> i32 {
    let mut a = 0usize;
    let mut e = raw_u32.len();
    while a < e && (raw_u32[a] == 0 || raw_u32[a] <= 0x20) {
        a += 1;
    }
    while e > a && (raw_u32[e - 1] == 0 || raw_u32[e - 1] <= 0x20) {
        e -= 1;
    }
    let mut buf = [0u8; 8];
    let mut i = 0usize;
    let mut j = a;
    while j < e {
        if i >= 8 {
            return -1;
        }
        let cp = raw_u32[j];
        if cp > 127 {
            return -1;
        }
        let b = cp as u8;
        buf[i] = if b.is_ascii_uppercase() { b + 32 } else { b };
        i += 1;
        j += 1;
    }
    let cur = &buf[..i];
    if cur == b"call" || cur == b"c" {
        1
    } else if cur == b"put" || cur == b"p" {
        0
    } else {
        -1
    }
}

/// Decode fixed-width NumPy ``S`` (char_bytes=1) or ``U`` (char_bytes=4) arrays
/// into call(1)/put(0) masks. Returns 0 on success, 1 on an invalid value.
#[no_mangle]
pub unsafe extern "C" fn kbt_right_mask_s(
    ptr: *const u8,
    n: usize,
    width: usize,
    char_bytes: usize,
    out: *mut u8,
) -> i32 {
    if width > 0 && ptr.is_null() {
        return 1;
    }
    let out_s = std::slice::from_raw_parts_mut(out, n);
    if char_bytes == 1 {
        let total = n.saturating_mul(width);
        let bytes = if total == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(ptr, total)
        };
        for i in 0..n {
            let raw = if width == 0 {
                &[][..]
            } else {
                &bytes[i * width..(i + 1) * width]
            };
            let c = right_classify_bytes(raw);
            if c < 0 {
                return 1;
            }
            out_s[i] = c as u8;
        }
    } else {
        let total = n.saturating_mul(width);
        let words = if total == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(ptr as *const u32, total)
        };
        for i in 0..n {
            let raw = if width == 0 {
                &[][..]
            } else {
                &words[i * width..(i + 1) * width]
            };
            let c = right_classify_unicode(raw);
            if c < 0 {
                return 1;
            }
            out_s[i] = c as u8;
        }
    }
    0
}

#[inline]
fn model_intrinsic(spot: f64, strike: f64, is_call: bool) -> f64 {
    if is_call {
        (spot - strike).max(0.0)
    } else {
        (strike - spot).max(0.0)
    }
}

#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn kbt_options_model_prices(
    n: usize,
    n_legs: usize,
    spot: *const f64,
    strikes: *const f64,
    is_call: *const u8,
    vols: *const f64,
    expiries: *const i64,
    rate: f64,
    dividend: f64,
    periods_per_year: f64,
    t_override: *const f64,
    out: *mut f64,
) {
    if n == 0 || n_legs == 0 {
        return;
    }
    let s = s_f64(spot, n);
    let strikes_s = s_f64(strikes, n_legs);
    let ic_s = std::slice::from_raw_parts(is_call, n_legs);
    let vol_s = s_f64(vols, n_legs);
    let exp_s = s_i64(expiries, n_legs);
    let t_ov = if t_override.is_null() {
        None
    } else {
        Some(s_f64(t_override, n))
    };
    let e0 = exp_s[0];
    let same_expiry = exp_s.iter().all(|&e| e == e0);
    let shared_t = same_expiry || t_ov.is_some();
    let avail = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(8);
    // When there are already enough legs to saturate the cores, the original
    // one-leg-per-thread path has the lowest overhead. For 1..avail-1 legs,
    // split each leg across event chunks and share t/exp factors across legs.
    if n >= 16384 && n_legs >= avail {
        let out_s = m_f64(out, n_legs * n);
        let compute = |k: usize, dst: &mut [f64]| {
            let strike = strikes_s[k];
            let is_c = ic_s[k] != 0;
            let vol = vol_s[k];
            let e = exp_s[k].clamp(0, n.saturating_sub(1) as i64) as usize;
            let iv = model_intrinsic(s[e], strike, is_c);
            let mut i = 0usize;
            while i < e {
                let t = match t_ov {
                    Some(tv) => tv[i],
                    None => ((exp_s[k] as f64 - i as f64) / periods_per_year).max(0.0),
                };
                dst[i] = bs_price_one(s[i], strike, t, rate, vol, dividend, is_c);
                i += 1;
            }
            for v in dst[e..].iter_mut() {
                *v = iv;
            }
        };
        let lw = n_legs.min(8);
        if lw <= 1 {
            for k in 0..n_legs {
                compute(k, &mut out_s[k * n..(k + 1) * n]);
            }
        } else {
            std::thread::scope(|scope| {
                for (k, dst) in out_s.chunks_mut(n).enumerate().take(n_legs) {
                    let compute_ref = &compute;
                    scope.spawn(move || compute_ref(k, dst));
                }
            });
        }
        return;
    }
    let workers = if n >= 16384 {
        avail.min((n + 8191) / 8192).max(1)
    } else {
        1
    };
    if workers <= 1 {
        model_prices_range(
            s,
            strikes_s,
            ic_s,
            vol_s,
            exp_s,
            n_legs,
            n,
            rate,
            dividend,
            periods_per_year,
            t_ov,
            shared_t,
            out,
            0,
            n,
        );
        return;
    }
    let chunk = (n + workers - 1) / workers;
    let out_addr = out as usize;
    std::thread::scope(|scope| {
        for w in 0..workers {
            let start = w * chunk;
            if start >= n {
                break;
            }
            let end = (start + chunk).min(n);
            scope.spawn(move || {
                let out_ptr = out_addr as *mut f64;
                model_prices_range(
                    s,
                    strikes_s,
                    ic_s,
                    vol_s,
                    exp_s,
                    n_legs,
                    n,
                    rate,
                    dividend,
                    periods_per_year,
                    t_ov,
                    shared_t,
                    out_ptr,
                    start,
                    end,
                );
            });
        }
    });
}

#[inline]
unsafe fn set_err_msg(err: *mut u8, cap: usize, msg: &str) {
    if err.is_null() || cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(cap - 1);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), err, n);
    *err.add(n) = 0;
}

/// Prepare explicit premium paths: broadcast scalar/length-n series into one
/// contiguous (n_legs x n) array, validate finite/non-negative values and
/// overwrite each leg's expiry-and-after with intrinsic value.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn kbt_options_prepare_premiums(
    n_legs: usize,
    n: usize,
    leg_ptrs: *const *const f64,
    leg_lens: *const usize,
    spot: *const f64,
    strikes: *const f64,
    is_call: *const u8,
    expiries: *const i64,
    out: *mut f64,
    err: *mut u8,
    err_cap: usize,
) -> i32 {
    if n_legs == 0 || n == 0 {
        return 0;
    }
    if leg_ptrs.is_null()
        || leg_lens.is_null()
        || spot.is_null()
        || strikes.is_null()
        || is_call.is_null()
        || expiries.is_null()
        || out.is_null()
    {
        set_err_msg(err, err_cap, "null input pointer");
        return 1;
    }
    let s = s_f64(spot, n);
    let k_s = s_f64(strikes, n_legs);
    let ic_s = std::slice::from_raw_parts(is_call, n_legs);
    let ex_s = std::slice::from_raw_parts(expiries, n_legs);
    let ptrs = std::slice::from_raw_parts(leg_ptrs, n_legs);
    let lens = std::slice::from_raw_parts(leg_lens, n_legs);
    let dst = m_f64(out, n_legs * n);
    for k in 0..n_legs {
        let len = lens[k];
        if ptrs[k].is_null() || (len != n && len != 1) {
            set_err_msg(err, err_cap, "premiums must have one series per leg");
            return 2;
        }
        let src = std::slice::from_raw_parts(ptrs[k], len);
        let e = ex_s[k];
        if e < 0 || (e as usize) >= n {
            set_err_msg(err, err_cap, "expiry_idx out of range");
            return 3;
        }
        let e = e as usize;
        let iv = model_intrinsic(s[e], k_s[k], ic_s[k] != 0);
        let row = &mut dst[k * n..(k + 1) * n];
        for i in 0..n {
            let v = if len == 1 { src[0] } else { src[i] };
            if !v.is_finite() || v < 0.0 {
                set_err_msg(err, err_cap, "premiums must be finite and non-negative");
                return 4;
            }
            row[i] = v;
        }
        for v in row[e..].iter_mut() {
            *v = iv;
        }
    }
    0
}

/// Expiry payoff / PnL for a leg set. `prem_ptrs`/`prem_lens` are optional
/// (has_prem=0); each premium series may be scalar (len=1) or len=n_spot.
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub unsafe extern "C" fn kbt_options_expiry_payoff(
    n_spot: usize,
    spot: *const f64,
    n_legs: usize,
    strikes: *const f64,
    is_call: *const u8,
    qty: *const f64,
    mults: *const f64,
    prem_ptrs: *const *const f64,
    prem_lens: *const usize,
    has_prem: i32,
    out: *mut f64,
) -> i32 {
    if n_spot == 0 || n_legs == 0 {
        return 0;
    }
    let s = s_f64(spot, n_spot);
    let k_s = s_f64(strikes, n_legs);
    let ic_s = std::slice::from_raw_parts(is_call, n_legs);
    let q_s = s_f64(qty, n_legs);
    let m_s = s_f64(mults, n_legs);
    let out_s = m_f64(out, n_spot);
    if has_prem != 0 {
        if prem_ptrs.is_null() || prem_lens.is_null() {
            return 1;
        }
        let p_ptrs = std::slice::from_raw_parts(prem_ptrs, n_legs);
        let p_lens = std::slice::from_raw_parts(prem_lens, n_legs);
        for k in 0..n_legs {
            let len = p_lens[k];
            if p_ptrs[k].is_null() || (len != 1 && len != n_spot) {
                return 2;
            }
        }
        let mut prem_slices: Vec<&[f64]> = Vec::with_capacity(n_legs);
        for k in 0..n_legs {
            prem_slices.push(std::slice::from_raw_parts(p_ptrs[k], p_lens[k]));
        }
        for i in 0..n_spot {
            let mut total = 0.0f64;
            for k in 0..n_legs {
                let intrinsic = if ic_s[k] != 0 {
                    (s[i] - k_s[k]).max(0.0)
                } else {
                    (k_s[k] - s[i]).max(0.0)
                };
                let p = if prem_slices[k].len() == 1 {
                    prem_slices[k][0]
                } else {
                    prem_slices[k][i]
                };
                total += (intrinsic - p) * q_s[k] * m_s[k];
            }
            out_s[i] = total;
        }
    } else {
        for i in 0..n_spot {
            let mut total = 0.0f64;
            for k in 0..n_legs {
                let intrinsic = if ic_s[k] != 0 {
                    (s[i] - k_s[k]).max(0.0)
                } else {
                    (k_s[k] - s[i]).max(0.0)
                };
                total += intrinsic * q_s[k] * m_s[k];
            }
            out_s[i] = total;
        }
    }
    0
}

// ---------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------
#[inline]
unsafe fn s_f64<'a>(p: *const f64, n: usize) -> &'a [f64] {
    std::slice::from_raw_parts(p, n)
}
#[inline]
unsafe fn m_f64<'a>(p: *mut f64, n: usize) -> &'a mut [f64] {
    std::slice::from_raw_parts_mut(p, n)
}
#[inline]
unsafe fn s_i64<'a>(p: *const i64, n: usize) -> &'a [i64] {
    std::slice::from_raw_parts(p, n)
}
#[inline]
unsafe fn s_i32<'a>(p: *const i32, n: usize) -> &'a [i32] {
    std::slice::from_raw_parts(p, n)
}

fn par_workers(n: usize) -> usize {
    if n < 16384 {
        1
    } else {
        std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
            .min(8)
    }
}

fn parallel_chunks(n: usize, workers: usize) -> usize {
    if workers <= 1 || n == 0 {
        n.max(1)
    } else {
        (n + workers - 1) / workers
    }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_bs_price(
    n: usize,
    s: *const f64,
    k: *const f64,
    t: *const f64,
    r: *const f64,
    vol: *const f64,
    div: *const f64,
    is_call: *const u8,
    out: *mut f64,
) {
    let (s, k, t, r, vol, div, ic, out) = (
        s_f64(s, n),
        s_f64(k, n),
        s_f64(t, n),
        s_f64(r, n),
        s_f64(vol, n),
        s_f64(div, n),
        std::slice::from_raw_parts(is_call, n),
        m_f64(out, n),
    );
    let workers = par_workers(n);
    if workers <= 1 {
        for i in 0..n {
            out[i] = bs_price_one(s[i], k[i], t[i], r[i], vol[i], div[i], ic[i] != 0);
        }
        return;
    }
    let chunk = parallel_chunks(n, workers);
    std::thread::scope(|scope| {
        for (ci, ochunk) in out.chunks_mut(chunk).enumerate() {
            let start = ci * chunk;
            scope.spawn(move || {
                for j in 0..ochunk.len() {
                    let i = start + j;
                    ochunk[j] = bs_price_one(s[i], k[i], t[i], r[i], vol[i], div[i], ic[i] != 0);
                }
            });
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn kbt_bs_greeks(
    n: usize,
    s: *const f64,
    k: *const f64,
    t: *const f64,
    r: *const f64,
    vol: *const f64,
    div: *const f64,
    is_call: *const u8,
    delta: *mut f64,
    gamma: *mut f64,
    vega: *mut f64,
    theta: *mut f64,
    rho: *mut f64,
) {
    let (s, k, t, r, vol, div, ic) = (
        s_f64(s, n),
        s_f64(k, n),
        s_f64(t, n),
        s_f64(r, n),
        s_f64(vol, n),
        s_f64(div, n),
        std::slice::from_raw_parts(is_call, n),
    );
    let (delta, gamma, vega, theta, rho) = (
        m_f64(delta, n),
        m_f64(gamma, n),
        m_f64(vega, n),
        m_f64(theta, n),
        m_f64(rho, n),
    );
    let workers = par_workers(n);
    if workers <= 1 {
        for i in 0..n {
            let g = bs_greeks_one(s[i], k[i], t[i], r[i], vol[i], div[i], ic[i] != 0);
            delta[i] = g.delta;
            gamma[i] = g.gamma;
            vega[i] = g.vega;
            theta[i] = g.theta;
            rho[i] = g.rho;
        }
        return;
    }
    let chunk = parallel_chunks(n, workers);
    let (mut d_chunks, mut g_chunks, mut v_chunks, mut th_chunks, mut rh_chunks) = (
        delta.chunks_mut(chunk),
        gamma.chunks_mut(chunk),
        vega.chunks_mut(chunk),
        theta.chunks_mut(chunk),
        rho.chunks_mut(chunk),
    );
    std::thread::scope(|scope| {
        for ci in 0..((n + chunk - 1) / chunk) {
            let start = ci * chunk;
            let dc = d_chunks.next().unwrap();
            let gc = g_chunks.next().unwrap();
            let vc = v_chunks.next().unwrap();
            let thc = th_chunks.next().unwrap();
            let rhc = rh_chunks.next().unwrap();
            scope.spawn(move || {
                let len = dc.len();
                for j in 0..len {
                    let i = start + j;
                    let g = bs_greeks_one(s[i], k[i], t[i], r[i], vol[i], div[i], ic[i] != 0);
                    dc[j] = g.delta;
                    gc[j] = g.gamma;
                    vc[j] = g.vega;
                    thc[j] = g.theta;
                    rhc[j] = g.rho;
                }
            });
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn kbt_implied_vol(
    n: usize,
    price: *const f64,
    s: *const f64,
    k: *const f64,
    t: *const f64,
    r: *const f64,
    div: *const f64,
    is_call: *const u8,
    out: *mut f64,
) {
    let (price, s, k, t, r, div, ic, out) = (
        s_f64(price, n),
        s_f64(s, n),
        s_f64(k, n),
        s_f64(t, n),
        s_f64(r, n),
        s_f64(div, n),
        std::slice::from_raw_parts(is_call, n),
        m_f64(out, n),
    );
    let workers = par_workers(n);
    if workers <= 1 {
        for i in 0..n {
            out[i] = implied_vol_one(price[i], s[i], k[i], t[i], r[i], div[i], ic[i] != 0);
        }
        return;
    }
    let chunk = parallel_chunks(n, workers);
    std::thread::scope(|scope| {
        for (ci, ochunk) in out.chunks_mut(chunk).enumerate() {
            let start = ci * chunk;
            scope.spawn(move || {
                for j in 0..ochunk.len() {
                    let i = start + j;
                    ochunk[j] =
                        implied_vol_one(price[i], s[i], k[i], t[i], r[i], div[i], ic[i] != 0);
                }
            });
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn kbt_option_simulate(
    n_legs: usize,
    n: usize,
    premiums: *const f64,
    signs: *const i32,
    qty_abs: *const f64,
    mults: *const f64,
    expiries: *const i64,
    ent: *const u8,
    ext: *const u8,
    day_end: *const i64,
    nd: usize,
    init_cash: f64,
    fee_one_side: f64,
    slippage_frac: f64,
    latency_events: i32,
    out_day_eq: *mut f64,
    out_pnls: *mut f64,
    out_entry_idx: *mut i64,
    out_exit_idx: *mut i64,
    out_reason: *mut i32,
    out_entry_val: *mut f64,
    out_exit_val: *mut f64,
    out_fees: *mut f64,
    cap: usize,
    out_nt: *mut i64,
    out_dd: *mut f64,
    out_dur: *mut i64,
) {
    let r = simulate_options_core(
        s_f64(premiums, n_legs * n),
        s_i32(signs, n_legs),
        s_f64(qty_abs, n_legs),
        s_f64(mults, n_legs),
        s_i64(expiries, n_legs),
        n_legs,
        n,
        std::slice::from_raw_parts(ent, n),
        std::slice::from_raw_parts(ext, n),
        s_i64(day_end, nd),
        init_cash,
        fee_one_side,
        slippage_frac,
        latency_events,
        m_f64(out_day_eq, nd),
        m_f64(out_pnls, cap),
        std::slice::from_raw_parts_mut(out_entry_idx, cap),
        std::slice::from_raw_parts_mut(out_exit_idx, cap),
        std::slice::from_raw_parts_mut(out_reason, cap),
        m_f64(out_entry_val, cap),
        m_f64(out_exit_val, cap),
        m_f64(out_fees, cap),
    );
    *out_nt = r.n_trades as i64;
    *out_dd = r.max_dd_pct;
    *out_dur = r.max_dd_dur;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bs_known_and_parity() {
        let c = bs_price_one(100.0, 100.0, 1.0, 0.0, 0.2, 0.0, true);
        let p = bs_price_one(100.0, 100.0, 1.0, 0.0, 0.2, 0.0, false);
        assert!((c - 7.9655674554).abs() < 1e-8);
        assert!((c - p).abs() < 1e-12);
        let cc = bs_price_one(103.0, 98.0, 0.75, 0.04, 0.27, 0.015, true);
        let pp = bs_price_one(103.0, 98.0, 0.75, 0.04, 0.27, 0.015, false);
        let parity = 103.0 * (-0.015f64 * 0.75).exp() - 98.0 * (-0.04f64 * 0.75).exp();
        assert!((cc - pp - parity).abs() < 1e-10);
    }

    #[test]
    fn iv_roundtrip() {
        let cases = [
            (100.0, 100.0, 1.0, 0.05, 0.02, 0.20),
            (100.0, 120.0, 0.5, 0.03, 0.0, 0.35),
            (100.0, 80.0, 2.0, 0.01, 0.01, 0.15),
            (50.0, 50.0, 0.1, 0.0, 0.0, 0.60),
        ];
        for &(s, k, t, r, q, v) in &cases {
            for ic in [true, false] {
                let price = bs_price_one(s, k, t, r, v, q, ic);
                let iv = implied_vol_one(price, s, k, t, r, q, ic);
                assert!((iv - v).abs() < 1e-5, "iv={iv} expected={v}");
            }
        }
    }

    #[test]
    fn option_backtest_basic() {
        let n = 10usize;
        let premium: Vec<f64> = vec![5.0, 5.0, 6.0, 6.0, 7.0, 7.0, 8.0, 8.0, 9.0, 9.0];
        let signs = [1i32];
        let qty = [1.0f64];
        let mult = [100.0f64];
        let exp = [8i64];
        let mut ent = vec![0u8; n];
        let mut ext = vec![0u8; n];
        ent[1] = 1;
        ext[4] = 1;
        let day_end = [9i64];
        let mut day_eq = [0.0f64; 1];
        let mut pnls = [0.0f64; 8];
        let mut ei = [0i64; 8];
        let mut xi = [0i64; 8];
        let mut reason = [0i32; 8];
        let mut ev = [0.0f64; 8];
        let mut xv = [0.0f64; 8];
        let mut fees = [0.0f64; 8];
        let r = simulate_options_core(
            &premium,
            &signs,
            &qty,
            &mult,
            &exp,
            1,
            n,
            &ent,
            &ext,
            &day_end,
            10_000.0,
            1.0,
            0.01,
            0,
            &mut day_eq,
            &mut pnls,
            &mut ei,
            &mut xi,
            &mut reason,
            &mut ev,
            &mut xv,
            &mut fees,
        );
        assert_eq!(r.n_trades, 1);
        assert_eq!(ei[0], 2);
        assert_eq!(xi[0], 5);
        let exp_pnl = (6.93 - 6.06) * 100.0 - 2.0;
        assert!((pnls[0] - exp_pnl).abs() < 1e-9, "{}", pnls[0]);
    }
}
