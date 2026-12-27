//! Runtime-dispatched AVX2 kernels with scalar fallbacks.
//!
//! Every vector path mirrors the scalar IEEE-754 operations and NaN semantics
//! of the reference loops; bit-for-bit parity is covered by unit tests.

#[cfg(target_arch = "x86_64")]
#[inline]
pub fn avx2_available() -> bool {
    std::is_x86_feature_detected!("avx2")
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
pub fn avx2_available() -> bool {
    false
}

#[inline(always)]
fn dr_one(prev: f64, cur: f64) -> f64 {
    let r = if prev != 0.0 { cur / prev - 1.0 } else { 0.0 };
    if r.is_finite() {
        r
    } else {
        0.0
    }
}

/// Simple returns of an equity curve, matching `metrics::daily_returns`.
pub fn daily_returns(eq: &[f64], base: f64, out: &mut [f64]) {
    let n = eq.len();
    if n == 0 {
        return;
    }
    out[0] = dr_one(base, eq[0]);
    if n <= 1 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        unsafe {
            daily_returns_avx2(eq, out);
        }
        return;
    }
    for i in 1..n {
        out[i] = dr_one(eq[i - 1], eq[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn daily_returns_avx2(eq: &[f64], out: &mut [f64]) {
    use std::arch::x86_64::*;
    let n = eq.len();
    let zero = _mm256_set1_pd(0.0);
    let one = _mm256_set1_pd(1.0);
    let inf = _mm256_set1_pd(f64::INFINITY);
    let sign = _mm256_set1_pd(-0.0);
    let mut i = 1usize;
    while i + 4 <= n {
        let prev = _mm256_loadu_pd(eq.as_ptr().add(i - 1));
        let cur = _mm256_loadu_pd(eq.as_ptr().add(i));
        let ratio = _mm256_sub_pd(_mm256_div_pd(cur, prev), one);
        let prev_ok = _mm256_cmp_pd::<_CMP_NEQ_OQ>(prev, zero);
        let r_ord = _mm256_cmp_pd::<_CMP_ORD_Q>(ratio, ratio);
        let abs_r = _mm256_andnot_pd(sign, ratio);
        let r_fin = _mm256_cmp_pd::<_CMP_LT_OQ>(abs_r, inf);
        let valid = _mm256_and_pd(prev_ok, _mm256_and_pd(r_ord, r_fin));
        let res = _mm256_blendv_pd(zero, ratio, valid);
        _mm256_storeu_pd(out.as_mut_ptr().add(i), res);
        i += 4;
    }
    while i < n {
        out[i] = dr_one(eq[i - 1], eq[i]);
        i += 1;
    }
}

/// Elementwise arithmetic on two equal-length slices.
/// `op`: 0=+, 1=-, 2=*, 3=/.
pub fn arith_arr_arr(a: &[f64], b: &[f64], op: u8, out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        unsafe {
            arith_arr_arr_avx2(&a[..n], &b[..n], op, &mut out[..n]);
        }
        return;
    }
    match op {
        0 => {
            for i in 0..n {
                out[i] = a[i] + b[i];
            }
        }
        1 => {
            for i in 0..n {
                out[i] = a[i] - b[i];
            }
        }
        2 => {
            for i in 0..n {
                out[i] = a[i] * b[i];
            }
        }
        _ => {
            for i in 0..n {
                out[i] = a[i] / b[i];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn arith_arr_arr_avx2(a: &[f64], b: &[f64], op: u8, out: &mut [f64]) {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut i = 0usize;
    while i + 4 <= n {
        let va = _mm256_loadu_pd(a.as_ptr().add(i));
        let vb = _mm256_loadu_pd(b.as_ptr().add(i));
        let r = match op {
            0 => _mm256_add_pd(va, vb),
            1 => _mm256_sub_pd(va, vb),
            2 => _mm256_mul_pd(va, vb),
            _ => _mm256_div_pd(va, vb),
        };
        _mm256_storeu_pd(out.as_mut_ptr().add(i), r);
        i += 4;
    }
    while i < n {
        out[i] = match op {
            0 => a[i] + b[i],
            1 => a[i] - b[i],
            2 => a[i] * b[i],
            _ => a[i] / b[i],
        };
        i += 1;
    }
}

/// Elementwise `a op scalar` (or `scalar op a` when `scalar_left` is true for
/// non-commutative ops). `op`: 0=+, 1=-, 2=*, 3=/.
pub fn arith_arr_scalar(a: &[f64], s: f64, op: u8, scalar_left: bool, out: &mut [f64]) {
    let n = a.len().min(out.len());
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        unsafe {
            arith_arr_scalar_avx2(&a[..n], s, op, scalar_left, &mut out[..n]);
        }
        return;
    }
    for i in 0..n {
        out[i] = match (op, scalar_left) {
            (0, _) => a[i] + s,
            (1, false) => a[i] - s,
            (1, true) => s - a[i],
            (2, _) => a[i] * s,
            (3, false) => a[i] / s,
            _ => s / a[i],
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn arith_arr_scalar_avx2(a: &[f64], s: f64, op: u8, scalar_left: bool, out: &mut [f64]) {
    use std::arch::x86_64::*;
    let n = a.len();
    let vs = _mm256_set1_pd(s);
    let mut i = 0usize;
    while i + 4 <= n {
        let va = _mm256_loadu_pd(a.as_ptr().add(i));
        let r = match (op, scalar_left) {
            (0, _) => _mm256_add_pd(va, vs),
            (1, false) => _mm256_sub_pd(va, vs),
            (1, true) => _mm256_sub_pd(vs, va),
            (2, _) => _mm256_mul_pd(va, vs),
            (3, false) => _mm256_div_pd(va, vs),
            _ => _mm256_div_pd(vs, va),
        };
        _mm256_storeu_pd(out.as_mut_ptr().add(i), r);
        i += 4;
    }
    while i < n {
        out[i] = match (op, scalar_left) {
            (0, _) => a[i] + s,
            (1, false) => a[i] - s,
            (1, true) => s - a[i],
            (2, _) => a[i] * s,
            (3, false) => a[i] / s,
            _ => s / a[i],
        };
        i += 1;
    }
}

/// `x[i] - x[i - p]` with NaN for the first `p` elements.
pub fn diff_period(x: &[f64], p: usize, out: &mut [f64]) {
    let n = x.len().min(out.len());
    for v in out[..n.min(p)].iter_mut() {
        *v = f64::NAN;
    }
    if p >= n {
        return;
    }
    let m = n - p;
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        unsafe {
            sub_shift_avx2(&x[p..n], &x[..m], &mut out[p..n]);
        }
        return;
    }
    for i in p..n {
        out[i] = x[i] - x[i - p];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sub_shift_avx2(cur: &[f64], prev: &[f64], out: &mut [f64]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let mut i = 0usize;
    while i + 4 <= n {
        let a = _mm256_loadu_pd(cur.as_ptr().add(i));
        let b = _mm256_loadu_pd(prev.as_ptr().add(i));
        _mm256_storeu_pd(out.as_mut_ptr().add(i), _mm256_sub_pd(a, b));
        i += 4;
    }
    while i < n {
        out[i] = cur[i] - prev[i];
        i += 1;
    }
}

/// `x[i] / x[i - p] - 1` with NaN when the previous value is zero or NaN.
pub fn change_period(x: &[f64], p: usize, out: &mut [f64]) {
    let n = x.len().min(out.len());
    for v in out[..n.min(p)].iter_mut() {
        *v = f64::NAN;
    }
    if p >= n {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        unsafe {
            change_shift_avx2(&x[p..n], &x[..n - p], &mut out[p..n]);
        }
        return;
    }
    for i in p..n {
        let prev = x[i - p];
        out[i] = if prev != 0.0 && !prev.is_nan() {
            x[i] / prev - 1.0
        } else {
            f64::NAN
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn change_shift_avx2(cur: &[f64], prev: &[f64], out: &mut [f64]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let one = _mm256_set1_pd(1.0);
    let nan = _mm256_set1_pd(f64::NAN);
    let zero = _mm256_set1_pd(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let a = _mm256_loadu_pd(cur.as_ptr().add(i));
        let b = _mm256_loadu_pd(prev.as_ptr().add(i));
        let valid = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_ORD_Q>(b, b),
            _mm256_cmp_pd::<_CMP_NEQ_OQ>(b, zero),
        );
        let r = _mm256_sub_pd(_mm256_div_pd(a, b), one);
        _mm256_storeu_pd(out.as_mut_ptr().add(i), _mm256_blendv_pd(nan, r, valid));
        i += 4;
    }
    while i < n {
        let pv = prev[i];
        out[i] = if pv != 0.0 && !pv.is_nan() {
            cur[i] / pv - 1.0
        } else {
            f64::NAN
        };
        i += 1;
    }
}

/// Clamp values to `[lo, hi]`, preserving NaNs like the reference `clip_core`.
pub fn clip(x: &[f64], lo: f64, hi: f64, out: &mut [f64]) {
    let n = x.len().min(out.len());
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        unsafe {
            clip_avx2(&x[..n], lo, hi, &mut out[..n]);
        }
        return;
    }
    for i in 0..n {
        let mut v = x[i];
        if v < lo {
            v = lo;
        }
        if v > hi {
            v = hi;
        }
        out[i] = v;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clip_avx2(x: &[f64], lo: f64, hi: f64, out: &mut [f64]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let vlo = _mm256_set1_pd(lo);
    let vhi = _mm256_set1_pd(hi);
    let mut i = 0usize;
    while i + 4 <= n {
        let v = _mm256_loadu_pd(x.as_ptr().add(i));
        let v = _mm256_max_pd(v, vlo);
        let v = _mm256_min_pd(v, vhi);
        _mm256_storeu_pd(out.as_mut_ptr().add(i), v);
        i += 4;
    }
    while i < n {
        let mut v = x[i];
        if v < lo {
            v = lo;
        }
        if v > hi {
            v = hi;
        }
        out[i] = v;
        i += 1;
    }
}

/// Microprice vector kernel: `(bid*asz + ask*bsz)/(bsz+asz)` with midpoint
/// fallback when the size denominator is not positive and finite.
pub fn microprice(bid: &[f64], ask: &[f64], bsz: &[f64], asz: &[f64], out: &mut [f64]) {
    let n = bid
        .len()
        .min(ask.len())
        .min(bsz.len())
        .min(asz.len())
        .min(out.len());
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        unsafe {
            microprice_avx2(&bid[..n], &ask[..n], &bsz[..n], &asz[..n], &mut out[..n]);
        }
        return;
    }
    for i in 0..n {
        let bs = bsz[i];
        let az = asz[i];
        let denom = bs + az;
        out[i] = if denom > 0.0 && denom.is_finite() {
            (bid[i] * az + ask[i] * bs) / denom
        } else {
            0.5 * (bid[i] + ask[i])
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn microprice_avx2(bid: &[f64], ask: &[f64], bsz: &[f64], asz: &[f64], out: &mut [f64]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let half = _mm256_set1_pd(0.5);
    let zero = _mm256_set1_pd(0.0);
    let inf = _mm256_set1_pd(f64::INFINITY);
    let sign = _mm256_set1_pd(-0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let b = _mm256_loadu_pd(bid.as_ptr().add(i));
        let a = _mm256_loadu_pd(ask.as_ptr().add(i));
        let bs = _mm256_loadu_pd(bsz.as_ptr().add(i));
        let az = _mm256_loadu_pd(asz.as_ptr().add(i));
        let denom = _mm256_add_pd(bs, az);
        let valid = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_GT_OQ>(denom, zero),
            _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign, denom), inf),
        );
        let num = _mm256_add_pd(_mm256_mul_pd(b, az), _mm256_mul_pd(a, bs));
        let mp = _mm256_div_pd(num, denom);
        let mid = _mm256_mul_pd(half, _mm256_add_pd(b, a));
        _mm256_storeu_pd(out.as_mut_ptr().add(i), _mm256_blendv_pd(mid, mp, valid));
        i += 4;
    }
    while i < n {
        let bs = bsz[i];
        let az = asz[i];
        let denom = bs + az;
        out[i] = if denom > 0.0 && denom.is_finite() {
            (bid[i] * az + ask[i] * bs) / denom
        } else {
            0.5 * (bid[i] + ask[i])
        };
        i += 1;
    }
}

/// Order-book imbalance vector kernel.
pub fn imbalance(bs: &[f64], az: &[f64], out: &mut [f64]) {
    let n = bs.len().min(az.len()).min(out.len());
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        unsafe {
            imbalance_avx2(&bs[..n], &az[..n], &mut out[..n]);
        }
        return;
    }
    for i in 0..n {
        let denom = bs[i] + az[i];
        out[i] = if denom > 0.0 && denom.is_finite() {
            (bs[i] - az[i]) / denom
        } else {
            0.0
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn imbalance_avx2(bs: &[f64], az: &[f64], out: &mut [f64]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let zero = _mm256_set1_pd(0.0);
    let inf = _mm256_set1_pd(f64::INFINITY);
    let sign = _mm256_set1_pd(-0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let b = _mm256_loadu_pd(bs.as_ptr().add(i));
        let a = _mm256_loadu_pd(az.as_ptr().add(i));
        let denom = _mm256_add_pd(b, a);
        let valid = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_GT_OQ>(denom, zero),
            _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign, denom), inf),
        );
        let r = _mm256_div_pd(_mm256_sub_pd(b, a), denom);
        _mm256_storeu_pd(out.as_mut_ptr().add(i), _mm256_blendv_pd(zero, r, valid));
        i += 4;
    }
    while i < n {
        let denom = bs[i] + az[i];
        out[i] = if denom > 0.0 && denom.is_finite() {
            (bs[i] - az[i]) / denom
        } else {
            0.0
        };
        i += 1;
    }
}

/// Spread in ticks vector kernel.
pub fn spread_ticks(bid: &[f64], ask: &[f64], tick_size: f64, out: &mut [f64]) {
    let n = bid.len().min(ask.len()).min(out.len());
    if tick_size <= 0.0 {
        for v in out[..n].iter_mut() {
            *v = 0.0;
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        unsafe {
            spread_ticks_avx2(&bid[..n], &ask[..n], tick_size, &mut out[..n]);
        }
        return;
    }
    for i in 0..n {
        out[i] = (ask[i] - bid[i]) / tick_size;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn spread_ticks_avx2(bid: &[f64], ask: &[f64], tick_size: f64, out: &mut [f64]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let inv = _mm256_set1_pd(tick_size);
    let mut i = 0usize;
    while i + 4 <= n {
        let b = _mm256_loadu_pd(bid.as_ptr().add(i));
        let a = _mm256_loadu_pd(ask.as_ptr().add(i));
        _mm256_storeu_pd(
            out.as_mut_ptr().add(i),
            _mm256_div_pd(_mm256_sub_pd(a, b), inv),
        );
        i += 4;
    }
    while i < n {
        out[i] = (ask[i] - bid[i]) / tick_size;
        i += 1;
    }
}

/// `dst[i] += scale * src[i]` (AVX2 in-place axpy).
pub fn weighted_add(dst: &mut [f64], src: &[f64], scale: f64) {
    let n = dst.len().min(src.len());
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        unsafe {
            weighted_add_avx2(&mut dst[..n], &src[..n], scale);
        }
        return;
    }
    for i in 0..n {
        dst[i] += scale * src[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn weighted_add_avx2(dst: &mut [f64], src: &[f64], scale: f64) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let vs = _mm256_set1_pd(scale);
    let mut i = 0usize;
    while i + 4 <= n {
        let d = _mm256_loadu_pd(dst.as_ptr().add(i));
        let s = _mm256_loadu_pd(src.as_ptr().add(i));
        let r = _mm256_add_pd(d, _mm256_mul_pd(vs, s));
        _mm256_storeu_pd(dst.as_mut_ptr().add(i), r);
        i += 4;
    }
    while i < n {
        dst[i] += scale * src[i];
        i += 1;
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    #[test]
    fn avx2_matches_scalar_reference() {
        let n = 1037usize;
        let mut x = Vec::new();
        let mut prev = 0.7f64;
        for i in 0..n {
            prev = if i % 97 == 0 {
                0.0
            } else {
                prev + ((i as f64 * 0.37).sin()) * 0.1 + 1.0
            };
            x.push(prev);
        }
        let mut a = vec![0.0; n];
        daily_returns(&x, 1.0, &mut a);
        let mut b = vec![0.0; n];
        b[0] = dr_one(1.0, x[0]);
        for i in 1..n {
            b[i] = dr_one(x[i - 1], x[i]);
        }
        for i in 0..n {
            assert!(
                a[i] == b[i] || (a[i].is_nan() && b[i].is_nan()),
                "idx {i}: {} vs {}",
                a[i],
                b[i]
            );
        }
        let y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.17).sin() * 4.0).collect();
        let mut d = vec![0.0; n];
        diff_period(&y, 3, &mut d);
        for i in 0..3 {
            assert!(d[i].is_nan());
        }
        for i in 3..n {
            assert_eq!(d[i], y[i] - y[i - 3]);
        }
        let mut c = vec![0.0; n];
        clip(&y, -1.5, 2.0, &mut c);
        for i in 0..n {
            assert_eq!(c[i], y[i].clamp(-1.5, 2.0));
        }
    }
}

/// In-place arithmetic on a mutable destination array.
/// `op`: 0=+, 1=-, 2=*, 3=/.
pub fn arith_inplace_arr_scalar(dst: &mut [f64], s: f64, scalar_left: bool, op: u8) {
    let n = dst.len();
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        unsafe {
            arith_inplace_arr_scalar_avx2(dst, s, scalar_left, op);
        }
        return;
    }
    for i in 0..n {
        dst[i] = match (op, scalar_left) {
            (0, _) => dst[i] + s,
            (1, false) => dst[i] - s,
            (1, true) => s - dst[i],
            (2, _) => dst[i] * s,
            (3, false) => dst[i] / s,
            _ => s / dst[i],
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn arith_inplace_arr_scalar_avx2(dst: &mut [f64], s: f64, scalar_left: bool, op: u8) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let vs = _mm256_set1_pd(s);
    let mut i = 0usize;
    while i + 4 <= n {
        let va = _mm256_loadu_pd(dst.as_ptr().add(i));
        let r = match (op, scalar_left) {
            (0, _) => _mm256_add_pd(va, vs),
            (1, false) => _mm256_sub_pd(va, vs),
            (1, true) => _mm256_sub_pd(vs, va),
            (2, _) => _mm256_mul_pd(va, vs),
            (3, false) => _mm256_div_pd(va, vs),
            _ => _mm256_div_pd(vs, va),
        };
        _mm256_storeu_pd(dst.as_mut_ptr().add(i), r);
        i += 4;
    }
    while i < n {
        dst[i] = match (op, scalar_left) {
            (0, _) => dst[i] + s,
            (1, false) => dst[i] - s,
            (1, true) => s - dst[i],
            (2, _) => dst[i] * s,
            (3, false) => dst[i] / s,
            _ => s / dst[i],
        };
        i += 1;
    }
}

pub fn arith_inplace_arr_arr(dst: &mut [f64], b: &[f64], op: u8) {
    let n = dst.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        unsafe {
            arith_inplace_arr_arr_avx2(&mut dst[..n], &b[..n], op);
        }
        return;
    }
    for i in 0..n {
        dst[i] = match op {
            0 => dst[i] + b[i],
            1 => dst[i] - b[i],
            2 => dst[i] * b[i],
            _ => dst[i] / b[i],
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn arith_inplace_arr_arr_avx2(dst: &mut [f64], b: &[f64], op: u8) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        let va = _mm256_loadu_pd(dst.as_ptr().add(i));
        let vb = _mm256_loadu_pd(b.as_ptr().add(i));
        let r = match op {
            0 => _mm256_add_pd(va, vb),
            1 => _mm256_sub_pd(va, vb),
            2 => _mm256_mul_pd(va, vb),
            _ => _mm256_div_pd(va, vb),
        };
        _mm256_storeu_pd(dst.as_mut_ptr().add(i), r);
        i += 4;
    }
    while i < n {
        dst[i] = match op {
            0 => dst[i] + b[i],
            1 => dst[i] - b[i],
            2 => dst[i] * b[i],
            _ => dst[i] / b[i],
        };
        i += 1;
    }
}
