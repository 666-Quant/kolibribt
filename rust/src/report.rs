//! Native HTML tearsheet helpers (SVG polyline formatting).

fn fmt1(v: f64) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v.is_infinite() {
        if v > 0.0 {
            "inf".to_string()
        } else {
            "-inf".to_string()
        }
    } else {
        format!("{:.1}", v)
    }
}

pub fn svg_polyline(values: &[f64], width: i32, height: i32, color: &str) -> String {
    let n = values.len();
    if n == 0 {
        return String::new();
    }
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for &v in values {
        if v < vmin {
            vmin = v;
        }
        if v > vmax {
            vmax = v;
        }
    }
    if !vmin.is_finite() || !vmax.is_finite() {
        // Fall back to Python formatting semantics for non-finite input.
        let mut smin = f64::INFINITY;
        let mut smax = f64::NEG_INFINITY;
        for &v in values {
            if v.is_nan() {
                smin = f64::NAN;
                smax = f64::NAN;
                break;
            }
            if v < smin {
                smin = v;
            }
            if v > smax {
                smax = v;
            }
        }
        vmin = smin;
        vmax = smax;
    }
    let mut vmax_eff = vmax;
    if vmax_eff == vmin {
        vmax_eff = vmin + 1.0;
    }
    let w = width as f64;
    let h = height as f64;
    let mut pts = String::with_capacity(n * 10);
    for i in 0..n {
        let x = if n == 1 {
            2.0
        } else if i + 1 == n {
            w - 2.0
        } else {
            2.0 + (w - 4.0) * (i as f64) / ((n - 1) as f64)
        };
        let y = h - 2.0 - (values[i] - vmin) / (vmax_eff - vmin) * (h - 4.0);
        if i > 0 {
            pts.push(' ');
        }
        pts.push_str(&fmt1(x));
        pts.push(',');
        pts.push_str(&fmt1(y));
    }
    format!(
        "<svg viewBox=\"0 0 {w} {h}\" width=\"100%\" height=\"{h}\" xmlns=\"http://www.w3.org/2000/svg\" role=\"img\"><polyline fill=\"none\" stroke=\"{color}\" stroke-width=\"1.5\" points=\"{pts}\"/></svg>",
        w = width, h = height, color = color, pts = pts
    )
}

#[no_mangle]
pub unsafe extern "C" fn kbt_report_svg_polyline(
    values: *const f64,
    n: usize,
    width: i32,
    height: i32,
    color: *const u8,
    color_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if n == 0 || values.is_null() {
        *out_ptr = std::ptr::null_mut();
        *out_len = 0;
        return 0;
    }
    let vals = std::slice::from_raw_parts(values, n);
    let col_bytes = if color_len == 0 || color.is_null() {
        &b""[..]
    } else {
        std::slice::from_raw_parts(color, color_len)
    };
    let Ok(color_s) = std::str::from_utf8(col_bytes) else {
        return 1;
    };
    let s = svg_polyline(vals, width, height, color_s);
    if s.is_empty() {
        *out_ptr = std::ptr::null_mut();
        *out_len = 0;
        return 0;
    }
    let boxed: Box<[u8]> = s.into_bytes().into_boxed_slice();
    let len = boxed.len();
    let raw = Box::into_raw(boxed) as *mut u8;
    *out_ptr = raw;
    *out_len = len;
    0
}

#[no_mangle]
pub unsafe extern "C" fn kbt_report_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let slice = std::slice::from_raw_parts_mut(ptr, len);
    let _ = Box::from_raw(slice as *mut [u8]);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn polyline_basic() {
        let s = svg_polyline(&[1.0, 2.0], 720, 160, "#2563eb");
        assert!(s.contains("<svg"));
        assert!(s.contains("points=\"2.0,158.0 718.0,2.0\""));
        assert_eq!(svg_polyline(&[], 720, 160, "#000"), "");
    }
}
