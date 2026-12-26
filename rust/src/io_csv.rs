//! Minimal pure-Rust CSV reader -> compact binary table (io_bin).
use crate::io_bin::BinTable;
use std::ffi::CStr;
use std::os::raw::c_char;

fn split_csv_line(line: &str) -> Vec<String> {
    let mut out = Vec::new(); let mut cur = String::new(); let mut in_q = false;
    for ch in line.trim_end_matches(['\r', '\n']).chars() {
        match ch { '"' => in_q = !in_q, ',' if !in_q => { out.push(std::mem::take(&mut cur)); }, _ => cur.push(ch) }
    }
    out.push(cur); out
}
fn is_ts_name(s: &str) -> bool {
    matches!(s.to_ascii_lowercase().as_str(), "ts_event" | "timestamp" | "ts" | "time" | "datetime" | "date")
}
fn parse_csv(path: &str) -> Result<Vec<u8>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read CSV: {e}"))?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let headers = split_csv_line(lines.next().ok_or_else(|| "empty CSV file".to_string())?);
    let ncols = headers.len();
    let ts_flags: Vec<bool> = headers.iter().map(|h| is_ts_name(h)).collect();
    let mut cols_f: Vec<Vec<f64>> = (0..ncols).map(|_| Vec::new()).collect();
    let mut cols_i: Vec<Vec<i64>> = (0..ncols).map(|_| Vec::new()).collect();
    let mut ok = vec![true; ncols];
    let mut parts_buf: Vec<&str> = Vec::with_capacity(ncols);
    let mut owned_parts: Vec<String> = Vec::new();
    for line in lines {
        let quoted = line.contains('"');
        if quoted {
            owned_parts = split_csv_line(line);
            if owned_parts.len() < ncols { continue; }
        } else {
            parts_buf.clear();
            parts_buf.extend(line.split(','));
            if parts_buf.len() < ncols { continue; }
        }
        for c in 0..ncols {
            if !ok[c] { continue; }
            let raw = if quoted { owned_parts[c].trim() } else { parts_buf[c].trim() };
            if ts_flags[c] {
                match raw.parse::<i64>() {
                    Ok(x) => cols_i[c].push(x),
                    Err(_) => ok[c] = false,
                }
            } else if raw.is_empty() || raw.eq_ignore_ascii_case("nan") {
                cols_f[c].push(f64::NAN);
            } else {
                match raw.parse::<f64>() {
                    Ok(x) => cols_f[c].push(x),
                    Err(_) => ok[c] = false,
                }
            }
        }
    }
    let mut tbl = BinTable::new();
    for (c, name) in headers.iter().enumerate() {
        if !ok[c] { continue; }
        if ts_flags[c] {
            if !cols_i[c].is_empty() { tbl.add_i64(name, &cols_i[c]); }
        } else if !cols_f[c].is_empty() {
            tbl.add_f64(name, &cols_f[c]);
        }
    }
    Ok(tbl.finish())
}
unsafe fn write_bin(bin: &[u8], out_ptr: *mut *mut u8, out_len: *mut usize) -> i32 {
    let mut v = ManuallyDropVec(bin.to_vec());
    *out_ptr = v.0.as_mut_ptr();
    *out_len = v.0.len();
    std::mem::forget(std::mem::replace(&mut v.0, Vec::new()));
    0
}
struct ManuallyDropVec(Vec<u8>);
#[no_mangle]
pub unsafe extern "C" fn kbt_io_csv_to_bin(path: *const c_char, out_ptr: *mut *mut u8, out_len: *mut usize) -> i32 {
    let Ok(p) = CStr::from_ptr(path).to_str() else { return 3; };
    match parse_csv(p) { Ok(b) => write_bin(&b, out_ptr, out_len), Err(_) => 3 }
}
#[no_mangle]
pub unsafe extern "C" fn kbt_io_free_bin(p: *mut u8, len: usize) {
    if !p.is_null() && len > 0 { let _ = Vec::<u8>::from_raw_parts(p, len, len); }
}
