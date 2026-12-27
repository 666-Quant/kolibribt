//! Streaming pure-Rust CSV reader -> typed column table (zero-copy into NumPy).
use crate::io_bin::{table_to_bin, BinTable, IoTable};
use std::ffi::CStr;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::os::raw::c_char;

fn split_csv_line(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_q = false;
    for ch in line.trim_end_matches(['\r', '\n']).chars() {
        match ch {
            '"' => in_q = !in_q,
            ',' if !in_q => { out.push(std::mem::take(&mut cur)); }
            _ => cur.push(ch),
        }
    }
    out.push(cur);
    out
}

fn is_ts_name(s: &str) -> bool {
    matches!(s.to_ascii_lowercase().as_str(), "ts_event" | "timestamp" | "ts" | "time" | "datetime" | "date")
}

enum ColAcc {
    F(Vec<f64>),
    I(Vec<i64>),
    Bad,
}

pub fn read_csv_table(path: &str) -> Result<IoTable, String> {
    let file = File::open(path).map_err(|e| format!("cannot read CSV: {e}"))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut line = String::new();
    if reader.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
        return Err("empty CSV file".to_string());
    }
    let headers = split_csv_line(line.trim_end_matches(['\r', '\n']));
    let ncols = headers.len();
    let ts_flags: Vec<bool> = headers.iter().map(|h| is_ts_name(h)).collect();
    let mut cols: Vec<ColAcc> = (0..ncols)
        .map(|c| if ts_flags[c] { ColAcc::I(Vec::with_capacity(1024)) } else { ColAcc::F(Vec::with_capacity(1024)) })
        .collect();
    let mut parts_idx: Vec<(usize, usize)> = Vec::with_capacity(ncols);
    let mut owned_parts: Vec<String> = Vec::new();

    loop {
        line.clear();
        let nread = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if nread == 0 { break; }
        let t = line.trim();
        if t.is_empty() { continue; }
        let quoted = t.contains('"');
        if quoted {
            owned_parts = split_csv_line(t);
            if owned_parts.len() < ncols { continue; }
        } else {
            parts_idx.clear();
            let b = t.as_bytes();
            let mut start = 0usize;
            for i in 0..=b.len() {
                if i == b.len() || b[i] == b',' {
                    let mut a = start;
                    let mut e = i;
                    while a < e && b[a].is_ascii_whitespace() { a += 1; }
                    while e > a && b[e - 1].is_ascii_whitespace() { e -= 1; }
                    parts_idx.push((a, e));
                    start = i + 1;
                }
            }
            if parts_idx.len() < ncols { continue; }
        }
        for c in 0..ncols {
            if matches!(cols[c], ColAcc::Bad) { continue; }
            let raw = if quoted {
                owned_parts[c].trim()
            } else {
                let (a, e) = parts_idx[c];
                &t[a..e]
            };
            if ts_flags[c] {
                match raw.parse::<i64>() {
                    Ok(x) => if let ColAcc::I(v) = &mut cols[c] { v.push(x); },
                    Err(_) => { cols[c] = ColAcc::Bad; }
                }
            } else if raw.is_empty() || raw.eq_ignore_ascii_case("nan") {
                if let ColAcc::F(v) = &mut cols[c] { v.push(f64::NAN); }
            } else {
                match raw.parse::<f64>() {
                    Ok(x) => if let ColAcc::F(v) = &mut cols[c] { v.push(x); },
                    Err(_) => { cols[c] = ColAcc::Bad; }
                }
            }
        }
    }
    let mut tbl = IoTable::new();
    for (c, col) in cols.into_iter().enumerate() {
        match col {
            ColAcc::I(v) if !v.is_empty() => tbl.push_i64(&headers[c], v),
            ColAcc::F(v) if !v.is_empty() => tbl.push_f64(&headers[c], v),
            _ => {}
        }
    }
    Ok(tbl)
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
    match read_csv_table(p) {
        Ok(t) => {
            let b = table_to_bin(&t);
            write_bin(&b, out_ptr, out_len)
        }
        Err(_) => 3,
    }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_free_bin(p: *mut u8, len: usize) {
    if !p.is_null() && len > 0 {
        let _ = Vec::<u8>::from_raw_parts(p, len, len);
    }
}

#[allow(dead_code)]
fn _bin_table_unused(_: &mut BinTable) {}
