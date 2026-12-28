//! Streaming pure-Rust CSV reader -> typed column table (zero-copy into NumPy).
use crate::io_bin::{table_to_bin, IoTable};
use std::ffi::CStr;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::os::raw::c_char;

fn split_csv_line(line: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_q = false;
    let mut chars = line.trim_end_matches(['\r', '\n']).chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                if in_q {
                    if chars.peek() == Some(&'"') {
                        cur.push('"');
                        chars.next();
                    } else {
                        in_q = false;
                    }
                } else if cur.is_empty() {
                    in_q = true;
                } else {
                    // Treat embedded quotes in unquoted fields as literal like
                    // a lenient reader, but keep quote state for RFC-style
                    // quoted fields at field start.
                    cur.push('"');
                }
            }
            ',' if !in_q => {
                out.push(std::mem::take(&mut cur));
            }
            _ => cur.push(ch),
        }
    }
    if in_q {
        return Err("CSV parse error: unterminated quoted field".to_string());
    }
    out.push(cur);
    Ok(out)
}

fn is_ts_name(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "ts_event" | "timestamp" | "ts" | "time" | "datetime" | "date"
    )
}

enum ColAcc {
    F(Vec<f64>),
    I(Vec<i64>),
    Bad,
}

impl ColAcc {
    #[inline]
    fn new(is_ts: bool) -> Self {
        if is_ts {
            ColAcc::I(Vec::with_capacity(1024))
        } else {
            ColAcc::F(Vec::with_capacity(1024))
        }
    }
    #[inline]
    fn push_i64(&mut self, x: i64) {
        match self {
            ColAcc::I(v) => v.push(x),
            _ => *self = ColAcc::Bad,
        }
    }
    #[inline]
    fn push_f64(&mut self, x: f64) {
        match self {
            ColAcc::F(v) => v.push(x),
            _ => *self = ColAcc::Bad,
        }
    }
    #[inline]
    fn parse_i64(&mut self, raw: &str) {
        if matches!(self, ColAcc::Bad) {
            return;
        }
        match raw.parse::<i64>() {
            Ok(x) => self.push_i64(x),
            Err(_) => *self = ColAcc::Bad,
        }
    }
    #[inline]
    fn parse_f64(&mut self, raw: &str) {
        if matches!(self, ColAcc::Bad) {
            return;
        }
        if raw.is_empty() || raw.eq_ignore_ascii_case("nan") {
            self.push_f64(f64::NAN);
        } else {
            match raw.parse::<f64>() {
                Ok(x) => self.push_f64(x),
                Err(_) => *self = ColAcc::Bad,
            }
        }
    }
    #[inline]
    fn parse_f64_bytes(&mut self, raw: &[u8]) {
        if matches!(self, ColAcc::Bad) {
            return;
        }
        if raw.is_empty() || raw.eq_ignore_ascii_case(b"nan") {
            self.push_f64(f64::NAN);
        } else {
            match bytes_as_str(raw).and_then(|s| s.parse::<f64>().ok()) {
                Some(x) => self.push_f64(x),
                None => *self = ColAcc::Bad,
            }
        }
    }
    #[inline]
    fn parse_i64_bytes(&mut self, raw: &[u8]) {
        if matches!(self, ColAcc::Bad) {
            return;
        }
        match bytes_as_str(raw).and_then(|s| s.parse::<i64>().ok()) {
            Some(x) => self.push_i64(x),
            None => *self = ColAcc::Bad,
        }
    }
}

#[inline]
fn bytes_as_str(b: &[u8]) -> Option<&str> {
    if b.is_ascii() {
        Some(unsafe { std::str::from_utf8_unchecked(b) })
    } else {
        std::str::from_utf8(b).ok()
    }
}

fn merge_into(dst: &mut ColAcc, src: ColAcc) {
    if matches!(dst, ColAcc::Bad) {
        return;
    }
    match src {
        ColAcc::F(w) => {
            if let ColAcc::F(v) = dst {
                v.extend(w);
            } else {
                *dst = ColAcc::Bad;
            }
        }
        ColAcc::I(w) => {
            if let ColAcc::I(v) = dst {
                v.extend(w);
            } else {
                *dst = ColAcc::Bad;
            }
        }
        ColAcc::Bad => *dst = ColAcc::Bad,
    }
}

fn parse_lines<R: BufRead>(
    reader: &mut R,
    ncols: usize,
    selected: &[usize],
    out_index: &[usize],
    ts_flags: &[bool],
) -> Result<Vec<ColAcc>, String> {
    let out_ncols = selected.len();
    let mut cols: Vec<ColAcc> = (0..out_ncols).map(|c| ColAcc::new(ts_flags[c])).collect();
    let mut line: Vec<u8> = Vec::with_capacity(1024);
    let mut lineno = 1usize;
    loop {
        line.clear();
        let nread = reader
            .read_until(b'\n', &mut line)
            .map_err(|e| e.to_string())?;
        if nread == 0 {
            break;
        }
        lineno += 1;
        let mut a = 0usize;
        let mut e = line.len();
        while a < e && line[a].is_ascii_whitespace() {
            a += 1;
        }
        while e > a && line[e - 1].is_ascii_whitespace() {
            e -= 1;
        }
        if a >= e {
            continue;
        }
        let t = &line[a..e];
        if t.contains(&b'"') {
            let tstr = std::str::from_utf8(t).map_err(|_| "invalid UTF-8 in CSV".to_string())?;
            let owned_parts = split_csv_line(tstr).map_err(|e| format!("{e} at line {lineno}"))?;
            if owned_parts.len() > ncols {
                return Err(format!(
                    "CSV parse error at line {lineno}: expected {ncols} fields, got {}",
                    owned_parts.len()
                ));
            }
            for oi in 0..out_ncols {
                let idx = selected[oi];
                let raw = owned_parts.get(idx).map(|s| s.trim()).unwrap_or("");
                if ts_flags[oi] {
                    cols[oi].parse_i64(raw);
                } else {
                    cols[oi].parse_f64(raw);
                }
            }
        } else {
            let nfields = t.iter().filter(|&&b| b == b',').count() + 1;
            if nfields > ncols {
                return Err(format!(
                    "CSV parse error at line {lineno}: expected {ncols} fields, got {nfields}"
                ));
            }
            let mut field_idx = 0usize;
            for raw in t.split(|&b| b == b',') {
                let oi = out_index[field_idx];
                if oi != usize::MAX && !matches!(cols[oi], ColAcc::Bad) {
                    let mut sa = 0usize;
                    let mut ea = raw.len();
                    while sa < ea && raw[sa].is_ascii_whitespace() {
                        sa += 1;
                    }
                    while ea > sa && raw[ea - 1].is_ascii_whitespace() {
                        ea -= 1;
                    }
                    let cell = &raw[sa..ea];
                    if ts_flags[oi] {
                        cols[oi].parse_i64_bytes(cell);
                    } else {
                        cols[oi].parse_f64_bytes(cell);
                    }
                }
                field_idx += 1;
            }
            // Pandas pads missing trailing fields with NaN; do the same for
            // selected float columns.
            while field_idx < ncols {
                let oi = out_index[field_idx];
                if oi != usize::MAX && !matches!(cols[oi], ColAcc::Bad) {
                    if ts_flags[oi] {
                        cols[oi].parse_i64_bytes(b"");
                    } else {
                        cols[oi].parse_f64_bytes(b"");
                    }
                }
                field_idx += 1;
            }
        }
    }
    Ok(cols)
}

fn next_line_start(file: &mut File, pos: u64, file_len: u64) -> Result<u64, String> {
    if pos >= file_len {
        return Ok(file_len);
    }
    file.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
    let mut buf = [0u8; 65536];
    let mut cur = pos;
    loop {
        let n = file.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            return Ok(file_len);
        }
        if let Some(i) = buf[..n].iter().position(|&b| b == b'\n') {
            return Ok(cur + i as u64 + 1);
        }
        cur += n as u64;
    }
}

/// Streaming CSV parser with optional column projection and parallel chunk
/// parsing for large files. Only selected fields are converted.
pub fn read_csv_table(path: &str) -> Result<IoTable, String> {
    read_csv_table_proj(path, None)
}

pub fn read_csv_table_proj(path: &str, wanted: Option<&[String]>) -> Result<IoTable, String> {
    let mut file = File::open(path).map_err(|e| format!("cannot read CSV: {e}"))?;
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut header_line: Vec<u8> = Vec::with_capacity(512);
    if file_len == 0 {
        return Err("empty CSV file".to_string());
    }
    {
        let mut hr = BufReader::new(&mut file);
        if hr
            .read_until(b'\n', &mut header_line)
            .map_err(|e| e.to_string())?
            == 0
        {
            return Err("empty CSV file".to_string());
        }
    }
    let header_end = header_line.len() as u64;
    let mut header_str =
        std::str::from_utf8(&header_line[..]).map_err(|_| "invalid UTF-8 header".to_string())?;
    header_str = header_str.strip_prefix('\u{feff}').unwrap_or(header_str);
    let headers = split_csv_line(header_str.trim_end_matches(['\r', '\n']))
        .map_err(|e| format!("{e} in header"))?;
    let ncols = headers.len();
    if ncols == 0 {
        return Err("CSV parse error: empty header".to_string());
    }
    {
        let mut seen = std::collections::BTreeSet::new();
        for h in &headers {
            if h.is_empty() {
                return Err("CSV parse error: empty column name".to_string());
            }
            if !seen.insert(h.clone()) {
                return Err(format!("CSV parse error: duplicate column name {h:?}"));
            }
        }
    }
    let selected: Vec<usize> = (0..ncols)
        .filter(|&c| match wanted {
            None => true,
            Some(names) => names.iter().any(|w| w == &headers[c]),
        })
        .collect();
    if wanted.is_some() && selected.is_empty() {
        return Ok(IoTable::new());
    }
    let out_ncols = selected.len();
    let mut out_index: Vec<usize> = vec![usize::MAX; ncols];
    for (oi, &c) in selected.iter().enumerate() {
        out_index[c] = oi;
    }
    let ts_flags: Vec<bool> = selected.iter().map(|&c| is_ts_name(&headers[c])).collect();
    let data_len = file_len.saturating_sub(header_end);
    let workers = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(4)
        .min((data_len / (2 * 1024 * 1024)).max(1) as usize);
    let use_parallel = workers > 1 && data_len >= 2 * 1024 * 1024;
    let cols: Vec<ColAcc> = if !use_parallel {
        let mut f = File::open(path).map_err(|e| format!("cannot read CSV: {e}"))?;
        f.seek(SeekFrom::Start(header_end))
            .map_err(|e| e.to_string())?;
        let mut br = BufReader::with_capacity(1 << 20, f.take(data_len));
        parse_lines(&mut br, ncols, &selected, &out_index, &ts_flags)?
    } else {
        let mut bounds = Vec::with_capacity(workers + 1);
        bounds.push(header_end);
        let mut bf = File::open(path).map_err(|e| format!("cannot read CSV: {e}"))?;
        for j in 1..workers {
            let raw = header_end + (data_len * j as u64) / workers as u64;
            let b = next_line_start(&mut bf, raw, file_len)?;
            bounds.push(b.max(*bounds.last().unwrap()));
        }
        bounds.push(file_len);
        let results: Vec<Result<Vec<ColAcc>, String>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for w in 0..workers {
                let start = bounds[w];
                let end = bounds[w + 1];
                if start >= end {
                    continue;
                }
                let selected_ref = &selected;
                let out_index_ref = &out_index;
                let ts_ref = &ts_flags;
                handles.push(scope.spawn(move || -> Result<Vec<ColAcc>, String> {
                    let mut f = File::open(path).map_err(|e| format!("cannot read CSV: {e}"))?;
                    f.seek(SeekFrom::Start(start)).map_err(|e| e.to_string())?;
                    let mut br = BufReader::with_capacity(1 << 20, f.take(end - start));
                    parse_lines(&mut br, ncols, selected_ref, out_index_ref, ts_ref)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err("CSV worker panicked".to_string()))
                })
                .collect()
        });
        let mut merged: Vec<ColAcc> = (0..out_ncols).map(|c| ColAcc::new(ts_flags[c])).collect();
        for res in results {
            let accs = res?;
            for (dst, src) in merged.iter_mut().zip(accs) {
                merge_into(dst, src);
            }
        }
        merged
    };
    let mut tbl = IoTable::new();
    for (oi, col) in cols.into_iter().enumerate() {
        match col {
            ColAcc::I(v) if !v.is_empty() => tbl.push_i64(&headers[selected[oi]], v),
            ColAcc::F(v) if !v.is_empty() => tbl.push_f64(&headers[selected[oi]], v),
            _ => {}
        }
    }
    Ok(tbl)
}

unsafe fn write_bin(bin: &[u8], out_ptr: *mut *mut u8, out_len: *mut usize) -> i32 {
    let mut v = ManuallyDropVec(bin.to_vec());
    *out_ptr = v.0.as_mut_ptr();
    *out_len = v.0.len();
    std::mem::forget(std::mem::take(&mut v.0));
    0
}
struct ManuallyDropVec(Vec<u8>);

#[no_mangle]
pub unsafe extern "C" fn kbt_io_csv_to_bin(
    path: *const c_char,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    let Ok(p) = CStr::from_ptr(path).to_str() else {
        return 3;
    };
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
