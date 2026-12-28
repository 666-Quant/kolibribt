//! Compact binary table format for Rust -> Python IO (no giant JSON strings).
//! Layout: u32 LE header_len | JSON header {"n":N,"cols":[{"name":str,"type":"f64"|"i64","off":byte_off,"n":N}]} | raw column bytes (LE).
pub struct BinTable {
    pub names: Vec<String>,
    pub types: Vec<u8>, // 0=f64, 1=i64
    pub data: Vec<Vec<u8>>,
    pub n: usize,
}
impl Default for BinTable {
    fn default() -> Self {
        Self::new()
    }
}
impl BinTable {
    pub fn new() -> Self {
        Self {
            names: Vec::new(),
            types: Vec::new(),
            data: Vec::new(),
            n: 0,
        }
    }
    pub fn add_f64(&mut self, name: &str, vals: &[f64]) {
        if self.n == 0 {
            self.n = vals.len();
        }
        self.names.push(name.to_string());
        self.types.push(0);
        let mut b = Vec::with_capacity(vals.len() * 8);
        #[cfg(target_endian = "little")]
        unsafe {
            let bytes = std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 8);
            b.extend_from_slice(bytes);
        }
        #[cfg(not(target_endian = "little"))]
        for v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        self.data.push(b);
    }
    pub fn add_i64(&mut self, name: &str, vals: &[i64]) {
        if self.n == 0 {
            self.n = vals.len();
        }
        self.names.push(name.to_string());
        self.types.push(1);
        let mut b = Vec::with_capacity(vals.len() * 8);
        #[cfg(target_endian = "little")]
        unsafe {
            let bytes = std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 8);
            b.extend_from_slice(bytes);
        }
        #[cfg(not(target_endian = "little"))]
        for v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        self.data.push(b);
    }
    pub fn finish(self) -> Vec<u8> {
        let mut off = 0usize;
        let mut cols = Vec::new();
        for (i, name) in self.names.iter().enumerate() {
            let mut esc = String::new();
            for ch in name.chars() {
                if ch == '"' {
                    esc.push('\\');
                }
                esc.push(ch);
            }
            let t = if self.types[i] == 1 { "i64" } else { "f64" };
            cols.push(format!(
                "{{\"name\":\"{}\",\"type\":\"{}\",\"off\":{},\"n\":{}}}",
                esc, t, off, self.n
            ));
            off += self.data[i].len();
        }
        let header = format!("{{\"n\":{},\"cols\":[{}]}}", self.n, cols.join(","));
        let hb = header.as_bytes();
        let mut out = Vec::with_capacity(4 + hb.len() + off);
        out.extend_from_slice(&(hb.len() as u32).to_le_bytes());
        out.extend_from_slice(hb);
        for d in self.data {
            out.extend_from_slice(&d);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Zero-copy typed table handle (Rust-owned column buffers)
// ---------------------------------------------------------------------------
use arrow_array::{Array, ArrayRef, Float64Array, Int64Array};
use std::ffi::CStr;
use std::os::raw::c_char;

pub enum ColData {
    F64(Vec<f64>),
    I64(Vec<i64>),
    ArrowF64(ArrayRef),
    ArrowI64(ArrayRef),
    /// Zero-copy multi-batch Arrow chunks (lifetime of underlying Arrow buffers
    /// is kept alive by the table handle).
    ArrowF64Chunks(Vec<ArrayRef>),
    ArrowI64Chunks(Vec<ArrayRef>),
}

pub struct IoTable {
    pub cols: Vec<(String, ColData)>,
}

impl Default for IoTable {
    fn default() -> Self {
        Self::new()
    }
}
impl IoTable {
    pub fn new() -> Self {
        Self { cols: Vec::new() }
    }
    pub fn push_f64(&mut self, name: &str, vals: Vec<f64>) {
        self.cols.push((name.to_string(), ColData::F64(vals)));
    }
    pub fn push_i64(&mut self, name: &str, vals: Vec<i64>) {
        self.cols.push((name.to_string(), ColData::I64(vals)));
    }
}

impl ColData {
    pub fn len(&self) -> usize {
        match self {
            ColData::F64(v) => v.len(),
            ColData::I64(v) => v.len(),
            ColData::ArrowF64(a) | ColData::ArrowI64(a) => a.len(),
            ColData::ArrowF64Chunks(v) | ColData::ArrowI64Chunks(v) => {
                v.iter().map(|a| a.len()).sum()
            }
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn as_f64(&self) -> &[f64] {
        match self {
            ColData::F64(v) => v,
            ColData::ArrowF64(a) => a
                .as_any()
                .downcast_ref::<Float64Array>()
                .map(|x| x.values().as_ref())
                .unwrap_or(&[]),
            _ => &[],
        }
    }
    pub fn as_i64(&self) -> &[i64] {
        match self {
            ColData::I64(v) => v,
            ColData::ArrowI64(a) => a
                .as_any()
                .downcast_ref::<Int64Array>()
                .map(|x| x.values().as_ref())
                .unwrap_or(&[]),
            _ => &[],
        }
    }
    pub fn ptr(&self) -> *mut std::ffi::c_void {
        match self {
            ColData::F64(v) => v.as_ptr() as *mut std::ffi::c_void,
            ColData::I64(v) => v.as_ptr() as *mut std::ffi::c_void,
            ColData::ArrowF64(a) => a
                .as_any()
                .downcast_ref::<Float64Array>()
                .map(|x| x.values().as_ptr() as *mut std::ffi::c_void)
                .unwrap_or(std::ptr::null_mut()),
            ColData::ArrowI64(a) => a
                .as_any()
                .downcast_ref::<Int64Array>()
                .map(|x| x.values().as_ptr() as *mut std::ffi::c_void)
                .unwrap_or(std::ptr::null_mut()),
            _ => std::ptr::null_mut(),
        }
    }
    /// Number of zero-copy chunks exposed for this column.
    pub fn chunk_count(&self) -> usize {
        match self {
            ColData::F64(_) | ColData::I64(_) => 1,
            ColData::ArrowF64(_) | ColData::ArrowI64(_) => 1,
            ColData::ArrowF64Chunks(v) | ColData::ArrowI64Chunks(v) => v.len(),
        }
    }
    pub fn chunk_ptr(&self, k: usize) -> *mut std::ffi::c_void {
        match self {
            ColData::F64(v) => {
                if k == 0 {
                    v.as_ptr() as *mut std::ffi::c_void
                } else {
                    std::ptr::null_mut()
                }
            }
            ColData::I64(v) => {
                if k == 0 {
                    v.as_ptr() as *mut std::ffi::c_void
                } else {
                    std::ptr::null_mut()
                }
            }
            ColData::ArrowF64(a) => {
                if k == 0 {
                    a.as_any()
                        .downcast_ref::<Float64Array>()
                        .map(|x| x.values().as_ptr() as *mut std::ffi::c_void)
                        .unwrap_or(std::ptr::null_mut())
                } else {
                    std::ptr::null_mut()
                }
            }
            ColData::ArrowI64(a) => {
                if k == 0 {
                    a.as_any()
                        .downcast_ref::<Int64Array>()
                        .map(|x| x.values().as_ptr() as *mut std::ffi::c_void)
                        .unwrap_or(std::ptr::null_mut())
                } else {
                    std::ptr::null_mut()
                }
            }
            ColData::ArrowF64Chunks(v) => v
                .get(k)
                .and_then(|a| a.as_any().downcast_ref::<Float64Array>())
                .map(|x| x.values().as_ptr() as *mut std::ffi::c_void)
                .unwrap_or(std::ptr::null_mut()),
            ColData::ArrowI64Chunks(v) => v
                .get(k)
                .and_then(|a| a.as_any().downcast_ref::<Int64Array>())
                .map(|x| x.values().as_ptr() as *mut std::ffi::c_void)
                .unwrap_or(std::ptr::null_mut()),
        }
    }
    pub fn chunk_len(&self, k: usize) -> usize {
        match self {
            ColData::F64(v) => {
                if k == 0 {
                    v.len()
                } else {
                    0
                }
            }
            ColData::I64(v) => {
                if k == 0 {
                    v.len()
                } else {
                    0
                }
            }
            ColData::ArrowF64(a) | ColData::ArrowI64(a) => {
                if k == 0 {
                    a.len()
                } else {
                    0
                }
            }
            ColData::ArrowF64Chunks(v) | ColData::ArrowI64Chunks(v) => {
                v.get(k).map(|a| a.len()).unwrap_or(0)
            }
        }
    }
}

pub fn table_to_bin(tbl: &IoTable) -> Vec<u8> {
    let mut bt = BinTable::new();
    for (name, data) in &tbl.cols {
        match data {
            ColData::F64(v) => bt.add_f64(name, v),
            ColData::I64(v) => bt.add_i64(name, v),
            ColData::ArrowF64(_) => bt.add_f64(name, data.as_f64()),
            ColData::ArrowI64(_) => bt.add_i64(name, data.as_i64()),
            ColData::ArrowF64Chunks(chunks) => {
                let mut all: Vec<f64> = Vec::with_capacity(data.len());
                for a in chunks {
                    if let Some(x) = a.as_any().downcast_ref::<Float64Array>() {
                        all.extend_from_slice(x.values());
                    }
                }
                bt.add_f64(name, &all);
            }
            ColData::ArrowI64Chunks(chunks) => {
                let mut all: Vec<i64> = Vec::with_capacity(data.len());
                for a in chunks {
                    if let Some(x) = a.as_any().downcast_ref::<Int64Array>() {
                        all.extend_from_slice(x.values());
                    }
                }
                bt.add_i64(name, &all);
            }
        }
    }
    bt.finish()
}

unsafe fn cpath<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    CStr::from_ptr(p).to_str().ok()
}

unsafe fn open_table(path: *const c_char, fmt: i32, wanted: Option<&[String]>) -> *mut IoTable {
    let Some(p) = cpath(path) else {
        return std::ptr::null_mut();
    };
    let tbl = match fmt {
        0 => crate::io_csv::read_csv_table_proj(p, wanted),
        1 => crate::io_parquet::read_parquet_table_proj(p, wanted),
        2 => crate::io_parquet::read_feather_table_proj(p, wanted),
        _ => Err("unsupported format".to_string()),
    };
    match tbl {
        Ok(t) => Box::into_raw(Box::new(t)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_open(path: *const c_char, fmt: i32) -> *mut IoTable {
    open_table(path, fmt, None)
}

/// Open with column projection pushdown. `names` is an array of UTF-8 byte
/// pointers with lengths in `lens`. Unknown names are ignored (matching the
/// historical read-all-then-filter behaviour).
#[no_mangle]
pub unsafe extern "C" fn kbt_io_open_proj(
    path: *const c_char,
    fmt: i32,
    names: *const *const u8,
    lens: *const usize,
    n_names: usize,
) -> *mut IoTable {
    if n_names == 0 {
        return Box::into_raw(Box::new(IoTable::new()));
    }
    if names.is_null() || lens.is_null() {
        return std::ptr::null_mut();
    }
    let nptrs = std::slice::from_raw_parts(names, n_names);
    let nlens = std::slice::from_raw_parts(lens, n_names);
    let mut wanted = Vec::with_capacity(n_names);
    for i in 0..n_names {
        if nptrs[i].is_null() {
            continue;
        }
        let raw = std::slice::from_raw_parts(nptrs[i], nlens[i]);
        if let Ok(s) = std::str::from_utf8(raw) {
            wanted.push(s.to_string());
        }
    }
    open_table(path, fmt, Some(&wanted))
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_table_ncols(h: *const IoTable) -> usize {
    if h.is_null() {
        return 0;
    }
    let t = &*h;
    t.cols.len()
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_col_name_ptr(h: *const IoTable, i: usize) -> *const u8 {
    if h.is_null() {
        return std::ptr::null();
    }
    let t = &*h;
    if i >= t.cols.len() {
        return std::ptr::null();
    }
    t.cols[i].0.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_col_name_len(h: *const IoTable, i: usize) -> usize {
    if h.is_null() {
        return 0;
    }
    let t = &*h;
    if i >= t.cols.len() {
        return 0;
    }
    t.cols[i].0.len()
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_col_type(h: *const IoTable, i: usize) -> i32 {
    if h.is_null() {
        return -1;
    }
    let t = &*h;
    if i >= t.cols.len() {
        return -1;
    }
    match t.cols[i].1 {
        ColData::F64(_) | ColData::ArrowF64(_) | ColData::ArrowF64Chunks(_) => 0,
        ColData::I64(_) | ColData::ArrowI64(_) | ColData::ArrowI64Chunks(_) => 1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_col_chunk_count(h: *const IoTable, i: usize) -> usize {
    if h.is_null() {
        return 0;
    }
    let t = &*h;
    t.cols.get(i).map(|(_, d)| d.chunk_count()).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_col_chunk_ptr(
    h: *const IoTable,
    i: usize,
    k: usize,
) -> *mut std::ffi::c_void {
    if h.is_null() {
        return std::ptr::null_mut();
    }
    let t = &*h;
    t.cols
        .get(i)
        .map(|(_, d)| d.chunk_ptr(k))
        .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_col_chunk_len(h: *const IoTable, i: usize, k: usize) -> usize {
    if h.is_null() {
        return 0;
    }
    let t = &*h;
    t.cols.get(i).map(|(_, d)| d.chunk_len(k)).unwrap_or(0)
}

/// Open with column projection while preserving multi-batch Arrow chunks
/// zero-copy (use `kbt_io_col_chunk_count/ptr/len` to read chunks).
#[no_mangle]
pub unsafe extern "C" fn kbt_io_open_chunks(
    path: *const c_char,
    fmt: i32,
    names: *const *const u8,
    lens: *const usize,
    n_names: usize,
) -> *mut IoTable {
    let Some(p) = cpath(path) else {
        return std::ptr::null_mut();
    };
    let wanted = if n_names == 0 {
        None
    } else {
        writable_wanted_from_c(names, lens, n_names)
    };
    match crate::io_parquet::read_arrow_chunks(p, fmt, wanted.as_deref()) {
        Ok(t) => Box::into_raw(Box::new(t)),
        Err(_) => std::ptr::null_mut(),
    }
}

unsafe fn writable_wanted_from_c(
    names: *const *const u8,
    lens: *const usize,
    n_names: usize,
) -> Option<Vec<String>> {
    if names.is_null() || lens.is_null() {
        return None;
    }
    let nptrs = std::slice::from_raw_parts(names, n_names);
    let nlens = std::slice::from_raw_parts(lens, n_names);
    let mut wanted = Vec::with_capacity(n_names);
    for i in 0..n_names {
        if nptrs[i].is_null() {
            continue;
        }
        let raw = std::slice::from_raw_parts(nptrs[i], nlens[i]);
        if let Ok(s) = std::str::from_utf8(raw) {
            wanted.push(s.to_string());
        }
    }
    Some(wanted)
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_col_len(h: *const IoTable, i: usize) -> usize {
    if h.is_null() {
        return 0;
    }
    let t = &*h;
    if i >= t.cols.len() {
        return 0;
    }
    t.cols[i].1.len()
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_col_ptr(h: *const IoTable, i: usize) -> *mut std::ffi::c_void {
    if h.is_null() {
        return std::ptr::null_mut();
    }
    let t = &*h;
    if i >= t.cols.len() {
        return std::ptr::null_mut();
    }
    t.cols[i].1.ptr()
}

unsafe fn wanted_from_c(
    names: *const *const u8,
    lens: *const usize,
    n_names: usize,
) -> Option<Vec<String>> {
    if n_names == 0 || names.is_null() || lens.is_null() {
        return None;
    }
    let nptrs = std::slice::from_raw_parts(names, n_names);
    let nlens = std::slice::from_raw_parts(lens, n_names);
    let mut wanted = Vec::with_capacity(n_names);
    for i in 0..n_names {
        if nptrs[i].is_null() {
            continue;
        }
        let raw = std::slice::from_raw_parts(nptrs[i], nlens[i]);
        if let Ok(s) = std::str::from_utf8(raw) {
            wanted.push(s.to_string());
        }
    }
    Some(wanted)
}

/// Native Sierra `.scid` bar loader. `limit < 0` means all remaining records.
#[no_mangle]
pub unsafe extern "C" fn kbt_scid_to_table(
    path: *const c_char,
    timeframe_ns: i64,
    start: usize,
    limit: i64,
    names: *const *const u8,
    lens: *const usize,
    n_names: usize,
) -> *mut IoTable {
    let Some(p) = cpath(path) else {
        return std::ptr::null_mut();
    };
    let lim = if limit < 0 {
        None
    } else {
        Some(limit as usize)
    };
    let wanted = wanted_from_c(names, lens, n_names);
    match crate::io_sierra::read_scid_table(p, timeframe_ns, start, lim, wanted.as_deref()) {
        Ok(t) => Box::into_raw(Box::new(t)),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Native Sierra `.scid` raw tick-event loader. `limit < 0` means all remaining records.
#[no_mangle]
pub unsafe extern "C" fn kbt_scid_ticks_to_table(
    path: *const c_char,
    start: usize,
    limit: i64,
    names: *const *const u8,
    lens: *const usize,
    n_names: usize,
) -> *mut IoTable {
    let Some(p) = cpath(path) else {
        return std::ptr::null_mut();
    };
    let lim = if limit < 0 {
        None
    } else {
        Some(limit as usize)
    };
    let wanted = wanted_from_c(names, lens, n_names);
    match crate::io_sierra::read_scid_ticks_table(p, start, lim, wanted.as_deref()) {
        Ok(t) => Box::into_raw(Box::new(t)),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Native Sierra `.depth` L2 snapshot loader.
#[no_mangle]
pub unsafe extern "C" fn kbt_depth_to_table(
    path: *const c_char,
    price_multiplier: f64,
    levels: usize,
    timeframe_ns: i64,
    start: usize,
    limit: i64,
    names: *const *const u8,
    lens: *const usize,
    n_names: usize,
) -> *mut IoTable {
    let Some(p) = cpath(path) else {
        return std::ptr::null_mut();
    };
    let lim = if limit < 0 {
        None
    } else {
        Some(limit as usize)
    };
    let wanted = wanted_from_c(names, lens, n_names);
    match crate::io_sierra::read_depth_table(
        p,
        price_multiplier,
        levels,
        timeframe_ns,
        start,
        lim,
        wanted.as_deref(),
    ) {
        Ok(t) => Box::into_raw(Box::new(t)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_table_free(h: *mut IoTable) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}
