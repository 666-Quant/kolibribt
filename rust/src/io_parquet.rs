//! Streaming pure-Rust Parquet / Arrow-IPC reader -> typed column table.
use crate::io_bin::{table_to_bin, IoTable};
use arrow_array::{Array, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray, UInt32Array, UInt64Array};
use arrow_schema::Field;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use arrow_ipc::reader::FileReader;
use std::ffi::CStr;
use std::fs::File;
use std::os::raw::c_char;

fn is_ts_name(s: &str) -> bool {
    matches!(s.to_ascii_lowercase().as_str(), "ts_event" | "timestamp" | "ts" | "time" | "datetime" | "date")
}

struct Acc {
    name: String,
    is_int: bool,
    f: Vec<f64>,
    i: Vec<i64>,
    ok: bool,
}

fn append_i64(col: &dyn Array, acc: &mut Acc) -> bool {
    macro_rules! int_ty {
        ($t:ty) => {
            if let Some(a) = col.as_any().downcast_ref::<$t>() {
                if a.null_count() == 0 {
                    acc.i.extend(a.values().iter().map(|&v| v as i64));
                } else {
                    for i in 0..a.len() {
                        acc.i.push(if a.is_null(i) { 0 } else { a.value(i) as i64 });
                    }
                }
                return true;
            }
        };
    }
    int_ty!(Int64Array);
    int_ty!(Int32Array);
    int_ty!(UInt64Array);
    int_ty!(UInt32Array);
    int_ty!(TimestampNanosecondArray);
    int_ty!(TimestampMicrosecondArray);
    int_ty!(TimestampMillisecondArray);
    int_ty!(TimestampSecondArray);
    false
}

fn append_f64(col: &dyn Array, acc: &mut Acc) -> bool {
    if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
        if a.null_count() == 0 {
            acc.f.extend_from_slice(a.values());
        } else {
            for i in 0..a.len() {
                acc.f.push(if a.is_null(i) { f64::NAN } else { a.value(i) });
            }
        }
        return true;
    }
    macro_rules! num_ty {
        ($t:ty) => {
            if let Some(a) = col.as_any().downcast_ref::<$t>() {
                if a.null_count() == 0 {
                    acc.f.extend(a.values().iter().map(|&v| v as f64));
                } else {
                    for i in 0..a.len() {
                        acc.f.push(if a.is_null(i) { f64::NAN } else { a.value(i) as f64 });
                    }
                }
                return true;
            }
        };
    }
    num_ty!(Float32Array);
    num_ty!(Int64Array);
    num_ty!(Int32Array);
    num_ty!(UInt64Array);
    num_ty!(UInt32Array);
    if let Some(a) = col.as_any().downcast_ref::<BooleanArray>() {
        acc.f.reserve(a.len());
        for i in 0..a.len() {
            acc.f.push(if a.is_null(i) { f64::NAN } else if a.value(i) { 1.0 } else { 0.0 });
        }
        return true;
    }
    false
}

fn make_accs(fields: &[Field], capacity: usize) -> Vec<Acc> {
    fields.iter().map(|f| {
        let is_int = is_ts_name(f.name());
        Acc {
            name: f.name().clone(), is_int,
            f: if is_int { Vec::new() } else { Vec::with_capacity(capacity) },
            i: if is_int { Vec::with_capacity(capacity) } else { Vec::new() },
            ok: true,
        }
    }).collect()
}

fn feed_batches(fields: Vec<Field>, batches: impl Iterator<Item = Result<arrow_array::RecordBatch, String>>, capacity: usize) -> IoTable {
    let mut accs = make_accs(&fields, capacity);
    for batch in batches {
        let Ok(batch) = batch else { continue; };
        for (c, acc) in accs.iter_mut().enumerate() {
            if !acc.ok { continue; }
            if c >= batch.num_columns() { continue; }
            let col = batch.column(c).as_ref();
            let good = if acc.is_int { append_i64(col, acc) } else { append_f64(col, acc) };
            if !good {
                acc.ok = false;
                acc.f.clear();
                acc.f.shrink_to_fit();
                acc.i.clear();
                acc.i.shrink_to_fit();
            }
        }
    }
    let mut tbl = IoTable::new();
    for acc in accs {
        if !acc.ok { continue; }
        if acc.is_int { tbl.push_i64(&acc.name, acc.i); } else { tbl.push_f64(&acc.name, acc.f); }
    }
    tbl
}

pub fn read_parquet_table(path: &str) -> Result<IoTable, String> {
    let file = File::open(path).map_err(|e| format!("open: {e}"))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| format!("parquet: {e}"))?;
    let fields: Vec<Field> = builder.schema().fields().iter().map(|f| f.as_ref().clone()).collect();
    let nrows = builder.metadata().file_metadata().num_rows().max(0) as usize;
    let reader = builder.build().map_err(|e| format!("reader: {e}"))?;
    let iter = reader.map(|b| b.map_err(|e| format!("batch: {e}")));
    Ok(feed_batches(fields, iter, nrows))
}

pub fn read_feather_table(path: &str) -> Result<IoTable, String> {
    let file = File::open(path).map_err(|e| format!("open: {e}"))?;
    let reader = FileReader::try_new(file, None).map_err(|e| format!("ipc: {e}"))?;
    let fields: Vec<Field> = reader.schema().fields().iter().map(|f| f.as_ref().clone()).collect();
    let iter = reader.map(|b| b.map_err(|e| format!("batch: {e}")));
    Ok(feed_batches(fields, iter, 1024))
}

unsafe fn write_bin(bin: &[u8], out_ptr: *mut *mut u8, out_len: *mut usize) -> i32 {
    let mut v = bin.to_vec();
    *out_ptr = v.as_mut_ptr();
    *out_len = v.len();
    std::mem::forget(v);
    0
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_parquet_to_bin(path: *const c_char, out_ptr: *mut *mut u8, out_len: *mut usize) -> i32 {
    let Ok(p) = CStr::from_ptr(path).to_str() else { return 3; };
    match read_parquet_table(p) { Ok(t) => { let b = table_to_bin(&t); write_bin(&b, out_ptr, out_len) } Err(_) => 3 }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_feather_to_bin(path: *const c_char, out_ptr: *mut *mut u8, out_len: *mut usize) -> i32 {
    let Ok(p) = CStr::from_ptr(path).to_str() else { return 3; };
    match read_feather_table(p) { Ok(t) => { let b = table_to_bin(&t); write_bin(&b, out_ptr, out_len) } Err(_) => 3 }
}
