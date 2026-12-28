//! Streaming pure-Rust Parquet / Arrow-IPC reader -> typed column table.
use crate::io_bin::{table_to_bin, ColData, IoTable};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray, UInt32Array, UInt64Array,
};
use arrow_ipc::reader::FileReader;
use arrow_schema::Field;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ProjectionMask;
use std::ffi::CStr;
use std::fs::File;
use std::os::raw::c_char;

fn is_ts_name(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "ts_event" | "timestamp" | "ts" | "time" | "datetime" | "date"
    )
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
                        acc.f.push(if a.is_null(i) {
                            f64::NAN
                        } else {
                            a.value(i) as f64
                        });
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
            acc.f.push(if a.is_null(i) {
                f64::NAN
            } else if a.value(i) {
                1.0
            } else {
                0.0
            });
        }
        return true;
    }
    false
}

fn make_accs(fields: &[Field], capacity: usize) -> Vec<Acc> {
    fields
        .iter()
        .map(|f| {
            let is_int = is_ts_name(f.name());
            Acc {
                name: f.name().clone(),
                is_int,
                f: if is_int {
                    Vec::new()
                } else {
                    Vec::with_capacity(capacity)
                },
                i: if is_int {
                    Vec::with_capacity(capacity)
                } else {
                    Vec::new()
                },
                ok: true,
            }
        })
        .collect()
}

fn feed_batches(
    fields: Vec<Field>,
    batches: impl Iterator<Item = Result<arrow_array::RecordBatch, String>>,
    capacity: usize,
) -> IoTable {
    let mut accs = make_accs(&fields, capacity);
    for batch in batches {
        let Ok(batch) = batch else {
            continue;
        };
        for (c, acc) in accs.iter_mut().enumerate() {
            if !acc.ok {
                continue;
            }
            if c >= batch.num_columns() {
                continue;
            }
            let col = batch.column(c).as_ref();
            let good = if acc.is_int {
                append_i64(col, acc)
            } else {
                append_f64(col, acc)
            };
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
        if !acc.ok {
            continue;
        }
        if acc.is_int {
            tbl.push_i64(&acc.name, acc.i);
        } else {
            tbl.push_f64(&acc.name, acc.f);
        }
    }
    tbl
}

fn single_batch_table(fields: &[Field], batch: &arrow_array::RecordBatch) -> Option<IoTable> {
    let mut tbl = IoTable::new();
    for (c, field) in fields.iter().enumerate() {
        if c >= batch.num_columns() {
            return None;
        }
        let arr = batch.column(c).clone();
        let is_int = is_ts_name(field.name());
        if is_int {
            if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() {
                if a.null_count() == 0 {
                    tbl.cols
                        .push((field.name().clone(), ColData::ArrowI64(arr.clone())));
                    continue;
                }
            }
            let mut acc = Acc {
                name: field.name().clone(),
                is_int: true,
                f: Vec::new(),
                i: Vec::with_capacity(arr.len()),
                ok: true,
            };
            if append_i64(arr.as_ref(), &mut acc) {
                tbl.push_i64(field.name(), acc.i);
                continue;
            }
            return None;
        } else {
            if let Some(a) = arr.as_any().downcast_ref::<Float64Array>() {
                if a.null_count() == 0 {
                    tbl.cols
                        .push((field.name().clone(), ColData::ArrowF64(arr.clone())));
                    continue;
                }
            }
            let mut acc = Acc {
                name: field.name().clone(),
                is_int: false,
                f: Vec::with_capacity(arr.len()),
                i: Vec::new(),
                ok: true,
            };
            if append_f64(arr.as_ref(), &mut acc) {
                tbl.push_f64(field.name(), acc.f);
                continue;
            }
            return None;
        }
    }
    Some(tbl)
}

fn projection_indices(fields: &[Field], wanted: &[String]) -> Vec<usize> {
    fields
        .iter()
        .enumerate()
        .filter(|(_, f)| wanted.iter().any(|w| w == f.name()))
        .map(|(i, _)| i)
        .collect()
}

pub fn read_parquet_table(path: &str) -> Result<IoTable, String> {
    read_parquet_table_proj(path, None)
}

pub fn read_parquet_table_proj(path: &str, wanted: Option<&[String]>) -> Result<IoTable, String> {
    let file = File::open(path).map_err(|e| format!("open: {e}"))?;
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| format!("parquet: {e}"))?;
    let all_fields: Vec<Field> = builder
        .schema()
        .fields()
        .iter()
        .map(|f| f.as_ref().clone())
        .collect();
    let indices: Vec<usize> = match wanted {
        None => (0..all_fields.len()).collect(),
        Some(names) => projection_indices(&all_fields, names),
    };
    if indices.is_empty() {
        return Ok(IoTable::new());
    }
    let fields: Vec<Field> = indices.iter().map(|&i| all_fields[i].clone()).collect();
    let nrows = builder.metadata().file_metadata().num_rows().max(0) as usize;
    let builder = if indices.len() == all_fields.len() {
        builder
    } else {
        let mask = ProjectionMask::roots(builder.parquet_schema(), indices.iter().copied());
        builder.with_projection(mask)
    };
    let reader = if nrows > 0 {
        builder
            .with_batch_size(nrows)
            .build()
            .map_err(|e| format!("reader: {e}"))?
    } else {
        builder.build().map_err(|e| format!("reader: {e}"))?
    };
    let mut batches: Vec<arrow_array::RecordBatch> = Vec::new();
    for b in reader {
        batches.push(b.map_err(|e| format!("batch: {e}"))?);
    }
    if batches.len() == 1 {
        if let Some(t) = single_batch_table(&fields, &batches[0]) {
            return Ok(t);
        }
    }
    let iter = batches
        .into_iter()
        .map(Ok::<arrow_array::RecordBatch, String>);
    Ok(feed_batches(fields, iter, nrows))
}

pub fn read_feather_table(path: &str) -> Result<IoTable, String> {
    read_feather_table_proj(path, None)
}

pub fn read_feather_table_proj(path: &str, wanted: Option<&[String]>) -> Result<IoTable, String> {
    let file0 = File::open(path).map_err(|e| format!("open: {e}"))?;
    let reader0 = FileReader::try_new(file0, None).map_err(|e| format!("ipc: {e}"))?;
    let all_fields: Vec<Field> = reader0
        .schema()
        .fields()
        .iter()
        .map(|f| f.as_ref().clone())
        .collect();
    let indices: Vec<usize> = match wanted {
        None => (0..all_fields.len()).collect(),
        Some(names) => projection_indices(&all_fields, names),
    };
    if indices.is_empty() {
        return Ok(IoTable::new());
    }
    let fields: Vec<Field> = indices.iter().map(|&i| all_fields[i].clone()).collect();
    let file = File::open(path).map_err(|e| format!("open: {e}"))?;
    let reader = if wanted.is_some() && indices.len() != all_fields.len() {
        FileReader::try_new(file, Some(indices)).map_err(|e| format!("ipc: {e}"))?
    } else {
        FileReader::try_new(file, None).map_err(|e| format!("ipc: {e}"))?
    };
    let mut batches: Vec<arrow_array::RecordBatch> = Vec::new();
    for b in reader {
        batches.push(b.map_err(|e| format!("batch: {e}"))?);
    }
    if batches.len() == 1 {
        if let Some(t) = single_batch_table(&fields, &batches[0]) {
            return Ok(t);
        }
    }
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    let iter = batches
        .into_iter()
        .map(Ok::<arrow_array::RecordBatch, String>);
    Ok(feed_batches(fields, iter, total_rows))
}

unsafe fn write_bin(bin: &[u8], out_ptr: *mut *mut u8, out_len: *mut usize) -> i32 {
    let mut v = bin.to_vec();
    *out_ptr = v.as_mut_ptr();
    *out_len = v.len();
    std::mem::forget(v);
    0
}

fn chunks_table(fields: &[Field], batches: &[arrow_array::RecordBatch]) -> Option<IoTable> {
    if batches.is_empty() {
        return Some(IoTable::new());
    }
    let mut cols: Vec<(String, Vec<ArrayRef>, bool)> = Vec::with_capacity(fields.len());
    for (c, field) in fields.iter().enumerate() {
        let is_int = is_ts_name(field.name());
        let mut chunks: Vec<ArrayRef> = Vec::with_capacity(batches.len());
        for batch in batches {
            if c >= batch.num_columns() {
                return None;
            }
            let arr = batch.column(c);
            if arr.null_count() != 0 {
                return None;
            }
            if is_int {
                if arr.as_any().downcast_ref::<Int64Array>().is_none() {
                    return None;
                }
            } else if arr.as_any().downcast_ref::<Float64Array>().is_none() {
                return None;
            }
            chunks.push(arr.clone());
        }
        cols.push((field.name().clone(), chunks, is_int));
    }
    let mut tbl = IoTable::new();
    for (name, chunks, is_int) in cols {
        if is_int {
            tbl.cols.push((name, ColData::ArrowI64Chunks(chunks)));
        } else {
            tbl.cols.push((name, ColData::ArrowF64Chunks(chunks)));
        }
    }
    Some(tbl)
}

/// Read Parquet/Feather preserving multi-batch Arrow chunks zero-copy when
/// columns are plain non-null Float64/Int64 (timestamp) arrays; falls back to
/// a contiguous copied table if types/nulls require conversion.
pub fn read_arrow_chunks(
    path: &str,
    fmt: i32,
    wanted: Option<&[String]>,
) -> Result<IoTable, String> {
    match fmt {
        1 => {
            let file = File::open(path).map_err(|e| format!("open: {e}"))?;
            let builder = ParquetRecordBatchReaderBuilder::try_new(file)
                .map_err(|e| format!("parquet: {e}"))?;
            let all_fields: Vec<Field> = builder
                .schema()
                .fields()
                .iter()
                .map(|f| f.as_ref().clone())
                .collect();
            let indices: Vec<usize> = match wanted {
                None => (0..all_fields.len()).collect(),
                Some(names) => projection_indices(&all_fields, names),
            };
            if indices.is_empty() {
                return Ok(IoTable::new());
            }
            let fields: Vec<Field> = indices.iter().map(|&i| all_fields[i].clone()).collect();
            let builder = if indices.len() == all_fields.len() {
                builder
            } else {
                let mask = ProjectionMask::roots(builder.parquet_schema(), indices.iter().copied());
                builder.with_projection(mask)
            };
            let reader = builder.build().map_err(|e| format!("reader: {e}"))?;
            let mut batches = Vec::new();
            for b in reader {
                batches.push(b.map_err(|e| format!("batch: {e}"))?);
            }
            if let Some(t) = chunks_table(&fields, &batches) {
                return Ok(t);
            }
            read_parquet_table_proj(path, wanted)
        }
        2 => {
            let file0 = File::open(path).map_err(|e| format!("open: {e}"))?;
            let reader0 = FileReader::try_new(file0, None).map_err(|e| format!("ipc: {e}"))?;
            let all_fields: Vec<Field> = reader0
                .schema()
                .fields()
                .iter()
                .map(|f| f.as_ref().clone())
                .collect();
            let indices: Vec<usize> = match wanted {
                None => (0..all_fields.len()).collect(),
                Some(names) => projection_indices(&all_fields, names),
            };
            if indices.is_empty() {
                return Ok(IoTable::new());
            }
            let fields: Vec<Field> = indices.iter().map(|&i| all_fields[i].clone()).collect();
            let file = File::open(path).map_err(|e| format!("open: {e}"))?;
            let reader = if wanted.is_some() && indices.len() != all_fields.len() {
                FileReader::try_new(file, Some(indices)).map_err(|e| format!("ipc: {e}"))?
            } else {
                FileReader::try_new(file, None).map_err(|e| format!("ipc: {e}"))?
            };
            let mut batches = Vec::new();
            for b in reader {
                batches.push(b.map_err(|e| format!("batch: {e}"))?);
            }
            if let Some(t) = chunks_table(&fields, &batches) {
                return Ok(t);
            }
            read_feather_table_proj(path, wanted)
        }
        _ => Err("unsupported format".to_string()),
    }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_parquet_to_bin(
    path: *const c_char,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    let Ok(p) = CStr::from_ptr(path).to_str() else {
        return 3;
    };
    match read_parquet_table(p) {
        Ok(t) => {
            let b = table_to_bin(&t);
            write_bin(&b, out_ptr, out_len)
        }
        Err(_) => 3,
    }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_feather_to_bin(
    path: *const c_char,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    let Ok(p) = CStr::from_ptr(path).to_str() else {
        return 3;
    };
    match read_feather_table(p) {
        Ok(t) => {
            let b = table_to_bin(&t);
            write_bin(&b, out_ptr, out_len)
        }
        Err(_) => 3,
    }
}
