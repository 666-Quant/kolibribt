//! Compact binary table format for Rust -> Python IO (no giant JSON strings).
//! Layout: u32 LE header_len | JSON header {"n":N,"cols":[{"name":str,"type":"f64"|"i64","off":byte_off,"n":N}]} | raw column bytes (LE).
pub struct BinTable {
    pub names: Vec<String>,
    pub types: Vec<u8>, // 0=f64, 1=i64
    pub data: Vec<Vec<u8>>,
    pub n: usize,
}
impl BinTable {
    pub fn new() -> Self { Self { names: Vec::new(), types: Vec::new(), data: Vec::new(), n: 0 } }
    pub fn add_f64(&mut self, name: &str, vals: &[f64]) {
        if self.n == 0 { self.n = vals.len(); }
        self.names.push(name.to_string()); self.types.push(0);
        let mut b = Vec::with_capacity(vals.len() * 8);
        #[cfg(target_endian = "little")]
        unsafe {
            let bytes = std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 8);
            b.extend_from_slice(bytes);
        }
        #[cfg(not(target_endian = "little"))]
        for v in vals { b.extend_from_slice(&v.to_le_bytes()); }
        self.data.push(b);
    }
    pub fn add_i64(&mut self, name: &str, vals: &[i64]) {
        if self.n == 0 { self.n = vals.len(); }
        self.names.push(name.to_string()); self.types.push(1);
        let mut b = Vec::with_capacity(vals.len() * 8);
        #[cfg(target_endian = "little")]
        unsafe {
            let bytes = std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 8);
            b.extend_from_slice(bytes);
        }
        #[cfg(not(target_endian = "little"))]
        for v in vals { b.extend_from_slice(&v.to_le_bytes()); }
        self.data.push(b);
    }
    pub fn finish(self) -> Vec<u8> {
        let mut off = 0usize;
        let mut cols = Vec::new();
        for (i, name) in self.names.iter().enumerate() {
            let mut esc = String::new();
            for ch in name.chars() { if ch == '"' { esc.push('\\'); } esc.push(ch); }
            let t = if self.types[i] == 1 { "i64" } else { "f64" };
            cols.push(format!("{{\"name\":\"{}\",\"type\":\"{}\",\"off\":{},\"n\":{}}}", esc, t, off, self.n));
            off += self.data[i].len();
        }
        let header = format!("{{\"n\":{},\"cols\":[{}]}}", self.n, cols.join(","));
        let hb = header.as_bytes();
        let mut out = Vec::with_capacity(4 + hb.len() + off);
        out.extend_from_slice(&(hb.len() as u32).to_le_bytes());
        out.extend_from_slice(hb);
        for d in self.data { out.extend_from_slice(&d); }
        out
    }
}
