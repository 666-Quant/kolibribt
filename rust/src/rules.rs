//! Safe rule expression DSL (pure Rust): parser, validator and evaluator.
//! Mirrors `kolibribt/rules.py` / the generated legacy Python expressions.

use crate::indicators as ind;
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::CStr;
use std::os::raw::c_char;
use std::sync::Arc;

#[derive(Clone, Debug)]
enum Tok {
    Num(f64),
    Ident(String),
    Op(String),
    LParen,
    RParen,
    Comma,
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let b = src.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || (c == b'.' && i + 1 < b.len() && b[i + 1].is_ascii_digit()) {
            let start = i;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                i += 1;
            }
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                let save = i;
                i += 1;
                if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
                    i += 1;
                }
                if i < b.len() && b[i].is_ascii_digit() {
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                } else {
                    i = save;
                }
            }
            let txt = std::str::from_utf8(&b[start..i]).map_err(|_| "invalid number")?;
            let v: f64 = txt.parse().map_err(|_| format!("invalid number: {txt}"))?;
            out.push(Tok::Num(v));
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let s = std::str::from_utf8(&b[start..i]).map_err(|_| "invalid identifier")?;
            out.push(Tok::Ident(s.to_string()));
            continue;
        }
        let two = if i + 1 < b.len() {
            std::str::from_utf8(&b[i..i + 2]).unwrap_or("")
        } else {
            ""
        };
        if matches!(two, "**" | ">=" | "<=" | "==" | "!=") {
            out.push(Tok::Op(two.to_string()));
            i += 2;
            continue;
        }
        let ch = c as char;
        match ch {
            '+' | '-' | '*' | '/' | '%' | '>' | '<' | '&' | '|' | '^' | '~' => {
                out.push(Tok::Op(ch.to_string()));
                i += 1;
            }
            '(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            ')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            ',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            _ => {
                return Err(format!(
                    "unsupported syntax in rule expression at position {i}: {ch:?}"
                ))
            }
        }
    }
    Ok(out)
}

#[derive(Clone, Debug)]
enum Expr {
    Num(f64),
    Col(usize),
    Param(usize),
    Unary(String, Box<Expr>),
    Binary(String, Box<Expr>, Box<Expr>),
    Compare(String, Box<Expr>, Box<Expr>),
    IfElse(Box<Expr>, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

struct Parser<'a> {
    toks: Vec<Tok>,
    pos: usize,
    columns: &'a [String],
    params: &'a [String],
    used_cols: Vec<usize>,
    used_params: Vec<usize>,
}

fn allowed_func(s: &str) -> bool {
    matches!(
        s,
        "abs"
            | "clip"
            | "shift"
            | "diff"
            | "change"
            | "rolling_mean"
            | "rolling_std"
            | "rolling_min"
            | "rolling_max"
            | "sma"
            | "ema"
            | "wma"
            | "rsi"
            | "atr"
            | "vwap"
            | "zscore"
            | "bb_upper"
            | "bb_lower"
            | "cross_above"
            | "cross_below"
            | "sqrt"
            | "exp"
            | "log"
            | "floor"
            | "ceil"
            | "round"
            | "isnan"
            | "where"
            | "min"
            | "max"
    )
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }
    fn eat_ident(&mut self, name: &str) -> bool {
        if let Some(Tok::Ident(s)) = self.peek() {
            if s == name {
                self.pos += 1;
                return true;
            }
        }
        false
    }
    fn eat_op(&mut self, op: &str) -> bool {
        if let Some(Tok::Op(s)) = self.peek() {
            if s == op {
                self.pos += 1;
                return true;
            }
        }
        false
    }
    fn parse(&mut self) -> Result<Expr, String> {
        let e = self.parse_expr()?;
        if self.pos != self.toks.len() {
            return Err("invalid rule syntax: unexpected trailing tokens".to_string());
        }
        Ok(e)
    }
    fn parse_expr(&mut self) -> Result<Expr, String> {
        let body = self.parse_or()?;
        if self.eat_ident("if") {
            let test = self.parse_or()?;
            if !self.eat_ident("else") {
                return Err("invalid rule syntax: conditional expression missing else".to_string());
            }
            let orelse = self.parse_expr()?;
            return Ok(Expr::IfElse(
                Box::new(test),
                Box::new(body),
                Box::new(orelse),
            ));
        }
        Ok(body)
    }
    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_and()?;
        while self.eat_ident("or") {
            let right = self.parse_and()?;
            left = Expr::Binary("or".into(), Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_not()?;
        while self.eat_ident("and") {
            let right = self.parse_not()?;
            left = Expr::Binary("and".into(), Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_not(&mut self) -> Result<Expr, String> {
        if self.eat_ident("not") {
            return Ok(Expr::Unary("not".into(), Box::new(self.parse_not()?)));
        }
        self.parse_compare()
    }
    fn parse_compare(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_bitor()?;
        let mut parts: Vec<Expr> = Vec::new();
        loop {
            let op = match self.peek() {
                Some(Tok::Op(s)) if matches!(s.as_str(), ">" | ">=" | "<" | "<=" | "==" | "!=") => {
                    s.clone()
                }
                _ => break,
            };
            self.pos += 1;
            let right = self.parse_bitor()?;
            parts.push(Expr::Compare(
                op,
                Box::new(left.clone()),
                Box::new(right.clone()),
            ));
            left = right;
        }
        if parts.is_empty() {
            return Ok(left);
        }
        let mut out = parts[0].clone();
        for p in parts.into_iter().skip(1) {
            out = Expr::Binary("and".into(), Box::new(out), Box::new(p));
        }
        Ok(out)
    }
    fn parse_bitor(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_bitxor()?;
        while self.eat_op("|") {
            let right = self.parse_bitxor()?;
            left = Expr::Binary("|".into(), Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_bitxor(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_bitand()?;
        while self.eat_op("^") {
            let right = self.parse_bitand()?;
            left = Expr::Binary("^".into(), Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_bitand(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_add()?;
        while self.eat_op("&") {
            let right = self.parse_add()?;
            left = Expr::Binary("&".into(), Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_mul()?;
        loop {
            let op = if self.eat_op("+") {
                "+"
            } else if self.eat_op("-") {
                "-"
            } else {
                break;
            };
            let right = self.parse_mul()?;
            left = Expr::Binary(op.into(), Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_unary()?;
        loop {
            let op = if self.eat_op("*") {
                "*"
            } else if self.eat_op("/") {
                "/"
            } else if self.eat_op("%") {
                "%"
            } else {
                break;
            };
            let right = self.parse_unary()?;
            left = Expr::Binary(op.into(), Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_unary(&mut self) -> Result<Expr, String> {
        if self.eat_op("+") {
            return self.parse_unary();
        }
        if self.eat_op("-") {
            return Ok(Expr::Unary("-".into(), Box::new(self.parse_unary()?)));
        }
        if self.eat_op("~") {
            return Ok(Expr::Unary("~".into(), Box::new(self.parse_unary()?)));
        }
        self.parse_power()
    }
    fn parse_power(&mut self) -> Result<Expr, String> {
        let base = self.parse_primary()?;
        if self.eat_op("**") {
            let exp = self.parse_unary()?;
            return Ok(Expr::Binary("**".into(), Box::new(base), Box::new(exp)));
        }
        Ok(base)
    }
    fn add_used(v: &mut Vec<usize>, idx: usize) -> bool {
        if v.contains(&idx) {
            false
        } else {
            v.push(idx);
            true
        }
    }
    fn parse_primary(&mut self) -> Result<Expr, String> {
        let tok = self
            .next()
            .ok_or_else(|| "invalid rule syntax: unexpected end of expression".to_string())?;
        match tok {
            Tok::Num(v) => Ok(Expr::Num(v)),
            Tok::LParen => {
                let e = self.parse_expr()?;
                match self.next() {
                    Some(Tok::RParen) => Ok(e),
                    _ => Err("invalid rule syntax: expected ')'".to_string()),
                }
            }
            Tok::Ident(name) => {
                if name == "True" {
                    return Ok(Expr::Num(1.0));
                }
                if name == "False" {
                    return Ok(Expr::Num(0.0));
                }
                if matches!(self.peek(), Some(Tok::LParen)) {
                    if !allowed_func(&name) {
                        return Err(format!("unknown function in rule expression: {name:?}"));
                    }
                    self.pos += 1;
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Tok::RParen)) {
                        loop {
                            args.push(self.parse_expr()?);
                            if matches!(self.peek(), Some(Tok::Comma)) {
                                self.pos += 1;
                                continue;
                            }
                            break;
                        }
                    }
                    match self.next() {
                        Some(Tok::RParen) => {}
                        _ => return Err("invalid rule syntax: expected ')' after call".to_string()),
                    }
                    return Ok(Expr::Call(name, args));
                }
                if let Some(idx) = self.columns.iter().position(|c| c == &name) {
                    Self::add_used(&mut self.used_cols, idx);
                    return Ok(Expr::Col(idx));
                }
                if let Some(idx) = self.params.iter().position(|c| c == &name) {
                    Self::add_used(&mut self.used_params, idx);
                    return Ok(Expr::Param(idx));
                }
                Err(format!("unknown name in rule expression: {name:?}"))
            }
            _ => Err("unsupported syntax in rule expression".to_string()),
        }
    }
}

fn traverse_meta(e: &Expr, has_call: &mut bool, has_col: &mut bool) {
    match e {
        Expr::Call(_, args) => {
            *has_call = true;
            for a in args {
                traverse_meta(a, has_call, has_col);
            }
        }
        Expr::Col(_) => *has_col = true,
        Expr::Unary(_, a) => traverse_meta(a, has_call, has_col),
        Expr::Binary(_, a, b) | Expr::Compare(_, a, b) => {
            traverse_meta(a, has_call, has_col);
            traverse_meta(b, has_call, has_col);
        }
        Expr::IfElse(a, b, c) => {
            traverse_meta(a, has_call, has_col);
            traverse_meta(b, has_call, has_col);
            traverse_meta(c, has_call, has_col);
        }
        _ => {}
    }
}

fn is_bool_root(e: &Expr) -> bool {
    match e {
        Expr::Compare(_, _, _) => true,
        Expr::Binary(op, _, _) if matches!(op.as_str(), "&" | "|" | "^" | "and" | "or") => true,
        Expr::Unary(op, _) if matches!(op.as_str(), "not" | "~") => true,
        _ => false,
    }
}

#[derive(Clone)]
enum Val<'a> {
    Arr(Cow<'a, [f64]>),
    Scalar(f64),
}

impl<'a> Val<'a> {
    fn map1<F: Fn(f64) -> f64>(&self, _n: usize, f: F) -> Val<'a> {
        match self {
            Val::Scalar(x) => Val::Scalar(f(*x)),
            Val::Arr(v) => Val::Arr(Cow::Owned(v.iter().map(|x| f(*x)).collect())),
        }
    }
    fn truthy_arr(&self, n: usize) -> Vec<u8> {
        match self {
            Val::Scalar(x) => vec![(x.is_nan() || *x != 0.0) as u8; n],
            Val::Arr(v) => v.iter().map(|x| (x.is_nan() || *x != 0.0) as u8).collect(),
        }
    }
}

#[inline]
fn val_at(v: &Val<'_>, i: usize) -> f64 {
    match v {
        Val::Scalar(x) => *x,
        Val::Arr(a) => a[i],
    }
}

fn map2<'a, F: Fn(f64, f64) -> f64>(a: &Val<'a>, b: &Val<'a>, n: usize, f: F) -> Val<'a> {
    match (a, b) {
        (Val::Scalar(x), Val::Scalar(y)) => Val::Scalar(f(*x, *y)),
        (Val::Arr(x), Val::Scalar(y)) => {
            Val::Arr(Cow::Owned(x.iter().map(|v| f(*v, *y)).collect()))
        }
        (Val::Scalar(x), Val::Arr(y)) => {
            Val::Arr(Cow::Owned(y.iter().map(|v| f(*x, *v)).collect()))
        }
        (Val::Arr(x), Val::Arr(y)) => {
            let m = x.len().min(y.len()).min(n);
            Val::Arr(Cow::Owned((0..m).map(|i| f(x[i], y[i])).collect()))
        }
    }
}

fn map2_bool<'a, F: Fn(f64, f64) -> bool>(a: &Val<'a>, b: &Val<'a>, n: usize, f: F) -> Val<'a> {
    let arr = match (a, b) {
        (Val::Scalar(x), Val::Scalar(y)) => return Val::Scalar(if f(*x, *y) { 1.0 } else { 0.0 }),
        (Val::Arr(x), Val::Scalar(y)) => x
            .iter()
            .map(|v| if f(*v, *y) { 1.0 } else { 0.0 })
            .collect(),
        (Val::Scalar(x), Val::Arr(y)) => y
            .iter()
            .map(|v| if f(*x, *v) { 1.0 } else { 0.0 })
            .collect(),
        (Val::Arr(x), Val::Arr(y)) => {
            let m = x.len().min(y.len()).min(n);
            (0..m)
                .map(|i| if f(x[i], y[i]) { 1.0 } else { 0.0 })
                .collect()
        }
    };
    Val::Arr(Cow::Owned(arr))
}

fn logical_op<'a>(a: &Val<'a>, b: &Val<'a>, n: usize, op: &str) -> Val<'a> {
    match (a, b) {
        (Val::Scalar(x), Val::Scalar(y)) => {
            let tx = x.is_nan() || *x != 0.0;
            let ty = y.is_nan() || *y != 0.0;
            let r = match op {
                "&" | "and" => tx && ty,
                "|" | "or" => tx || ty,
                "^" => tx ^ ty,
                _ => false,
            };
            Val::Scalar(if r { 1.0 } else { 0.0 })
        }
        _ => {
            let aa = a.truthy_arr(n);
            let bb = b.truthy_arr(n);
            let mut out = vec![0.0f64; n];
            for i in 0..n {
                let tx = aa[i] != 0;
                let ty = bb[i] != 0;
                let r = match op {
                    "&" | "and" => tx && ty,
                    "|" | "or" => tx || ty,
                    "^" => tx ^ ty,
                    _ => false,
                };
                out[i] = if r { 1.0 } else { 0.0 };
            }
            Val::Arr(Cow::Owned(out))
        }
    }
}

struct Eval<'a> {
    n: usize,
    cols: Vec<&'a [f64]>,
    params: &'a [f64],
}

fn scalar_arg(v: &Val<'_>, name: &str) -> Result<f64, String> {
    match v {
        Val::Scalar(x) => Ok(*x),
        Val::Arr(a) => {
            if a.len() == 1 {
                Ok(a[0])
            } else {
                Err(format!("{name} must be a scalar"))
            }
        }
    }
}

fn array_arg<'b>(v: &'b Val<'_>, n: usize, name: &str) -> Result<Cow<'b, [f64]>, String> {
    match v {
        Val::Arr(a) => {
            if a.len() != n {
                return Err(format!("{name} length mismatch"));
            }
            Ok(Cow::Borrowed(a.as_ref()))
        }
        Val::Scalar(_) => Err(format!("{name} must be an array expression")),
    }
}

fn eval_call<'a>(name: &str, args: &[Val<'a>], n: usize) -> Result<Val<'a>, String> {
    let need = |k: usize| -> Result<(), String> {
        if args.len() != k {
            Err(format!(
                "function {name} expects {k} arguments, got {}",
                args.len()
            ))
        } else {
            Ok(())
        }
    };
    match name {
        "abs" => {
            need(1)?;
            Ok(args[0].map1(n, f64::abs))
        }
        "sqrt" => {
            need(1)?;
            Ok(args[0].map1(n, |x| x.sqrt()))
        }
        "exp" => {
            need(1)?;
            Ok(args[0].map1(n, |x| x.exp()))
        }
        "log" => {
            need(1)?;
            Ok(args[0].map1(n, |x| x.ln()))
        }
        "floor" => {
            need(1)?;
            Ok(args[0].map1(n, f64::floor))
        }
        "ceil" => {
            need(1)?;
            Ok(args[0].map1(n, f64::ceil))
        }
        "round" => {
            need(1)?;
            Ok(args[0].map1(n, f64::round_ties_even))
        }
        "isnan" => {
            need(1)?;
            Ok(args[0].map1(n, |x| if x.is_nan() { 1.0 } else { 0.0 }))
        }
        "min" => {
            need(2)?;
            Ok(map2(&args[0], &args[1], n, |a, b| {
                if a.is_nan() || b.is_nan() {
                    f64::NAN
                } else if a < b {
                    a
                } else {
                    b
                }
            }))
        }
        "max" => {
            need(2)?;
            Ok(map2(&args[0], &args[1], n, |a, b| {
                if a.is_nan() || b.is_nan() {
                    f64::NAN
                } else if a > b {
                    a
                } else {
                    b
                }
            }))
        }
        "clip" => {
            need(3)?;
            let x = &args[0];
            let lo = &args[1];
            let hi = &args[2];
            let tmp = map2(x, lo, n, |a, b| {
                if a.is_nan() || b.is_nan() {
                    f64::NAN
                } else if a > b {
                    a
                } else {
                    b
                }
            });
            Ok(map2(&tmp, hi, n, |a, b| {
                if a.is_nan() || b.is_nan() {
                    f64::NAN
                } else if a < b {
                    a
                } else {
                    b
                }
            }))
        }
        "where" => {
            need(3)?;
            let cond = args[0].truthy_arr(n);
            let mut out = vec![0.0f64; n];
            for i in 0..n {
                out[i] = if cond[i] != 0 {
                    val_at(&args[1], i)
                } else {
                    val_at(&args[2], i)
                };
            }
            Ok(Val::Arr(Cow::Owned(out)))
        }
        "shift" | "diff" | "change" | "rolling_mean" | "rolling_std" | "rolling_min"
        | "rolling_max" | "sma" | "ema" | "wma" | "rsi" | "zscore" => {
            need(2)?;
            let x = array_arg(&args[0], n, name)?;
            let p = scalar_arg(&args[1], "period")? as i64;
            let mut out = vec![f64::NAN; n];
            let xs: &[f64] = x.as_ref();
            match name {
                "shift" => ind::shift_core(xs, p, &mut out),
                "diff" => ind::diff_core(xs, p, &mut out),
                "change" => ind::change_core(xs, p, &mut out),
                "rolling_mean" | "sma" => ind::rolling_mean_core(xs, p, &mut out),
                "rolling_std" => ind::rolling_std_core(xs, p, 0, &mut out),
                "rolling_min" => ind::rolling_minmax_core(xs, p, false, &mut out),
                "rolling_max" => ind::rolling_minmax_core(xs, p, true, &mut out),
                "ema" => ind::ema_core(xs, p, &mut out),
                "wma" => ind::wma_core(xs, p, &mut out),
                "rsi" => ind::rsi_core(xs, p, &mut out),
                "zscore" => ind::zscore_core(xs, p, &mut out),
                _ => {}
            }
            Ok(Val::Arr(Cow::Owned(out)))
        }
        "atr" => {
            need(4)?;
            let h = array_arg(&args[0], n, "high")?;
            let l = array_arg(&args[1], n, "low")?;
            let c = array_arg(&args[2], n, "close")?;
            let p = scalar_arg(&args[3], "period")? as i64;
            let mut out = vec![f64::NAN; n];
            ind::atr_core(&h, &l, &c, p, &mut out);
            Ok(Val::Arr(Cow::Owned(out)))
        }
        "vwap" => {
            need(2)?;
            let p = array_arg(&args[0], n, "price")?;
            let v = array_arg(&args[1], n, "volume")?;
            let mut out = vec![f64::NAN; n];
            ind::vwap_core(&p, &v, &mut out);
            Ok(Val::Arr(Cow::Owned(out)))
        }
        "bb_upper" | "bb_lower" => {
            if !(args.len() == 2 || args.len() == 3) {
                return Err(format!("function {name} expects 2 or 3 arguments"));
            }
            let x = array_arg(&args[0], n, "x")?;
            let w = scalar_arg(&args[1], "window")? as i64;
            let ns = if args.len() == 3 {
                scalar_arg(&args[2], "num_std")?
            } else {
                2.0
            };
            let mut out = vec![f64::NAN; n];
            ind::bb_core(&x, w, ns, name == "bb_upper", &mut out);
            Ok(Val::Arr(Cow::Owned(out)))
        }
        "cross_above" | "cross_below" => {
            need(2)?;
            let a = array_arg(&args[0], n, "a")?;
            let b = array_arg(&args[1], n, "b")?;
            let mut u = vec![0u8; n];
            ind::cross_core(&a, &b, name == "cross_above", &mut u);
            Ok(Val::Arr(Cow::Owned(
                u.into_iter().map(|v| v as f64).collect(),
            )))
        }
        _ => Err(format!("unknown function in rule expression: {name:?}")),
    }
}

fn eval_expr<'a>(e: &Expr, env: &Eval<'a>) -> Result<Val<'a>, String> {
    match e {
        Expr::Num(v) => Ok(Val::Scalar(*v)),
        Expr::Col(i) => Ok(Val::Arr(Cow::Borrowed(env.cols[*i]))),
        Expr::Param(i) => Ok(Val::Scalar(env.params[*i])),
        Expr::Unary(op, a) => {
            let v = eval_expr(a, env)?;
            match op.as_str() {
                "-" => match v {
                    Val::Scalar(x) => Ok(Val::Scalar(-x)),
                    Val::Arr(mut x) => {
                        for v in x.to_mut().iter_mut() {
                            *v = -*v;
                        }
                        Ok(Val::Arr(x))
                    }
                },
                "~" | "not" => {
                    let t = v.truthy_arr(env.n);
                    match v {
                        Val::Scalar(_) => Ok(Val::Scalar(if t[0] == 0 { 1.0 } else { 0.0 })),
                        Val::Arr(_) => Ok(Val::Arr(Cow::Owned(
                            t.into_iter()
                                .map(|x| if x == 0 { 1.0 } else { 0.0 })
                                .collect(),
                        ))),
                    }
                }
                _ => Err(format!("unsupported unary operator: {op}")),
            }
        }
        Expr::Binary(op, a, b) => {
            let va = eval_expr(a, env)?;
            let vb = eval_expr(b, env)?;
            match op.as_str() {
                "&" | "|" | "^" | "and" | "or" => Ok(logical_op(&va, &vb, env.n, op)),
                "+" => Ok(binary_arith(va, vb, env.n, 0)),
                "-" => Ok(binary_arith(va, vb, env.n, 1)),
                "*" => Ok(binary_arith(va, vb, env.n, 2)),
                "/" => Ok(binary_arith(va, vb, env.n, 3)),
                "%" => Ok(map2(&va, &vb, env.n, |x, y| {
                    if y == 0.0 || x.is_nan() || y.is_nan() {
                        f64::NAN
                    } else {
                        x - y * (x / y).floor()
                    }
                })),
                "**" => Ok(map2(&va, &vb, env.n, |x, y| x.powf(y))),
                _ => Err(format!("unsupported operator: {op}")),
            }
        }
        Expr::Compare(op, a, b) => {
            let va = eval_expr(a, env)?;
            let vb = eval_expr(b, env)?;
            let f = |x: f64, y: f64| -> bool {
                match op.as_str() {
                    ">" => x > y,
                    ">=" => x >= y,
                    "<" => x < y,
                    "<=" => x <= y,
                    "==" => x == y,
                    "!=" => x != y,
                    _ => false,
                }
            };
            Ok(map2_bool(&va, &vb, env.n, f))
        }
        Expr::IfElse(test, body, orelse) => {
            let vt = eval_expr(test, env)?;
            let vb = eval_expr(body, env)?;
            let ve = eval_expr(orelse, env)?;
            let cond = vt.truthy_arr(env.n);
            if matches!(vb, Val::Scalar(_))
                && matches!(ve, Val::Scalar(_))
                && matches!(vt, Val::Scalar(_))
            {
                let a = val_at(&vb, 0);
                let b = val_at(&ve, 0);
                return Ok(Val::Scalar(if cond[0] != 0 { a } else { b }));
            }
            let mut out = vec![0.0f64; env.n];
            for i in 0..env.n {
                out[i] = if cond[i] != 0 {
                    val_at(&vb, i)
                } else {
                    val_at(&ve, i)
                };
            }
            Ok(Val::Arr(Cow::Owned(out)))
        }
        Expr::Call(name, arg_exprs) => {
            let mut args = Vec::with_capacity(arg_exprs.len());
            for ae in arg_exprs {
                args.push(eval_expr(ae, env)?);
            }
            eval_call(name, &args, env.n)
        }
    }
}

// ---------------------------------------------------------------------------
// Fast bitset evaluation for boolean rule trees (AVX2 comparisons + bit ops)
// ---------------------------------------------------------------------------
#[inline]
fn words_for(n: usize) -> usize {
    (n + 63) / 64
}

#[inline]
fn last_word_mask(n: usize) -> u64 {
    let rem = n & 63;
    if rem == 0 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn cmp_col_scalar_avx2(col: &[f64], scalar: f64, op: u8, words: &mut [u64]) {
    use std::arch::x86_64::*;
    let n = col.len();
    for w in words.iter_mut() {
        *w = 0;
    }
    let vs = _mm256_set1_pd(scalar);
    macro_rules! run {
        ($imm:ident) => {{
            let mut i = 0usize;
            while i + 4 <= n {
                let v = _mm256_loadu_pd(col.as_ptr().add(i));
                let m = _mm256_movemask_pd(_mm256_cmp_pd::<$imm>(v, vs)) as u64;
                words[i >> 6] |= m << (i & 63);
                i += 4;
            }
            while i < n {
                let v = col[i];
                let cond = match op {
                    0 => v > scalar,
                    1 => v >= scalar,
                    2 => v < scalar,
                    3 => v <= scalar,
                    4 => v == scalar,
                    _ => v != scalar,
                };
                if cond {
                    words[i >> 6] |= 1u64 << (i & 63);
                }
                i += 1;
            }
        }};
    }
    match op {
        0 => run!(_CMP_GT_OQ),
        1 => run!(_CMP_GE_OQ),
        2 => run!(_CMP_LT_OQ),
        3 => run!(_CMP_LE_OQ),
        4 => run!(_CMP_EQ_OQ),
        _ => run!(_CMP_NEQ_UQ),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn cmp_col_col_avx2(a: &[f64], b: &[f64], op: u8, words: &mut [u64]) {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    for w in words.iter_mut() {
        *w = 0;
    }
    macro_rules! run {
        ($imm:ident) => {{
            let mut i = 0usize;
            while i + 4 <= n {
                let va = _mm256_loadu_pd(a.as_ptr().add(i));
                let vb = _mm256_loadu_pd(b.as_ptr().add(i));
                let m = _mm256_movemask_pd(_mm256_cmp_pd::<$imm>(va, vb)) as u64;
                words[i >> 6] |= m << (i & 63);
                i += 4;
            }
            while i < n {
                let x = a[i];
                let y = b[i];
                let cond = match op {
                    0 => x > y,
                    1 => x >= y,
                    2 => x < y,
                    3 => x <= y,
                    4 => x == y,
                    _ => x != y,
                };
                if cond {
                    words[i >> 6] |= 1u64 << (i & 63);
                }
                i += 1;
            }
        }};
    }
    match op {
        0 => run!(_CMP_GT_OQ),
        1 => run!(_CMP_GE_OQ),
        2 => run!(_CMP_LT_OQ),
        3 => run!(_CMP_LE_OQ),
        4 => run!(_CMP_EQ_OQ),
        _ => run!(_CMP_NEQ_UQ),
    }
}

fn cmp_scalar(col: &[f64], scalar: f64, op: u8, words: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_available() {
        unsafe {
            cmp_col_scalar_avx2(col, scalar, op, words);
        }
        return;
    }
    for w in words.iter_mut() {
        *w = 0;
    }
    for (i, &v) in col.iter().enumerate() {
        let cond = match op {
            0 => v > scalar,
            1 => v >= scalar,
            2 => v < scalar,
            3 => v <= scalar,
            4 => v == scalar,
            _ => v != scalar,
        };
        if cond {
            words[i >> 6] |= 1u64 << (i & 63);
        }
    }
}

fn cmp_two(a: &[f64], b: &[f64], op: u8, words: &mut [u64]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2_available() {
        unsafe {
            cmp_col_col_avx2(a, b, op, words);
        }
        return;
    }
    for w in words.iter_mut() {
        *w = 0;
    }
    let n = a.len().min(b.len());
    for i in 0..n {
        let (x, y) = (a[i], b[i]);
        let cond = match op {
            0 => x > y,
            1 => x >= y,
            2 => x < y,
            3 => x <= y,
            4 => x == y,
            _ => x != y,
        };
        if cond {
            words[i >> 6] |= 1u64 << (i & 63);
        }
    }
}

fn cmp_code(op: &str) -> Option<u8> {
    Some(match op {
        ">" => 0,
        ">=" => 1,
        "<" => 2,
        "<=" => 3,
        "==" => 4,
        "!=" => 5,
        _ => return None,
    })
}

fn flip_cmp(op: &str) -> &'static str {
    match op {
        ">" => "<",
        ">=" => "<=",
        "<" => ">",
        "<=" => ">=",
        "==" => "==",
        "!=" => "!=",
        _ => "",
    }
}

fn scalar_expr(e: &Expr, env: &Eval<'_>) -> Option<f64> {
    match e {
        Expr::Num(v) => Some(*v),
        Expr::Param(i) => Some(env.params[*i]),
        Expr::Unary(op, a) if op == "-" => scalar_expr(a, env).map(|v| -v),
        Expr::Unary(op, a) if op == "+" => scalar_expr(a, env),
        _ => None,
    }
}

fn compare_bits(expr: &Expr, env: &Eval<'_>) -> Result<Option<Vec<u64>>, String> {
    let Expr::Compare(op, a, b) = expr else {
        return Ok(None);
    };
    let Some(code) = cmp_code(op) else {
        return Ok(None);
    };
    let nw = words_for(env.n);
    let mut words = vec![0u64; nw];
    match (a.as_ref(), b.as_ref()) {
        (Expr::Col(ci), Expr::Col(cj)) => {
            let x = env.cols[*ci];
            let y = env.cols[*cj];
            if x.len() != env.n || y.len() != env.n {
                return Ok(None);
            }
            cmp_two(x, y, code, &mut words);
            Ok(Some(words))
        }
        (Expr::Col(ci), other) => {
            let Some(scalar) = scalar_expr(other, env) else {
                return Ok(None);
            };
            let x = env.cols[*ci];
            if x.len() != env.n {
                return Ok(None);
            }
            cmp_scalar(x, scalar, code, &mut words);
            Ok(Some(words))
        }
        (other, Expr::Col(ci)) => {
            let Some(scalar) = scalar_expr(other, env) else {
                return Ok(None);
            };
            let x = env.cols[*ci];
            if x.len() != env.n {
                return Ok(None);
            }
            let flipped = flip_cmp(op);
            let Some(fcode) = cmp_code(flipped) else {
                return Ok(None);
            };
            cmp_scalar(x, scalar, fcode, &mut words);
            Ok(Some(words))
        }
        _ => Ok(None),
    }
}

fn compile_bits(e: &Expr, env: &Eval<'_>) -> Result<Option<Vec<u64>>, String> {
    match e {
        Expr::Compare(..) => compare_bits(e, env),
        Expr::Unary(op, a) if op == "not" || op == "~" => {
            let Some(mut words) = compile_bits(a, env)? else {
                return Ok(None);
            };
            for w in words.iter_mut() {
                *w = !*w;
            }
            if let Some(last) = words.last_mut() {
                *last &= last_word_mask(env.n);
            }
            Ok(Some(words))
        }
        Expr::Binary(op, a, b) if matches!(op.as_str(), "&" | "|" | "^" | "and" | "or") => {
            let Some(wa) = compile_bits(a, env)? else {
                return Ok(None);
            };
            let Some(wb) = compile_bits(b, env)? else {
                return Ok(None);
            };
            let mut out = vec![0u64; words_for(env.n)];
            for i in 0..out.len() {
                out[i] = match op.as_str() {
                    "&" | "and" => wa[i] & wb[i],
                    "|" | "or" => wa[i] | wb[i],
                    _ => wa[i] ^ wb[i],
                };
            }
            if let Some(last) = out.last_mut() {
                *last &= last_word_mask(env.n);
            }
            Ok(Some(out))
        }
        _ => Ok(None),
    }
}

fn binary_arith<'a>(a: Val<'a>, b: Val<'a>, n: usize, op: u8) -> Val<'a> {
    match (a, b) {
        (Val::Scalar(x), Val::Scalar(y)) => {
            let r = match op {
                0 => x + y,
                1 => x - y,
                2 => x * y,
                _ => x / y,
            };
            Val::Scalar(r)
        }
        (Val::Arr(mut x), Val::Scalar(y)) => {
            crate::simd::arith_inplace_arr_scalar(x.to_mut().as_mut_slice(), y, false, op);
            Val::Arr(x)
        }
        (Val::Scalar(x), Val::Arr(mut y)) => {
            crate::simd::arith_inplace_arr_scalar(y.to_mut().as_mut_slice(), x, true, op);
            Val::Arr(y)
        }
        (Val::Arr(mut x), Val::Arr(y)) => {
            let m = x.len().min(y.len()).min(n);
            if m == 0 {
                return Val::Arr(Cow::Owned(Vec::new()));
            }
            let mut owned: Vec<f64> = match &mut x {
                Cow::Borrowed(s) => s[..m].to_vec(),
                Cow::Owned(v) => {
                    v.truncate(m);
                    std::mem::take(v)
                }
            };
            crate::simd::arith_inplace_arr_arr(&mut owned, &y[..m], op);
            Val::Arr(Cow::Owned(owned))
        }
    }
}

fn parse_with(
    expr: &str,
    columns: &[String],
    params: &[String],
) -> Result<(Expr, Vec<usize>, Vec<usize>, i32), String> {
    let toks = tokenize(expr)?;
    if toks.is_empty() {
        return Err("rule expression must be a non-empty string".into());
    }
    let mut p = Parser {
        toks,
        pos: 0,
        columns,
        params,
        used_cols: Vec::new(),
        used_params: Vec::new(),
    };
    let ast = p.parse()?;
    let mut has_call = false;
    let mut has_col = false;
    traverse_meta(&ast, &mut has_call, &mut has_col);
    let mut flags = 0i32;
    if is_bool_root(&ast) {
        flags |= 1;
    }
    if has_call {
        flags |= 2;
    }
    if has_col {
        flags |= 4;
    }
    Ok((ast, p.used_cols, p.used_params, flags))
}

struct CachedRule {
    ast: Expr,
    used_cols: Vec<usize>,
    used_params: Vec<usize>,
    flags: i32,
}

type RuleKey = (String, Vec<String>, Vec<String>);

thread_local! {
    static RULE_CACHE: RefCell<HashMap<RuleKey, Arc<CachedRule>>> = RefCell::new(HashMap::new());
}

fn parse_cached(
    expr: &str,
    columns: &[String],
    params: &[String],
) -> Result<Arc<CachedRule>, String> {
    let key: RuleKey = (expr.to_string(), columns.to_vec(), params.to_vec());
    if let Some(hit) = RULE_CACHE.with(|cache| cache.borrow().get(&key).cloned()) {
        return Ok(hit);
    }
    let (ast, used_cols, used_params, flags) = parse_with(expr, columns, params)?;
    let compiled = Arc::new(CachedRule {
        ast,
        used_cols,
        used_params,
        flags,
    });
    RULE_CACHE.with(|cache| {
        let mut map = cache.borrow_mut();
        if map.len() >= 512 {
            map.clear();
        }
        map.insert(key, compiled.clone());
    });
    Ok(compiled)
}

fn eval_compiled_bits(
    compiled: &CachedRule,
    col_data: &[&[f64]],
    param_vals: &[f64],
    n: usize,
) -> Result<Vec<u64>, String> {
    let env = Eval {
        n,
        cols: col_data.to_vec(),
        params: param_vals,
    };
    if let Some(words) = compile_bits(&compiled.ast, &env)? {
        return Ok(words);
    }
    let val = eval_expr(&compiled.ast, &env)?;
    match val {
        Val::Scalar(_) => Err("rule expression must produce a bar-aligned array".into()),
        Val::Arr(a) => {
            if a.len() != n {
                return Err("rule output length mismatch".into());
            }
            let mut words = vec![0u64; words_for(n)];
            for (i, v) in a.iter().enumerate() {
                if !v.is_nan() && *v != 0.0 {
                    words[i >> 6] |= 1u64 << (i & 63);
                }
            }
            Ok(words)
        }
    }
}

#[derive(Clone)]
pub struct PreparedRule {
    compiled: Arc<CachedRule>,
}

pub fn prepare_rule(
    expr: &str,
    columns: &[String],
    params: &[String],
) -> Result<PreparedRule, String> {
    Ok(PreparedRule {
        compiled: parse_cached(expr, columns, params)?,
    })
}

impl PreparedRule {
    pub fn used_params(&self) -> &[usize] {
        &self.compiled.used_params
    }
}

pub fn eval_prepared_bits(
    rule: &PreparedRule,
    col_data: &[&[f64]],
    param_vals: &[f64],
    n: usize,
) -> Result<Vec<u64>, String> {
    eval_compiled_bits(&rule.compiled, col_data, param_vals, n)
}

pub fn rule_param_indices(
    expr: &str,
    columns: &[String],
    params: &[String],
) -> Result<Vec<usize>, String> {
    Ok(parse_cached(expr, columns, params)?.used_params.clone())
}

pub fn eval_rule_mask(
    expr: &str,
    columns: &[String],
    col_data: &[&[f64]],
    params: &[String],
    param_vals: &[f64],
    n: usize,
) -> Result<Vec<u8>, String> {
    let compiled = parse_cached(expr, columns, params)?;
    let words = eval_compiled_bits(&compiled, col_data, param_vals, n)?;
    let mut mask = vec![0u8; n];
    for (i, m) in mask.iter_mut().enumerate() {
        if (words[i >> 6] >> (i & 63)) & 1 != 0 {
            *m = 1;
        }
    }
    Ok(mask)
}

pub fn eval_rule_bits(
    expr: &str,
    columns: &[String],
    col_data: &[&[f64]],
    params: &[String],
    param_vals: &[f64],
    n: usize,
) -> Result<Vec<u64>, String> {
    let compiled = parse_cached(expr, columns, params)?;
    eval_compiled_bits(&compiled, col_data, param_vals, n)
}

unsafe fn cstr(p: *const c_char) -> Result<String, String> {
    if p.is_null() {
        return Err("null string".into());
    }
    CStr::from_ptr(p)
        .to_str()
        .map(|s| s.to_string())
        .map_err(|_| "invalid UTF-8".to_string())
}
unsafe fn set_err(buf: *mut u8, cap: usize, msg: &str) {
    if buf.is_null() || cap == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let m = bytes.len().min(cap - 1);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf, m);
    *buf.add(m) = 0;
}

#[no_mangle]
pub unsafe extern "C" fn kbt_rule_info(
    expr: *const u8,
    expr_len: usize,
    n_cols: usize,
    col_names: *const *const c_char,
    n_params: usize,
    param_names: *const *const c_char,
    out_col_idx: *mut i32,
    out_ncols: *mut i32,
    out_param_idx: *mut i32,
    out_nparams: *mut i32,
    out_flags: *mut i32,
    err: *mut u8,
    err_cap: usize,
) -> i32 {
    let expr_s = match std::str::from_utf8(std::slice::from_raw_parts(expr, expr_len)) {
        Ok(s) => s,
        Err(_) => {
            set_err(err, err_cap, "invalid UTF-8 expression");
            return 1;
        }
    };
    let mut cols = Vec::with_capacity(n_cols);
    let names_c = if n_cols > 0 {
        std::slice::from_raw_parts(col_names, n_cols)
    } else {
        &[]
    };
    for p in names_c {
        match cstr(*p) {
            Ok(s) => cols.push(s),
            Err(e) => {
                set_err(err, err_cap, &e);
                return 1;
            }
        }
    }
    let mut params = Vec::with_capacity(n_params);
    let names_p = if n_params > 0 {
        std::slice::from_raw_parts(param_names, n_params)
    } else {
        &[]
    };
    for p in names_p {
        match cstr(*p) {
            Ok(s) => params.push(s),
            Err(e) => {
                set_err(err, err_cap, &e);
                return 1;
            }
        }
    }
    match parse_cached(expr_s, &cols, &params) {
        Ok(compiled) => {
            let uc = &compiled.used_cols;
            let up = &compiled.used_params;
            for (i, v) in uc.iter().enumerate() {
                *out_col_idx.add(i) = *v as i32;
            }
            for (i, v) in up.iter().enumerate() {
                *out_param_idx.add(i) = *v as i32;
            }
            *out_ncols = uc.len() as i32;
            *out_nparams = up.len() as i32;
            *out_flags = compiled.flags;
            0
        }
        Err(e) => {
            set_err(err, err_cap, &e);
            1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_rule_eval(
    expr: *const u8,
    expr_len: usize,
    n: usize,
    n_cols: usize,
    col_names: *const *const c_char,
    col_ptrs: *const *const f64,
    n_params: usize,
    param_names: *const *const c_char,
    param_vals: *const f64,
    out_mask: *mut u8,
    out_bits: *mut u64,
    n_words: usize,
    err: *mut u8,
    err_cap: usize,
) -> i32 {
    let expr_s = match std::str::from_utf8(std::slice::from_raw_parts(expr, expr_len)) {
        Ok(s) => s,
        Err(_) => {
            set_err(err, err_cap, "invalid UTF-8 expression");
            return 1;
        }
    };
    let mut cols_names = Vec::with_capacity(n_cols);
    let ptrs = if n_cols > 0 {
        std::slice::from_raw_parts(col_ptrs, n_cols)
    } else {
        &[]
    };
    let mut col_arrays: Vec<&[f64]> = Vec::with_capacity(n_cols);
    let names_c = if n_cols > 0 {
        std::slice::from_raw_parts(col_names, n_cols)
    } else {
        &[]
    };
    for i in 0..n_cols {
        match cstr(names_c[i]) {
            Ok(s) => cols_names.push(s),
            Err(e) => {
                set_err(err, err_cap, &e);
                return 1;
            }
        }
        if ptrs[i].is_null() {
            set_err(err, err_cap, "null column pointer");
            return 1;
        }
        col_arrays.push(std::slice::from_raw_parts(ptrs[i], n));
    }
    let mut params_names = Vec::with_capacity(n_params);
    let names_p = if n_params > 0 {
        std::slice::from_raw_parts(param_names, n_params)
    } else {
        &[]
    };
    for p in names_p {
        match cstr(*p) {
            Ok(s) => params_names.push(s),
            Err(e) => {
                set_err(err, err_cap, &e);
                return 1;
            }
        }
    }
    let params = if n_params > 0 {
        std::slice::from_raw_parts(param_vals, n_params).to_vec()
    } else {
        Vec::new()
    };
    let compiled = match parse_cached(expr_s, &cols_names, &params_names) {
        Ok(c) => c,
        Err(e) => {
            set_err(err, err_cap, &e);
            return 1;
        }
    };
    let words = match eval_compiled_bits(&compiled, &col_arrays, &params, n) {
        Ok(w) => w,
        Err(e) => {
            set_err(err, err_cap, &e);
            return 1;
        }
    };
    if !out_mask.is_null() {
        let m = std::slice::from_raw_parts_mut(out_mask, n);
        for i in 0..n {
            m[i] = ((words[i >> 6] >> (i & 63)) & 1) as u8;
        }
    }
    if !out_bits.is_null() {
        let dst = std::slice::from_raw_parts_mut(out_bits, n_words);
        let k = dst.len().min(words.len());
        dst[..k].copy_from_slice(&words[..k]);
        for w in dst[k..].iter_mut() {
            *w = 0;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn expr_basic() {
        let cols = vec!["dev".to_string(), "d".to_string()];
        let params = vec!["thr".to_string()];
        let (ast, uc, up, _) = parse_with("(dev > thr) & (d > 0.0)", &cols, &params).unwrap();
        assert_eq!(uc, vec![0, 1]);
        assert_eq!(up, vec![0]);
        let dev = [0.5, -0.1, 0.3];
        let d = [1.0, -2.0, 2.0];
        let env = Eval {
            n: 3,
            cols: vec![&dev, &d],
            params: &[0.2],
        };
        let v = eval_expr(&ast, &env).unwrap();
        match v {
            Val::Arr(a) => {
                assert_eq!(a.as_ref(), &[1.0, 0.0, 1.0]);
            }
            _ => panic!("expected array"),
        }
    }
}
