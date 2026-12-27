//! Fast CME/Chicago trading-day grouping from epoch-nanosecond timestamps.
//! Matches pandas `America/Chicago` DST rules for 2007+; returns 1 to request
//! the Python/pandas fallback for out-of-range or unsorted inputs.

#[inline]
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = y - if m <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

#[inline]
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (y + if m <= 2 { 1 } else { 0 }, m, d)
}

#[inline]
fn weekday_from_days(days: i64) -> i64 {
    (days + 3).rem_euclid(7) // Monday=0 .. Sunday=6
}

fn nth_sunday(year: i64, month: i64, n: i64) -> i64 {
    let first = days_from_civil(year, month, 1);
    let wd = weekday_from_days(first);
    let offset = (6 - wd).rem_euclid(7);
    first + offset + 7 * (n - 1)
}

fn last_sunday(year: i64, month: i64) -> i64 {
    let next_first = days_from_civil(year, month + 1, 1);
    let last = next_first - 1;
    let wd = weekday_from_days(last);
    last - (wd - 6).rem_euclid(7)
}

#[inline]
fn chicago_offset_secs(utc_secs: i64) -> i64 {
    let days = utc_secs.div_euclid(86400);
    let (year, _, _) = civil_from_days(days);
    let (start_day, end_day) = if year >= 2007 {
        (nth_sunday(year, 3, 2), nth_sunday(year, 11, 1))
    } else {
        (nth_sunday(year, 4, 1), last_sunday(year, 10))
    };
    let start_utc = start_day * 86400 + 8 * 3600; // 02:00 CST
    let end_utc = end_day * 86400 + 7 * 3600; // 02:00 CDT
    if utc_secs >= start_utc && utc_secs < end_utc {
        -5 * 3600
    } else {
        -6 * 3600
    }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_trading_day_chicago(
    ts: *const i64,
    n: usize,
    roll_hour: i64,
    out_ids: *mut i64,
    out_day_end: *mut i64,
    out_day_nums: *mut i64,
    out_nd: *mut usize,
) -> i32 {
    if n == 0 {
        *out_nd = 0;
        return 0;
    }
    if !(0..=23).contains(&roll_hour) {
        return 1;
    }
    let ts_s = std::slice::from_raw_parts(ts, n);
    let ids = std::slice::from_raw_parts_mut(out_ids, n);
    let ns_per_day: i64 = 86_400_000_000_000;
    let roll_ns: i64 = roll_hour * 3_600_000_000_000;
    let mut prev_day = i64::MIN;
    let mut cur_id: i64 = -1;
    let mut nd = 0usize;
    for i in 0..n {
        let t = ts_s[i];
        let utc_sec = t.div_euclid(1_000_000_000);
        let udays = utc_sec.div_euclid(86400);
        let (year, _, _) = civil_from_days(udays);
        if !(2007..=2099).contains(&year) {
            return 1;
        }
        // pandas subtracts a Timedelta from the tz-aware timestamp as elapsed
        // time (UTC instant), then removes the timezone and normalises the date.
        let shifted_utc_ns = t - roll_ns;
        let shifted_utc_sec = shifted_utc_ns.div_euclid(1_000_000_000);
        let (syear, _, _) = civil_from_days(shifted_utc_sec.div_euclid(86400));
        if !(2007..=2099).contains(&syear) {
            return 1;
        }
        let off = chicago_offset_secs(shifted_utc_sec);
        let shifted_local_ns = shifted_utc_ns + off * 1_000_000_000;
        let day = shifted_local_ns.div_euclid(ns_per_day);
        if i > 0 && day < prev_day {
            return 1;
        }
        if day != prev_day {
            if nd > 0 {
                *out_day_end.add(nd - 1) = (i - 1) as i64;
                *out_day_nums.add(nd - 1) = prev_day;
            }
            cur_id += 1;
            prev_day = day;
            nd += 1;
        }
        ids[i] = cur_id;
    }
    *out_day_end.add(nd - 1) = (n - 1) as i64;
    *out_day_nums.add(nd - 1) = prev_day;
    *out_nd = nd;
    0
}
