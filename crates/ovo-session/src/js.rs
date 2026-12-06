//! ECMAScript `Date` semantics: `toISOString`, the ISO-only `Date` parser,
//! and `new Date(value).getTime()`.

#![expect(
    clippy::cognitive_complexity,
    reason = "the ISO date grammar is inherently branchy"
)]

use serde_json::Value;

/// Largest time value a JS `Date` can hold (`+275760-09-13T00:00:00.000Z`).
const MAX_TIME_MS: i64 = 8_640_000_000_000_000;
const MS_PER_DAY: i64 = 86_400_000;

/// Days since the Unix epoch of the first of `month` (1-based) in `year`,
/// using the proleptic Gregorian calendar (Howard Hinnant's algorithm).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let adjusted_year = year - i64::from(month <= 2);
    let era = adjusted_year.div_euclid(400);
    let year_of_era = adjusted_year - era * 400;
    let month_prime = if month > 2 { month - 3 } else { month + 9 };
    let day_of_year = (153 * month_prime + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

/// Civil year/month/day for a count of days since the Unix epoch.
const fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36524 - day_of_era / 146_096) / 365;
    let mut year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
    let month = if month_prime < 10 {
        month_prime + 3
    } else {
        month_prime - 9
    };
    if month <= 2 {
        year += 1;
    }
    (year, month, day)
}

/// `TimeClip`: truncation toward zero and the ±8.64e15 range limit.
fn time_clip(time: f64) -> Option<i64> {
    if !time.is_finite() || time.abs() > 8.64e15 {
        return None;
    }
    #[allow(clippy::cast_possible_truncation, reason = "range-checked above")]
    Some(time.trunc() as i64)
}

/// `Date.prototype.toISOString()`: `YYYY-MM-DDTHH:mm:ss.sssZ` with a
/// four-digit year for 0..=9999 and a signed six-digit year outside it.
///
/// JS throws a `RangeError` for dates outside ±8.64e15 ms; this port clamps
/// into the range instead so a corrupt timestamp never fails serialization.
#[must_use]
pub(crate) fn to_iso_string(ms: i64) -> String {
    let ms = ms.clamp(-MAX_TIME_MS, MAX_TIME_MS);
    let days = ms.div_euclid(MS_PER_DAY);
    let day_ms = ms - days * MS_PER_DAY;
    let (year, month, day) = civil_from_days(days);
    let hour = day_ms / 3_600_000;
    let minute = day_ms % 3_600_000 / 60_000;
    let second = day_ms % 60_000 / 1000;
    let millis = day_ms % 1000;
    let year_text = if (0..=9999).contains(&year) {
        format!("{year:04}")
    } else if year < 0 {
        format!("-{:06}", -year)
    } else {
        format!("+{year:06}")
    };
    format!("{year_text}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

/// `new Date(value).getTime()`; `None` is NaN.
#[must_use]
pub(crate) fn date_value(value: &Value) -> Option<i64> {
    match value {
        Value::String(text) => parse_date(text),
        Value::Number(number) => time_clip(number.as_f64()?),
        Value::Null => Some(0),
        Value::Bool(flag) => Some(i64::from(*flag)),
        Value::Array(_) | Value::Object(_) => None,
    }
}

fn take_two(bytes: &[u8], pos: &mut usize) -> Option<i64> {
    let pair = bytes.get(*pos..*pos + 2)?;
    if !pair.iter().all(u8::is_ascii_digit) {
        return None;
    }
    *pos += 2;
    parse_digits(pair)
}

/// V8's ISO date-time parser (not the legacy parser). Date-only and
/// date-time forms without an offset read as UTC — a documented deviation
/// from V8, which uses local time for offset-less date-times; vectors are
/// generated with `TZ=UTC` where both agree. Forms outside the ISO grammar
/// that V8's legacy parser accepts (`Jan 1 2025`, `2025/01/01`) are `None`.
#[must_use]
pub(crate) fn parse_date(text: &str) -> Option<i64> {
    let bytes = text.as_bytes();
    let mut pos = 0usize;

    let negative = match bytes.first() {
        Some(b'+') => {
            pos += 1;
            false
        }
        Some(b'-') => {
            pos += 1;
            true
        }
        _ => false,
    };
    let signed = matches!(bytes.first(), Some(b'+' | b'-'));
    let digits = if signed { 6 } else { 4 };
    let year_text = bytes.get(pos..pos + digits)?;
    if !year_text.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let magnitude: i64 = parse_digits(year_text)?;
    pos += digits;
    if negative && magnitude == 0 {
        return None;
    }
    let year = if negative { -magnitude } else { magnitude };

    let mut month = 1i64;
    let mut day = 1i64;
    let mut precision = 1;
    if bytes.get(pos) == Some(&b'-') {
        pos += 1;
        month = take_two(bytes, &mut pos)?;
        precision = 2;
        if bytes.get(pos) == Some(&b'-') {
            pos += 1;
            day = take_two(bytes, &mut pos)?;
            precision = 3;
        }
    }

    let mut hour = 0i64;
    let mut minute = 0i64;
    let mut second = 0i64;
    let mut millis = 0i64;
    let mut offset_ms = 0i64;
    let mut has_time = false;

    let separator = matches!(bytes.get(pos), Some(b'T' | b't' | b' '));
    if separator {
        if precision < 3 {
            return None;
        }
        pos += 1;
        has_time = true;
        hour = take_two(bytes, &mut pos)?;
        if bytes.get(pos) != Some(&b':') {
            return None;
        }
        pos += 1;
        minute = take_two(bytes, &mut pos)?;
        if bytes.get(pos) == Some(&b':') {
            pos += 1;
            second = take_two(bytes, &mut pos)?;
        }
        if bytes.get(pos) == Some(&b'.') {
            pos += 1;
            let start = pos;
            while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
                pos += 1;
            }
            let count = pos - start;
            if count == 0 {
                return None;
            }
            let significant = bytes.get(start..start + count.min(3))?;
            millis = parse_digits(significant)?;
            millis *= 10i64.pow(3 - u32::try_from(count.min(3)).unwrap_or(3));
        }
        match bytes.get(pos) {
            Some(b'Z' | b'z') => pos += 1,
            Some(b'+' | b'-') => {
                let sign = if bytes.get(pos) == Some(&b'-') {
                    -1i64
                } else {
                    1
                };
                pos += 1;
                let offset_hour = take_two(bytes, &mut pos)?;
                if bytes.get(pos) == Some(&b':') {
                    pos += 1;
                }
                let offset_minute = take_two(bytes, &mut pos)?;
                if !(0..=23).contains(&offset_hour) || !(0..=59).contains(&offset_minute) {
                    return None;
                }
                offset_ms = sign * (offset_hour * 3_600_000 + offset_minute * 60_000);
            }
            _ => {}
        }
    }

    if pos != bytes.len() {
        return None;
    }

    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    if has_time {
        if !(0..=24).contains(&hour) || !(0..=59).contains(&minute) || !(0..=59).contains(&second) {
            return None;
        }
        if hour == 24 && (minute != 0 || second != 0 || millis != 0) {
            return None;
        }
    }

    let days = days_from_civil(year, month, 1) + (day - 1);
    let time = days
        .checked_mul(MS_PER_DAY)?
        .checked_add(hour * 3_600_000 + minute * 60_000 + second * 1000 + millis)?
        .checked_sub(offset_ms)?;
    if time.abs() > MAX_TIME_MS {
        return None;
    }
    Some(time)
}

fn parse_digits(digits: &[u8]) -> Option<i64> {
    let mut value = 0i64;
    for byte in digits {
        value = value
            .checked_mul(10)?
            .checked_add(i64::from(byte.checked_sub(b'0')?))?;
    }
    Some(value)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn iso_string_examples() {
        assert_eq!(to_iso_string(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(to_iso_string(-1), "1969-12-31T23:59:59.999Z");
        assert_eq!(
            to_iso_string(253_402_300_800_000),
            "+010000-01-01T00:00:00.000Z"
        );
        assert_eq!(
            to_iso_string(-62_198_755_200_000),
            "-000001-01-01T00:00:00.000Z"
        );
        assert_eq!(
            to_iso_string(-8_640_000_000_000_000),
            "-271821-04-20T00:00:00.000Z"
        );
        assert_eq!(
            to_iso_string(8_640_000_000_000_000),
            "+275760-09-13T00:00:00.000Z"
        );
        // Clamped instead of throwing.
        assert_eq!(to_iso_string(i64::MAX), "+275760-09-13T00:00:00.000Z");
    }

    #[test]
    fn parse_examples() {
        assert_eq!(parse_date("2025"), Some(1_735_689_600_000));
        assert_eq!(
            parse_date("2025-01-01T00:00:00.1Z"),
            Some(1_735_689_600_100)
        );
        assert_eq!(
            parse_date("2025-01-01T00:00:00.12345Z"),
            Some(1_735_689_600_123)
        );
        assert_eq!(parse_date("2025-01-01T24:00:00Z"), Some(1_735_776_000_000));
        assert_eq!(parse_date("2025-01-01T24:00:01Z"), None);
        assert_eq!(parse_date("2025-01-01T23:59:60Z"), None);
        assert_eq!(parse_date("2025-01-01T00Z"), None);
        assert_eq!(
            parse_date("2025-01-01T00:00:00+0100"),
            Some(1_735_686_000_000)
        );
        assert_eq!(
            parse_date("2025-01-01T00:00:00+23:59"),
            Some(1_735_603_260_000)
        );
        assert_eq!(parse_date("2025-01-01T00:00:00+24:00"), None);
        assert_eq!(parse_date("2025-01-32"), None);
        assert_eq!(parse_date("2025-00-01"), None);
        assert_eq!(parse_date("20250101"), None);
        assert_eq!(parse_date("2025-01-01T00:00:00.Z"), None);
        assert_eq!(parse_date("2025-01-01T00:00:00,123Z"), None);
        assert_eq!(parse_date(" 2025-01-01T00:00:00Z"), None);
        assert_eq!(parse_date("Jan 1 2025"), None);
        assert_eq!(parse_date("2025/01/01"), None);
        assert_eq!(parse_date("2025-1-1"), None);
    }

    #[test]
    fn day_overflow_rolls_into_next_month() {
        assert_eq!(parse_date("2025-02-30"), parse_date("2025-03-02"));
    }

    #[test]
    fn boundary_dates() {
        assert_eq!(
            parse_date("+275760-09-13T00:00:00.000Z"),
            Some(8_640_000_000_000_000)
        );
        assert_eq!(parse_date("+275760-09-13T00:00:00.001Z"), None);
        assert_eq!(
            parse_date("-271821-04-20T00:00:00.000Z"),
            Some(-8_640_000_000_000_000)
        );
        assert_eq!(parse_date("-000000-01-01"), None);
        assert_eq!(parse_date("2025-01-01"), Some(1_735_689_600_000));
        assert_eq!(parse_date("2025-01-01 00:00:00Z"), Some(1_735_689_600_000));
        assert_eq!(parse_date("2025-01-01t00:00:00z"), Some(1_735_689_600_000));
    }

    #[test]
    fn value_conversion() {
        assert_eq!(date_value(&json!("2025")), Some(1_735_689_600_000));
        assert_eq!(date_value(&json!(0)), Some(0));
        assert_eq!(date_value(&json!(1.9)), Some(1));
        assert_eq!(date_value(&json!(-1.9)), Some(-1));
        assert_eq!(date_value(&Value::Null), Some(0));
        assert_eq!(date_value(&json!(true)), Some(1));
        assert_eq!(date_value(&json!(false)), Some(0));
        assert_eq!(date_value(&json!([])), None);
        assert_eq!(date_value(&json!({})), None);
        assert_eq!(date_value(&json!(8.64e15)), Some(8_640_000_000_000_000));
        assert_eq!(date_value(&json!(8.64e15 + 1.0)), None);
    }

    #[test]
    fn iso_round_trip() {
        for ms in [
            0,
            -1,
            1_735_689_600_123,
            -8_640_000_000_000_000,
            8_640_000_000_000_000,
        ] {
            assert_eq!(parse_date(&to_iso_string(ms)), Some(ms));
        }
    }
}

/// parity: SESSION-JS-DATE
#[cfg(test)]
mod vectors {
    #![expect(clippy::panic, reason = "vector replay tests fail by panicking")]
    #![expect(clippy::shadow_unrelated, reason = "loop bindings shadow per case")]
    #![expect(clippy::excessive_nesting, reason = "case tables nest by shape")]

    use serde_json::Value;

    use super::{date_value, parse_date, to_iso_string};

    fn vector(path: &str) -> Value {
        let full = format!("{}/../../{}", env!("CARGO_MANIFEST_DIR"), path);
        let text = std::fs::read_to_string(&full).unwrap_or_else(|error| panic!("{path}: {error}"));
        ovo_ai::json::from_str(&text).unwrap_or_else(|error| panic!("{path}: {error}"))
    }

    fn cases() -> Vec<Value> {
        vector("vectors/session/js-date.json")
            .get("cases")
            .and_then(Value::as_array)
            .expect("cases")
            .clone()
    }

    #[test]
    fn js_date_vectors() {
        // Strings outside the ISO grammar are NaN in ovo wherever they
        // appear (`js-date-legacy`); the plain parse case asserts the
        // documented deviation for them and exact values for everything else.
        let legacy: std::collections::HashSet<String> = cases()
            .iter()
            .filter(|case| case.get("name").and_then(Value::as_str) == Some("parse-legacy"))
            .flat_map(|case| {
                case.get("input")
                    .and_then(|input| input.get("strings"))
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default()
            })
            .filter_map(|text| text.as_str().map(str::to_owned))
            .collect();
        for case in cases() {
            let name = case.get("name").and_then(Value::as_str).expect("name");
            let input = case.get("input").expect("input");
            let expected = case
                .get("expected")
                .and_then(|e| e.get("values"))
                .and_then(Value::as_array)
                .expect("values");
            match name {
                "parse" => {
                    let strings = input
                        .get("strings")
                        .and_then(Value::as_array)
                        .expect("strings");
                    for (text, expected) in strings.iter().zip(expected) {
                        let text = text.as_str().expect("string");
                        let actual = parse_date(text);
                        if legacy.contains(text) {
                            assert_eq!(actual, None, "legacy parse {text} must be None");
                            continue;
                        }
                        let expected_ms = expected.as_i64();
                        assert_eq!(
                            actual, expected_ms,
                            "parse {text}: actual {actual:?} expected {expected_ms:?}"
                        );
                    }
                }
                "parse-legacy" => {
                    // js-date-legacy: strings outside the ISO grammar are NaN
                    // in ovo, whatever V8's legacy parser accepts.
                    let strings = input
                        .get("strings")
                        .and_then(Value::as_array)
                        .expect("strings");
                    for text in strings {
                        assert_eq!(
                            parse_date(text.as_str().expect("string")),
                            None,
                            "legacy parse {text} must be None"
                        );
                    }
                }
                "date-value" => {
                    let values = input
                        .get("values")
                        .and_then(Value::as_array)
                        .expect("values");
                    for (value, expected) in values.iter().zip(expected) {
                        let actual = date_value(value);
                        let expected_ms = expected.as_i64();
                        assert_eq!(
                            actual, expected_ms,
                            "date_value {value}: actual {actual:?} expected {expected_ms:?}"
                        );
                    }
                }
                "to-iso-string" => {
                    let values = input
                        .get("values")
                        .and_then(Value::as_array)
                        .expect("values");
                    for (ms, expected) in values.iter().zip(expected) {
                        let actual = to_iso_string(ms.as_i64().expect("ms"));
                        assert_eq!(
                            actual,
                            expected.as_str().expect("iso string"),
                            "to_iso_string {ms}"
                        );
                    }
                }
                other => panic!("unknown case {other}"),
            }
        }
    }
}
