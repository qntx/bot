//! ECMAScript `Date` serialization and value coercion. ISO parsing is
//! shared through `ovo_ai::text`; offset-less ISO date-times resolve in the
//! process local timezone via `jiff`.

use jiff::civil::DateTime;
use jiff::tz::TimeZone;
use ovo_ai::text::{ParsedJsIsoDate, parse_js_iso_date};
use serde_json::Value;

/// Largest time value a JS `Date` can hold (`+275760-09-13T00:00:00.000Z`).
const MAX_TIME_MS: i64 = 8_640_000_000_000_000;
const MS_PER_DAY: i64 = 86_400_000;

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
pub fn to_iso_string(ms: i64) -> String {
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

/// Parse an ECMAScript ISO date-time string in the given timezone.
///
/// Date-only forms (`YYYY`, `YYYY-MM`, `YYYY-MM-DD`) and explicit-offset forms
/// (`Z`, `±HH:MM`, `±HHMM`) stay UTC. Date-time forms without a trailing offset
/// resolve in `tz` with compatible DST disambiguation (matching V8).
#[must_use]
pub(crate) fn parse_date_in_tz(text: &str, tz: &TimeZone) -> Option<i64> {
    let naive_ms = match parse_js_iso_date(text)? {
        ParsedJsIsoDate::UtcMs(ms) => return Some(ms),
        ParsedJsIsoDate::LocalNaiveMs(ms) => ms,
    };
    let days = naive_ms.div_euclid(MS_PER_DAY);
    let day_ms = naive_ms - days * MS_PER_DAY;
    let (year, month, day) = civil_from_days(days);
    let hour = i8::try_from(day_ms / 3_600_000).ok()?;
    let minute = i8::try_from(day_ms % 3_600_000 / 60_000).ok()?;
    let second = i8::try_from(day_ms % 60_000 / 1000).ok()?;
    let millis = i32::try_from(day_ms % 1000).ok()?;
    let ms = if year < -9998 {
        naive_ms - i64::from(tz.to_offset(jiff::Timestamp::MIN).seconds()) * 1000
    } else {
        // Beyond year 9998, V8 projects onto the equivalent 400-year Gregorian
        // cycle when querying the timezone rule table.
        let civil_year = if year <= 9998 {
            i16::try_from(year).ok()?
        } else {
            i16::try_from(2400 + year.rem_euclid(400)).ok()?
        };
        let dt = DateTime::new(
            civil_year,
            i8::try_from(month).ok()?,
            i8::try_from(day).ok()?,
            hour,
            minute,
            second,
            millis * 1_000_000,
        )
        .ok()?;
        let compatible_ms = tz.to_timestamp(dt).ok()?.as_millisecond();
        // Carry the gap adjustment back to the original year. The post-gap
        // offset alone would put a skipped wall time before the transition.
        let projected_ms = TimeZone::UTC.to_timestamp(dt).ok()?.as_millisecond();
        naive_ms + (compatible_ms - projected_ms)
    };
    (ms.abs() <= MAX_TIME_MS).then_some(ms)
}

/// Parse an ECMAScript ISO date-time string in the process local timezone.
#[must_use]
pub(crate) fn parse_date(text: &str) -> Option<i64> {
    parse_date_in_tz(text, &TimeZone::system())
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

#[cfg(test)]
mod tests {
    use ovo_ai::text::js_iso_date_parse as parse_date;
    use serde_json::{Value, json};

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

    use super::{date_value, parse_date, parse_date_in_tz, to_iso_string};

    #[test]
    fn js_date_vectors() {
        let cases = ovo_testkit::support::vector_cases("vectors/session/js-date.json");
        // Strings outside the ISO grammar are NaN in ovo wherever they
        // appear (`js-date-legacy`); the plain parse case asserts the
        // documented deviation for them and exact values for everything else.
        let legacy: std::collections::HashSet<&str> = cases
            .iter()
            .filter(|case| case.get("name").and_then(Value::as_str) == Some("parse-legacy"))
            .filter_map(|case| {
                case.get("input")
                    .and_then(|input| input.get("strings"))
                    .and_then(Value::as_array)
            })
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let env_tz = std::env::var("TZ").ok();
        for case in &cases {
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
                        let actual = parse_date_in_tz(text, &jiff::tz::TimeZone::UTC);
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
                other if other.starts_with("parse-tz/") => {
                    let tz_name = input.get("tz").and_then(Value::as_str).expect("tz");
                    let tz = jiff::tz::TimeZone::get(tz_name).expect("timezone");
                    let strings = input
                        .get("strings")
                        .and_then(Value::as_array)
                        .expect("strings");
                    let check_system = env_tz.as_deref() == Some(tz_name);
                    for (text, expected) in strings.iter().zip(expected) {
                        let text = text.as_str().expect("string");
                        let expected_ms = expected.as_i64();
                        let actual = parse_date_in_tz(text, &tz);
                        assert_eq!(
                            actual, expected_ms,
                            "parse-tz/{tz_name} {text}: actual {actual:?} expected {expected_ms:?}"
                        );
                        if check_system {
                            let sys_actual = parse_date(text);
                            assert_eq!(
                                sys_actual, expected_ms,
                                "system TZ={tz_name} {text}: actual {sys_actual:?} expected {expected_ms:?}"
                            );
                        }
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
