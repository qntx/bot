//! Fetch header semantics at the HTTP boundary.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use jiff::fmt::strtime;
use jiff::tz::TimeZone;
use reqwest::header::HeaderMap;
use serde_json::Value;

use super::{
    HeaderRecord, ProviderHeaders, byte_string_error, normalized_header_value, validate_header_name,
};

/// Fetch exposes one character per HTTP byte, not a UTF-8 decode.
pub(crate) fn byte_string(value: &reqwest::header::HeaderValue) -> String {
    value.as_bytes().iter().copied().map(char::from).collect()
}

/// Repeated Set-Cookie entries overwrite each other in pi's object projection.
pub(crate) fn fetch_value(headers: &HeaderMap, name: &str) -> Option<String> {
    let mut parts = headers.get_all(name).iter();
    let mut value = byte_string(parts.next()?);
    for part in parts {
        if name == "set-cookie" {
            value.clear();
        } else {
            value.push_str(", ");
        }
        value.extend(part.as_bytes().iter().copied().map(char::from));
    }
    Some(value)
}

impl HeaderRecord {
    /// Read only the original Fetch retry fields. In particular, callback
    /// masking must not change a server delay or retry veto.
    pub(crate) async fn fetch_retry_hints(headers: &HeaderMap) -> Self {
        let mut hints = Self::default();
        for name in ["retry-after-ms", "retry-after", "x-should-retry"] {
            let Some(value) = fetch_value(headers, name) else {
                continue;
            };
            let hint = if name == "x-should-retry" {
                Some(value)
            } else {
                delay_prefix(&value, name == "retry-after").await
            };
            if let Some(hint) = hint {
                hints.entries.push((name.to_owned(), hint));
            }
        }
        hints
    }
}

/// `Number.parseFloat` takes the longest decimal prefix, including on joined headers.
async fn delay_prefix(value: &str, seconds: bool) -> Option<String> {
    static DECIMAL: LazyLock<Option<regex::Regex>> = LazyLock::new(|| {
        regex::Regex::new(r"^[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?").ok()
    });
    let Some(prefix) = DECIMAL.as_ref()?.find(crate::text::js_trim_start(value)) else {
        if !seconds {
            return None;
        }
        return retry_date(value).await;
    };
    let number = prefix.as_str().parse::<f64>().ok()?;
    let millis = if seconds { number * 1000.0 } else { number };
    millis.is_finite().then(|| prefix.as_str().to_owned())
}

/// Node's `Date.parse` ignores the weekday, pivots short years at 50, and
/// reads a zone-less clock in local time. Pass the resulting instant to the
/// shared retry policy as IMF-fixdate, without changing callback headers.
async fn retry_date(value: &str) -> Option<String> {
    let gmt = value
        .rsplit_once(' ')
        .filter(|(_, zone)| zone.eq_ignore_ascii_case("GMT"));
    let date = gmt.map_or(value, |(date, _)| date);
    let mut fields = strtime::parse("%a, %d %b %Y %T", date)
        .or_else(|_| strtime::parse("%A, %d-%b-%Y %T", date))
        .or_else(|_| strtime::parse("%a %b %e %T %Y", date))
        .ok()?;
    fields.set_weekday(None);
    let year = fields.year()?;
    if (0..100).contains(&year) {
        fields
            .set_year(Some(year + if year < 50 { 2000 } else { 1900 }))
            .ok()?;
    }
    let local = fields.to_datetime().ok()?;
    let zone = if gmt.is_some() {
        TimeZone::UTC
    } else {
        // System zone discovery may read the host's zoneinfo files.
        tokio::task::spawn_blocking(TimeZone::system).await.ok()?
    };
    strtime::format("%a, %d %b %Y %T GMT", zone.to_timestamp(local).ok()?).ok()
}

/// Fetch validates every write, even if a later operation removes that name.
#[derive(Default)]
pub(crate) struct FetchHeaders(BTreeMap<String, String>);

impl FetchHeaders {
    pub(crate) fn set(&mut self, name: &str, value: &str) -> Result<(), String> {
        // WebIDL converts both arguments to ByteString before validating the name.
        if let Some(error) = byte_string_error(name).or_else(|| byte_string_error(value)) {
            return Err(error);
        }
        validate_header_name("set", name)?;
        self.0.insert(
            name.to_ascii_lowercase(),
            normalized_header_value("set", value)?,
        );
        Ok(())
    }

    fn delete(&mut self, name: &str) -> Result<(), String> {
        if let Some(error) = byte_string_error(name) {
            return Err(error);
        }
        validate_header_name("delete", name)?;
        self.0.remove(&name.to_ascii_lowercase());
        Ok(())
    }

    pub(crate) fn apply(&mut self, overrides: Option<&ProviderHeaders>) -> Result<(), String> {
        for (name, value) in overrides.into_iter().flatten() {
            if value.is_null() {
                self.delete(name)?;
            } else if let Some(value) = value.as_str() {
                self.set(name, value)?;
            }
        }
        Ok(())
    }

    pub(crate) fn into_record(self) -> ProviderHeaders {
        self.0
            .into_iter()
            .map(|(name, value)| (name, Value::String(value)))
            .collect()
    }
}
