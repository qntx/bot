//! Fetch header semantics at the HTTP boundary.

use std::collections::BTreeMap;

use reqwest::header::HeaderMap;
use serde_json::Value;

use super::{ProviderHeaders, byte_string_error, normalized_header_value, validate_header_name};

/// Fetch exposes one character per HTTP byte, not a UTF-8 decode.
pub(crate) fn byte_string(bytes: &[u8]) -> String {
    bytes.iter().copied().map(char::from).collect()
}

/// Fetch joins fields in wire order. Set-Cookie entries iterate separately,
/// so only the last one survives conversion to a record.
pub(crate) fn fetch_value(headers: &HeaderMap, name: &str) -> Option<String> {
    let mut parts = headers.get_all(name).iter();
    let mut value = byte_string(parts.next()?.as_bytes());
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
