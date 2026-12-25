//! Fetch Headers semantics for adapters that assemble requests before transport.

use std::collections::BTreeMap;

use serde_json::Value;

use super::{ProviderHeaders, trim_http_whitespace};

fn byte_string_error(value: &str) -> Option<String> {
    for (index, unit) in value.encode_utf16().enumerate() {
        if unit > 0xff {
            return Some(format!(
                "Cannot convert argument to a ByteString because the character at index {index} has a value of {unit} which is greater than 255."
            ));
        }
    }
    None
}

const fn is_token_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(
            byte,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

fn validate_header_name(operation: &str, name: &str) -> Result<(), String> {
    if name.is_empty() || !name.bytes().all(is_token_byte) {
        return Err(format!(
            "Headers.{operation}: \"{name}\" is an invalid header name."
        ));
    }
    Ok(())
}

fn normalized_header_value(operation: &str, value: &str) -> Result<String, String> {
    let normalized = trim_http_whitespace(value);
    if normalized
        .chars()
        .any(|character| matches!(character, '\0' | '\r' | '\n'))
    {
        // Node's TypeError quotes the value. Do not copy that shape here:
        // authorization and custom headers can carry credentials.
        return Err(format!("Headers.{operation}: invalid header value."));
    }
    Ok(normalized.to_owned())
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
