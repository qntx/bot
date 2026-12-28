//! Fetch Headers semantics for adapters that assemble requests before transport.

use std::collections::BTreeMap;

use serde_json::Value;

use super::{ProviderHeaders, byte_string_error, normalized_header_value, validate_header_name};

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

    /// Defer only recognized credential writes until the effective value is
    /// known. All other Fetch operations must still be validated in order.
    pub(crate) fn chat(sources: &[Option<&ProviderHeaders>]) -> Result<Self, String> {
        let mut headers = Self::default();
        for (name, value) in sources.iter().copied().flatten().flatten() {
            match value {
                Value::Null => headers.delete(name)?,
                Value::String(text) if crate::auth::redact::credential_header(name) => {
                    headers.0.insert(name.to_ascii_lowercase(), text.clone());
                }
                Value::String(text) => headers.set(name, text)?,
                _ => {}
            }
        }
        Ok(headers)
    }

    pub(crate) fn into_record(self) -> ProviderHeaders {
        self.0
            .into_iter()
            .map(|(name, value)| (name, Value::String(value)))
            .collect()
    }
}
