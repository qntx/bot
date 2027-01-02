//! Self-contained offline HTML template assembly for session exports.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;

use super::{ExportError, ExportSnapshot};

const TEMPLATE: &str = include_str!("template.html");

fn escape_html_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            other => out.push(other),
        }
    }
    out
}

pub(super) fn render_html(snapshot: &ExportSnapshot) -> Result<String, ExportError> {
    let json = ovo_ai::json::to_string(snapshot)
        .map_err(|error| ExportError::Serialize(error.to_string()))?;
    // Standard base64 uses only [A-Za-z0-9+/=], so it can never close the script element.
    let encoded = BASE64.encode(json.as_bytes());
    let title = snapshot
        .header
        .get("id")
        .and_then(serde_json::Value::as_str)
        .map_or_else(
            || format!("{} session export", ovo_config::APP_NAME),
            |id| format!("{} session {id}", ovo_config::APP_NAME),
        );
    Ok(TEMPLATE
        .replace("{{TITLE}}", &escape_html_text(&title))
        .replace("{{SESSION_DATA}}", &encoded))
}
