// Ported from earendil-works/pi packages/coding-agent/src/utils/frontmatter.ts (MIT).
//! `utils/frontmatter.ts` — YAML frontmatter extraction with upstream's
//! UTF-16 index arithmetic.

use ovo_ai::text::{js_slice, js_trim};
use serde_json::{Map, Value};

/// Parsed frontmatter: the YAML document converted to JSON, and the body.
///
/// `value` mirrors upstream's `parse(yaml) ?? {}` exactly: a null document
/// (empty yaml included) reads as `{}`, while scalar and sequence
/// documents stay scalar and sequence — only the accessors treat them as
/// fieldless.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Frontmatter {
    /// The document body after the closing `---`, JS-trimmed.
    pub body: String,
    /// The YAML document as JSON; non-finite floats read as null like
    /// `JSON.stringify`.
    pub value: Value,
}

impl Frontmatter {
    /// The string value of `key`, upstream's `typeof frontmatter[key] ===
    /// "string"` reads.
    #[must_use]
    pub fn string(&self, key: &str) -> Option<&str> {
        self.value.get(key).and_then(Value::as_str)
    }

    /// Whether `key` is exactly boolean `true`, upstream's
    /// `frontmatter[key] === true` reads.
    #[must_use]
    pub fn is_true(&self, key: &str) -> bool {
        self.value.get(key) == Some(&Value::Bool(true))
    }
}

/// Frontmatter YAML parse failure. The text is yaml-rust2's, not npm
/// `yaml`'s (class `engine-error-text`).
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum FrontmatterError {
    /// The YAML document does not parse.
    #[error("invalid frontmatter YAML: {0}")]
    Yaml(String),
}

/// `indexOf` over UTF-16 code units: the unit index of the first
/// `needle` occurrence at or after unit `from`. A BMP-only needle matches
/// whole characters, so walking char boundaries is exactly the JS result.
fn js_index_of(text: &str, needle: &str, from: usize) -> Option<usize> {
    let mut units = 0usize;
    for (offset, c) in text.char_indices() {
        if units >= from
            && text
                .get(offset..)
                .is_some_and(|rest| rest.starts_with(needle))
        {
            return Some(units);
        }
        units += c.len_utf16();
    }
    None
}

/// Strip one leading U+FEFF (upstream `stripBom`).
pub(crate) fn strip_bom(text: &str) -> &str {
    text.trim_prefix('\u{feff}')
}

/// YAML document to JSON. `Real` parses as f64 — non-finite values read
/// as null like `JSON.stringify` — and hash keys stringify like JS object
/// keys.
fn yaml_to_json(yaml: &yaml_rust2::Yaml) -> Value {
    use yaml_rust2::Yaml;
    match yaml {
        Yaml::Real(text) => text
            .parse::<f64>()
            .ok()
            .filter(|number| number.is_finite())
            .map_or(Value::Null, Value::from),
        Yaml::Integer(number) => Value::from(*number),
        Yaml::String(text) => Value::String(text.clone()),
        Yaml::Boolean(flag) => Value::Bool(*flag),
        Yaml::Array(items) => Value::Array(items.iter().map(yaml_to_json).collect()),
        Yaml::Hash(hash) => {
            let mut object = Map::new();
            for (key, value) in hash {
                let key_text = match key {
                    Yaml::String(text) | Yaml::Real(text) => text.clone(),
                    Yaml::Integer(number) => number.to_string(),
                    Yaml::Boolean(flag) => flag.to_string(),
                    _ => continue,
                };
                object.insert(key_text, yaml_to_json(value));
            }
            Value::Object(object)
        }
        _ => Value::Null,
    }
}

/// `parseFrontmatter` (utils/frontmatter.ts).
///
/// One leading U+FEFF stripped, newlines normalized, `---` fences searched
/// at UTF-16 indices. A cut inside a surrogate pair drops the half
/// character (class `lone-surrogates`): the Rust string cannot hold the
/// half code unit upstream keeps.
///
/// # Errors
/// [`FrontmatterError`] when the YAML document does not parse.
pub fn parse_frontmatter(content: &str) -> Result<Frontmatter, FrontmatterError> {
    let normalized = strip_bom(content).replace("\r\n", "\n").replace('\r', "\n");
    let yaml_string = if normalized.starts_with("---") {
        js_index_of(&normalized, "\n---", 3).map(|end| {
            let yaml = js_slice(&normalized, 4, end).to_owned();
            let body = js_trim(js_slice(
                &normalized,
                end + 4,
                ovo_ai::text::js_len(&normalized),
            ))
            .to_owned();
            (yaml, body)
        })
    } else {
        None
    };
    let Some((yaml, body)) = yaml_string else {
        return Ok(Frontmatter {
            body: normalized,
            value: Value::Object(Map::new()),
        });
    };
    let documents = yaml_rust2::YamlLoader::load_from_str(&yaml)
        .map_err(|error| FrontmatterError::Yaml(error.to_string()))?;
    if documents.len() > 1 {
        return Err(FrontmatterError::Yaml(String::from(
            "source contains multiple documents",
        )));
    }
    // yaml-rust2 reports an empty document as `BadValue`; both read as
    // upstream's `parse(yaml) ?? {}`.
    let value = match documents.first() {
        None | Some(yaml_rust2::Yaml::Null | yaml_rust2::Yaml::BadValue) => {
            Value::Object(Map::new())
        }
        Some(document) => yaml_to_json(document),
    };
    Ok(Frontmatter { body, value })
}

/// `stripFrontmatter` — the body of [`parse_frontmatter`].
///
/// # Errors
/// [`FrontmatterError`] when the YAML document does not parse.
pub fn strip_frontmatter(content: &str) -> Result<String, FrontmatterError> {
    parse_frontmatter(content).map(|parsed| parsed.body)
}
