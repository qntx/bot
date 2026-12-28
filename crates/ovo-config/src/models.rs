//! Blocking models.json loading and provider catalog composition.

use std::fmt;
use std::path::{Path, PathBuf};

use ovo_ai::text::js_number_to_string;
use ovo_ai::types::model::{AnyModel, ModelThinkingLevel};
use ovo_schema::{ToolSchemaValidator, ValidationError};
use serde_json::{Map, Value};

use crate::paths::lexical;

const SCHEMA_JSON: &str = include_str!("../schemas/models.schema.json");
/// The result of loading a models.json file.
#[derive(Debug)]
#[non_exhaustive]
pub struct ModelsLoad {
    /// The immutable configuration snapshot; empty when `error` is set.
    pub config: ModelsConfig,
    /// Load, parse, or schema diagnostic.
    pub error: Option<ModelsConfigError>,
}

/// An immutable models.json snapshot. `Debug` shows counts, never raw entries.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct ModelsConfig {
    providers: Map<String, Value>,
}

impl fmt::Debug for ModelsConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelsConfig")
            .field("provider_count", &self.providers.len())
            .finish()
    }
}

// Every borrowed view retains a raw JSON object, including unrecognized fields.
macro_rules! debug_views {
    ($($view:ident),+ $(,)?) => {
        $(impl fmt::Debug for $view<'_> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct(stringify!($view))
                    .field("field_count", &self.raw.len())
                    .finish()
            }
        })+
    };
}

debug_views!(
    ProviderConfig,
    ModelDefinitionConfig,
    ModelOverrideConfig,
    CostConfig,
    InputLimitsConfig,
    ImageInputLimitsConfig,
    ThinkingLevelMapConfig,
    SamplingParamsByLevelConfig,
);

/// A models.json load failure.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ModelsConfigError {
    /// File I/O failed.
    #[error("Failed to load models.json: {source}\n\nFile: {}", path.display())]
    Load {
        /// The models.json path.
        path: PathBuf,
        /// I/O error.
        #[source]
        source: std::io::Error,
    },
    /// JSON parsing failed.
    #[error("Failed to parse models.json: {source}\n\nFile: {}", path.display())]
    Parse {
        /// The models.json path.
        path: PathBuf,
        /// Parse error.
        #[source]
        source: ovo_ai::json::JsonError,
    },
    /// Schema validation failed.
    #[error("Invalid models.json schema:\n{errors}\n\nFile: {}", path.display())]
    Schema {
        /// The models.json path.
        path: PathBuf,
        /// The indented error list.
        errors: String,
    },
}

impl ModelsConfig {
    /// Loads models.json. A missing file is an empty configuration without an error.
    #[must_use]
    pub fn load(path: &Path) -> ModelsLoad {
        let path = lexical(path);
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return ModelsLoad {
                    config: Self::default(),
                    error: None,
                };
            }
            Err(error) => {
                return ModelsLoad {
                    config: Self::default(),
                    error: Some(ModelsConfigError::Load {
                        path,
                        source: error,
                    }),
                };
            }
        };
        Self::parse(&text, &path)
    }

    /// Parses one models.json document without throwing.
    #[must_use]
    pub fn parse(text: &str, path_for_messages: &Path) -> ModelsLoad {
        let path = lexical(path_for_messages);
        let stripped = strip_json_comments(text.trim_prefix('\u{feff}'));
        let parsed: Value = match ovo_ai::json::from_str(&stripped) {
            Ok(value) => value,
            Err(error) => {
                return ModelsLoad {
                    config: Self::default(),
                    error: Some(ModelsConfigError::Parse {
                        path,
                        source: error,
                    }),
                };
            }
        };
        let validator = serde_json::from_str(SCHEMA_JSON)
            .ok()
            .and_then(|schema| ToolSchemaValidator::compile(&schema).ok());
        let Some(validator) = validator else {
            return ModelsLoad {
                config: Self::default(),
                error: Some(ModelsConfigError::Schema {
                    path,
                    errors: String::from("  - root: invalid published schema"),
                }),
            };
        };
        if !validator.check(&parsed) {
            let errors = validator
                .errors(&parsed)
                .iter()
                .map(|error| {
                    format!(
                        "  - {}: {}",
                        format_validation_path(error),
                        typebox_message(error)
                    )
                })
                .collect::<Vec<_>>()
                .join("\n");
            return ModelsLoad {
                config: Self::default(),
                error: Some(ModelsConfigError::Schema { path, errors }),
            };
        }
        let providers = parsed
            .get("providers")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        ModelsLoad {
            config: Self { providers },
            error: None,
        }
    }

    /// Provider ids in file order.
    #[must_use]
    pub fn providers(&self) -> Vec<&str> {
        self.providers.keys().map(String::as_str).collect()
    }

    /// A typed borrowed view of one provider entry.
    #[must_use]
    pub fn provider(&self, id: &str) -> Option<ProviderConfig<'_>> {
        self.providers
            .get(id)
            .and_then(Value::as_object)
            .map(|raw| ProviderConfig { raw })
    }

    /// The preserved raw providers object.
    #[must_use]
    pub const fn raw_providers(&self) -> &Map<String, Value> {
        &self.providers
    }
}

fn get_str<'a>(map: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    map.get(key).and_then(Value::as_str)
}

fn get_bool(map: &Map<String, Value>, key: &str) -> Option<bool> {
    map.get(key).and_then(Value::as_bool)
}

fn get_number(map: &Map<String, Value>, key: &str) -> Option<f64> {
    map.get(key).and_then(Value::as_f64)
}

fn get_object<'a>(map: &'a Map<String, Value>, key: &str) -> Option<&'a Map<String, Value>> {
    map.get(key).and_then(Value::as_object)
}

/// Typed borrowed view of a provider entry.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct ProviderConfig<'a> {
    raw: &'a Map<String, Value>,
}

impl<'a> ProviderConfig<'a> {
    /// The preserved raw provider object.
    #[must_use]
    pub const fn raw(self) -> &'a Map<String, Value> {
        self.raw
    }
    /// `name`.
    #[must_use]
    pub fn name(self) -> Option<&'a str> {
        get_str(self.raw, "name")
    }
    /// `baseUrl`.
    #[must_use]
    pub fn base_url(self) -> Option<&'a str> {
        get_str(self.raw, "baseUrl")
    }
    /// `apiKey`, unresolved.
    #[must_use]
    pub fn api_key(self) -> Option<&'a str> {
        get_str(self.raw, "apiKey")
    }
    /// `api`.
    #[must_use]
    pub fn api(self) -> Option<&'a str> {
        get_str(self.raw, "api")
    }
    /// `oauth`.
    #[must_use]
    pub fn oauth(self) -> Option<&'a str> {
        get_str(self.raw, "oauth")
    }
    /// `headers`, unresolved.
    #[must_use]
    pub fn headers(self) -> Option<&'a Map<String, Value>> {
        get_object(self.raw, "headers")
    }
    /// `compat`.
    #[must_use]
    pub fn compat(self) -> Option<&'a Map<String, Value>> {
        get_object(self.raw, "compat")
    }
    /// `authHeader`.
    #[must_use]
    pub fn auth_header(self) -> Option<bool> {
        get_bool(self.raw, "authHeader")
    }
    /// Custom model definitions in file order.
    #[must_use]
    pub fn models(self) -> Vec<ModelDefinitionConfig<'a>> {
        self.raw
            .get("models")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_object)
            .map(|raw| ModelDefinitionConfig { raw })
            .collect()
    }
    /// `modelOverrides` in file order.
    #[must_use]
    pub fn model_overrides(self) -> Vec<(&'a str, ModelOverrideConfig<'a>)> {
        get_object(self.raw, "modelOverrides")
            .into_iter()
            .flatten()
            .filter_map(|(id, value)| {
                value
                    .as_object()
                    .map(|raw| (id.as_str(), ModelOverrideConfig { raw }))
            })
            .collect()
    }
}

/// Typed borrowed view of shared model override fields.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct ModelOverrideConfig<'a> {
    raw: &'a Map<String, Value>,
}

impl<'a> ModelOverrideConfig<'a> {
    /// The preserved raw object.
    #[must_use]
    pub const fn raw(self) -> &'a Map<String, Value> {
        self.raw
    }
    /// `name`.
    #[must_use]
    pub fn name(self) -> Option<&'a str> {
        get_str(self.raw, "name")
    }
    /// `reasoning`.
    #[must_use]
    pub fn reasoning(self) -> Option<bool> {
        get_bool(self.raw, "reasoning")
    }
    /// `thinkingLevelMap`.
    #[must_use]
    pub fn thinking_level_map(self) -> Option<ThinkingLevelMapConfig<'a>> {
        get_object(self.raw, "thinkingLevelMap").map(|raw| ThinkingLevelMapConfig { raw })
    }
    /// `input` modalities.
    #[must_use]
    pub fn input(self) -> Option<Vec<&'a str>> {
        self.raw
            .get("input")
            .and_then(Value::as_array)
            .map(|input| input.iter().filter_map(Value::as_str).collect())
    }
    /// `inputLimits`.
    #[must_use]
    pub fn input_limits(self) -> Option<InputLimitsConfig<'a>> {
        get_object(self.raw, "inputLimits").map(|raw| InputLimitsConfig { raw })
    }
    /// `cost`.
    #[must_use]
    pub fn cost(self) -> Option<CostConfig<'a>> {
        get_object(self.raw, "cost").map(|raw| CostConfig { raw })
    }
    /// `promptCache`.
    #[must_use]
    pub fn prompt_cache(self) -> Option<PromptCacheConfig> {
        get_object(self.raw, "promptCache").map(|raw| PromptCacheConfig {
            short: get_number(raw, "short"),
            long: get_number(raw, "long"),
        })
    }
    /// `contextWindow`.
    #[must_use]
    pub fn context_window(self) -> Option<f64> {
        get_number(self.raw, "contextWindow")
    }
    /// `maxTokens`.
    #[must_use]
    pub fn max_tokens(self) -> Option<f64> {
        get_number(self.raw, "maxTokens")
    }
    /// `samplingParams`.
    #[must_use]
    pub fn sampling_params(self) -> Option<&'a Map<String, Value>> {
        get_object(self.raw, "samplingParams")
    }
    /// `samplingParamsByThinkingLevel`.
    #[must_use]
    pub fn sampling_params_by_thinking_level(self) -> Option<SamplingParamsByLevelConfig<'a>> {
        get_object(self.raw, "samplingParamsByThinkingLevel")
            .map(|raw| SamplingParamsByLevelConfig { raw })
    }
    /// Request-time `headers`, unresolved.
    #[must_use]
    pub fn headers(self) -> Option<&'a Map<String, Value>> {
        get_object(self.raw, "headers")
    }
    /// `compat`.
    #[must_use]
    pub fn compat(self) -> Option<&'a Map<String, Value>> {
        get_object(self.raw, "compat")
    }
}

/// Typed borrowed view of a custom model definition.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct ModelDefinitionConfig<'a> {
    raw: &'a Map<String, Value>,
}

impl<'a> ModelDefinitionConfig<'a> {
    /// The preserved raw object.
    #[must_use]
    pub const fn raw(self) -> &'a Map<String, Value> {
        self.raw
    }
    /// `id`.
    #[must_use]
    pub fn id(self) -> Option<&'a str> {
        get_str(self.raw, "id")
    }
    /// `name`.
    #[must_use]
    pub fn name(self) -> Option<&'a str> {
        get_str(self.raw, "name")
    }
    /// `api`.
    #[must_use]
    pub fn api(self) -> Option<&'a str> {
        get_str(self.raw, "api")
    }
    /// `baseUrl`.
    #[must_use]
    pub fn base_url(self) -> Option<&'a str> {
        get_str(self.raw, "baseUrl")
    }
    /// `reasoning`.
    #[must_use]
    pub fn reasoning(self) -> Option<bool> {
        get_bool(self.raw, "reasoning")
    }
    /// `thinkingLevelMap`.
    #[must_use]
    pub fn thinking_level_map(self) -> Option<ThinkingLevelMapConfig<'a>> {
        get_object(self.raw, "thinkingLevelMap").map(|raw| ThinkingLevelMapConfig { raw })
    }
    /// `input` modalities.
    #[must_use]
    pub fn input(self) -> Option<Vec<&'a str>> {
        self.raw
            .get("input")
            .and_then(Value::as_array)
            .map(|input| input.iter().filter_map(Value::as_str).collect())
    }
    /// `inputLimits`.
    #[must_use]
    pub fn input_limits(self) -> Option<InputLimitsConfig<'a>> {
        get_object(self.raw, "inputLimits").map(|raw| InputLimitsConfig { raw })
    }
    /// `cost`.
    #[must_use]
    pub fn cost(self) -> Option<CostConfig<'a>> {
        get_object(self.raw, "cost").map(|raw| CostConfig { raw })
    }
    /// `promptCache`.
    #[must_use]
    pub fn prompt_cache(self) -> Option<PromptCacheConfig> {
        get_object(self.raw, "promptCache").map(|raw| PromptCacheConfig {
            short: get_number(raw, "short"),
            long: get_number(raw, "long"),
        })
    }
    /// `contextWindow`.
    #[must_use]
    pub fn context_window(self) -> Option<f64> {
        get_number(self.raw, "contextWindow")
    }
    /// `maxTokens`.
    #[must_use]
    pub fn max_tokens(self) -> Option<f64> {
        get_number(self.raw, "maxTokens")
    }
    /// `samplingParams`.
    #[must_use]
    pub fn sampling_params(self) -> Option<&'a Map<String, Value>> {
        get_object(self.raw, "samplingParams")
    }
    /// `samplingParamsByThinkingLevel`.
    #[must_use]
    pub fn sampling_params_by_thinking_level(self) -> Option<SamplingParamsByLevelConfig<'a>> {
        get_object(self.raw, "samplingParamsByThinkingLevel")
            .map(|raw| SamplingParamsByLevelConfig { raw })
    }
    /// Request-time `headers`, unresolved.
    #[must_use]
    pub fn headers(self) -> Option<&'a Map<String, Value>> {
        get_object(self.raw, "headers")
    }
    /// `compat`.
    #[must_use]
    pub fn compat(self) -> Option<&'a Map<String, Value>> {
        get_object(self.raw, "compat")
    }
}

/// Typed borrowed cost fields.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct CostConfig<'a> {
    raw: &'a Map<String, Value>,
}

impl CostConfig<'_> {
    /// `input`.
    #[must_use]
    pub fn input(self) -> Option<f64> {
        get_number(self.raw, "input")
    }
    /// `output`.
    #[must_use]
    pub fn output(self) -> Option<f64> {
        get_number(self.raw, "output")
    }
    /// `cacheRead`.
    #[must_use]
    pub fn cache_read(self) -> Option<f64> {
        get_number(self.raw, "cacheRead")
    }
    /// `cacheWrite`.
    #[must_use]
    pub fn cache_write(self) -> Option<f64> {
        get_number(self.raw, "cacheWrite")
    }
    /// Pricing tiers.
    #[must_use]
    pub fn tiers(self) -> Vec<CostTierConfig> {
        self.raw
            .get("tiers")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_object)
            .map(|raw| CostTierConfig {
                input_tokens_above: get_number(raw, "inputTokensAbove"),
                input: get_number(raw, "input"),
                output: get_number(raw, "output"),
                cache_read: get_number(raw, "cacheRead"),
                cache_write: get_number(raw, "cacheWrite"),
            })
            .collect()
    }
}

/// Typed borrowed prompt-cache fields.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct PromptCacheConfig {
    /// `short` lifetime in seconds.
    pub short: Option<f64>,
    /// `long` lifetime in seconds.
    pub long: Option<f64>,
}

/// Typed borrowed input-limit fields.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct InputLimitsConfig<'a> {
    raw: &'a Map<String, Value>,
}

impl<'a> InputLimitsConfig<'a> {
    /// `maxRequestBytes`.
    #[must_use]
    pub fn max_request_bytes(self) -> Option<f64> {
        get_number(self.raw, "maxRequestBytes")
    }
    /// Image input limits.
    #[must_use]
    pub fn images(self) -> Option<ImageInputLimitsConfig<'a>> {
        get_object(self.raw, "images").map(|raw| ImageInputLimitsConfig { raw })
    }
}

/// Typed borrowed image input-limit fields.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct ImageInputLimitsConfig<'a> {
    raw: &'a Map<String, Value>,
}

impl ImageInputLimitsConfig<'_> {
    /// `maxPerMessage`.
    #[must_use]
    pub fn max_per_message(self) -> Option<f64> {
        get_number(self.raw, "maxPerMessage")
    }
    /// `maxPerRequest`.
    #[must_use]
    pub fn max_per_request(self) -> Option<f64> {
        get_number(self.raw, "maxPerRequest")
    }
    /// `resize`.
    #[must_use]
    pub fn resize(self) -> Option<ImageResizeConfig> {
        get_object(self.raw, "resize").map(|raw| ImageResizeConfig {
            max_width: get_number(raw, "maxWidth"),
            max_height: get_number(raw, "maxHeight"),
            max_bytes: get_number(raw, "maxBytes"),
            jpeg_quality: get_number(raw, "jpegQuality"),
        })
    }
}

/// One typed thinking-level mapping entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ThinkingLevelValueConfig<'a> {
    /// The level is explicitly unsupported (`null`).
    Unsupported,
    /// Provider-native level value.
    Value(&'a str),
}

/// Typed borrowed thinking-level map.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct ThinkingLevelMapConfig<'a> {
    raw: &'a Map<String, Value>,
}

impl<'a> ThinkingLevelMapConfig<'a> {
    /// The mapping for one thinking level; absent and unsupported stay distinct.
    #[must_use]
    pub fn value(self, level: ModelThinkingLevel) -> Option<ThinkingLevelValueConfig<'a>> {
        let key = match level {
            ModelThinkingLevel::Off => "off",
            ModelThinkingLevel::Minimal => "minimal",
            ModelThinkingLevel::Low => "low",
            ModelThinkingLevel::Medium => "medium",
            ModelThinkingLevel::High => "high",
            ModelThinkingLevel::Xhigh => "xhigh",
            ModelThinkingLevel::Max => "max",
            _ => return None,
        };
        self.raw.get(key).map(|value| {
            value.as_str().map_or(
                ThinkingLevelValueConfig::Unsupported,
                ThinkingLevelValueConfig::Value,
            )
        })
    }
}

/// Typed borrowed sampling parameters grouped by thinking level.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct SamplingParamsByLevelConfig<'a> {
    raw: &'a Map<String, Value>,
}

impl<'a> SamplingParamsByLevelConfig<'a> {
    /// The raw parameter object for one level.
    #[must_use]
    pub fn params(self, level: ModelThinkingLevel) -> Option<&'a Map<String, Value>> {
        let key = match level {
            ModelThinkingLevel::Off => "off",
            ModelThinkingLevel::Minimal => "minimal",
            ModelThinkingLevel::Low => "low",
            ModelThinkingLevel::Medium => "medium",
            ModelThinkingLevel::High => "high",
            ModelThinkingLevel::Xhigh => "xhigh",
            ModelThinkingLevel::Max => "max",
            _ => return None,
        };
        self.raw.get(key).and_then(Value::as_object)
    }
}

/// Typed borrowed cost-tier fields.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct CostTierConfig {
    /// `inputTokensAbove`.
    pub input_tokens_above: Option<f64>,
    /// `input`.
    pub input: Option<f64>,
    /// `output`.
    pub output: Option<f64>,
    /// `cacheRead`.
    pub cache_read: Option<f64>,
    /// `cacheWrite`.
    pub cache_write: Option<f64>,
}

/// Typed borrowed image resize fields.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct ImageResizeConfig {
    /// `maxWidth`.
    pub max_width: Option<f64>,
    /// `maxHeight`.
    pub max_height: Option<f64>,
    /// `maxBytes`.
    pub max_bytes: Option<f64>,
    /// `jpegQuality`.
    pub jpeg_quality: Option<f64>,
}

fn string_token_replacement(captures: &regex::Captures<'_>) -> String {
    captures.get(0).map_or_else(String::new, |matched| {
        if matched.as_str().starts_with('"') {
            matched.as_str().to_owned()
        } else {
            String::new()
        }
    })
}

/// Strip `//` line comments and trailing commas, leaving strings untouched.
///
/// This is the two-pass upstream regex replacement, including its string
/// token alternation order.
#[must_use]
pub fn strip_json_comments(input: &str) -> String {
    let Ok(strings_or_comments) = regex::Regex::new(r#""(?:\\.|[^"\\])*"|//[^\n]*"#) else {
        return input.to_owned();
    };
    let without_comments =
        strings_or_comments.replace_all(input, |captures: &regex::Captures<'_>| {
            captures.get(0).map_or_else(String::new, |matched| {
                if matched.as_str().starts_with('"') {
                    matched.as_str().to_owned()
                } else {
                    String::new()
                }
            })
        });
    let Ok(strings_or_trailing_commas) = regex::Regex::new(r#""(?:\\.|[^"\\])*"|,(\s*[}\]])"#)
    else {
        return without_comments.into_owned();
    };
    strings_or_trailing_commas
        .replace_all(&without_comments, |captures: &regex::Captures<'_>| {
            captures.get(1).map_or_else(
                || string_token_replacement(captures),
                |tail| tail.as_str().to_owned(),
            )
        })
        .into_owned()
}

fn format_validation_path(error: &ValidationError) -> String {
    // A header name is as private as its value, including on schema failure.
    let mut path = error.path.clone();
    if let Some((headers, _)) = path.rsplit_once('/')
        && headers.ends_with("/headers")
    {
        path.truncate(headers.len());
    }
    if error.keyword == "required"
        && let Some(first) = error
            .params
            .get("requiredProperties")
            .and_then(Value::as_array)
            .and_then(|missing| missing.first())
            .and_then(Value::as_str)
    {
        let encoded = first.replace('~', "~0").replace('/', "~1");
        if path.ends_with(&format!("/{encoded}")) {
            path.truncate(path.len() - encoded.len() - 1);
        }
        let base = path.trim_start_matches('/').replace('/', ".");
        return if base.is_empty() {
            first.to_owned()
        } else {
            format!("{base}.{first}")
        };
    }
    let path = path.trim_start_matches('/').replace('/', ".");
    if path.is_empty() {
        String::from("root")
    } else {
        path
    }
}

fn js_value_text(value: Option<&Value>) -> String {
    value.and_then(Value::as_f64).map_or_else(
        || value.map_or_else(String::new, ToString::to_string),
        js_number_to_string,
    )
}

fn typebox_message(error: &ValidationError) -> String {
    let params = &error.params;
    match error.keyword.as_str() {
        "additionalProperties" => String::from("must not have additional properties"),
        "anyOf" => String::from("must match a schema in anyOf"),
        "const" => String::from("must be equal to constant"),
        "enum" => String::from("must be equal to one of the allowed values"),
        "exclusiveMaximum" | "exclusiveMinimum" | "maximum" | "minimum" => format!(
            "must be {} {}",
            params
                .get("comparison")
                .and_then(Value::as_str)
                .unwrap_or_default(),
            js_value_text(params.get("limit"))
        ),
        "format" => format!(
            "must match format \"{}\"",
            params
                .get("format")
                .and_then(Value::as_str)
                .unwrap_or_default()
        ),
        "maxItems" => format!(
            "must not have more than {} items",
            js_value_text(params.get("limit"))
        ),
        "maxLength" => format!(
            "must not have more than {} characters",
            js_value_text(params.get("limit"))
        ),
        "maxProperties" => format!(
            "must not have more than {} properties",
            js_value_text(params.get("limit"))
        ),
        "minItems" => format!(
            "must not have fewer than {} items",
            js_value_text(params.get("limit"))
        ),
        "minLength" => format!(
            "must not have fewer than {} characters",
            js_value_text(params.get("limit"))
        ),
        "minProperties" => format!(
            "must not have fewer than {} properties",
            js_value_text(params.get("limit"))
        ),
        "multipleOf" => format!(
            "must be multiple of {}",
            js_value_text(params.get("multipleOf"))
        ),
        "pattern" => format!(
            "must match pattern \"{}\"",
            params
                .get("pattern")
                .and_then(Value::as_str)
                .unwrap_or_default()
        ),
        "required" => {
            let missing = params
                .get("requiredProperties")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(", ");
            format!("must have required properties {missing}")
        }
        "type" => match params.get("type") {
            Some(Value::String(kind)) => format!("must be {kind}"),
            Some(Value::Array(kinds)) => format!(
                "must be either {}",
                kinds
                    .iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(" or ")
            ),
            _ => String::from("must be valid"),
        },
        _ => error.message.clone(),
    }
}

/// A provider catalog composition failure.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
#[non_exhaustive]
pub struct ComposeError {
    provider_id: String,
    message: String,
}

impl ComposeError {
    fn new(provider_id: &str, message: impl Into<String>) -> Self {
        Self {
            provider_id: provider_id.to_owned(),
            message: message.into(),
        }
    }

    /// The text shown at registry level: `Provider "<id>": <message>`.
    #[must_use]
    pub fn registry_message(&self) -> String {
        format!("Provider \"{}\": {}", self.provider_id, self.message)
    }

    /// The inner upstream compose message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

fn object_entries(value: Option<&Value>) -> impl Iterator<Item = (&String, &Value)> {
    value
        .and_then(Value::as_object)
        .into_iter()
        .flat_map(Map::iter)
}

fn merge_object(base: Option<&Value>, overlay: Option<&Value>) -> Option<Value> {
    if overlay.is_none_or(Value::is_null) {
        return base.cloned();
    }
    let mut merged = base.and_then(Value::as_object).cloned().unwrap_or_default();
    for (key, value) in object_entries(overlay) {
        merged.insert(key.clone(), value.clone());
    }
    Some(Value::Object(merged))
}

fn merge_compat(base: Option<&Value>, overlay: Option<&Value>) -> Option<Value> {
    let mut merged = merge_object(base, overlay)?;
    for key in [
        "openRouterRouting",
        "vercelGatewayRouting",
        "chatTemplateKwargs",
        "chatTemplateArgs",
    ] {
        let base_value = base.and_then(Value::as_object).and_then(|m| m.get(key));
        let overlay_value = overlay.and_then(Value::as_object).and_then(|m| m.get(key));
        if (base_value.is_some_and(Value::is_object) || overlay_value.is_some_and(Value::is_object))
            && let (Some(nested), Value::Object(merged)) =
                (merge_object(base_value, overlay_value), &mut merged)
        {
            merged.insert(key.to_owned(), nested);
        }
    }
    Some(merged)
}

fn merge_input_limits(base: Option<&Value>, overlay: Option<&Value>) -> Option<Value> {
    let mut merged = merge_object(base, overlay)?;
    let base_images = base
        .and_then(Value::as_object)
        .and_then(|m| m.get("images"));
    let overlay_images = overlay
        .and_then(Value::as_object)
        .and_then(|m| m.get("images"));
    let images = if overlay_images.is_some_and(Value::is_object) {
        let mut images = merge_object(base_images, overlay_images);
        let base_resize = base_images
            .and_then(Value::as_object)
            .and_then(|m| m.get("resize"));
        let overlay_resize = overlay_images
            .and_then(Value::as_object)
            .and_then(|m| m.get("resize"));
        let resize = if overlay_resize.is_some_and(Value::is_object) {
            merge_object(base_resize, overlay_resize)
        } else {
            base_resize.cloned()
        };
        if let (Some(Value::Object(images)), Some(resize)) = (&mut images, resize) {
            images.insert(String::from("resize"), resize);
        }
        images
    } else {
        base_images.cloned()
    };
    if let (Value::Object(merged), Some(images)) = (&mut merged, images) {
        merged.insert(String::from("images"), images);
    }
    Some(merged)
}

fn merge_sampling_by_level(base: Option<&Value>, overlay: Option<&Value>) -> Option<Value> {
    let mut merged = merge_object(base, overlay)?;
    for level in ["off", "minimal", "low", "medium", "high", "xhigh", "max"] {
        let base_params = base.and_then(Value::as_object).and_then(|m| m.get(level));
        let overlay_params = overlay
            .and_then(Value::as_object)
            .and_then(|m| m.get(level));
        if overlay_params.is_some_and(Value::is_object)
            && let (Some(params), Value::Object(merged)) =
                (merge_object(base_params, overlay_params), &mut merged)
        {
            merged.insert(level.to_owned(), params);
        }
    }
    Some(merged)
}

fn set_if_present(object: &mut Map<String, Value>, key: &str, overlay: &Map<String, Value>) {
    if let Some(value) = overlay.get(key) {
        object.insert(key.to_owned(), value.clone());
    }
}

pub(crate) fn apply_model_override(model: &Value, overlay: &Value) -> Value {
    let Some(mut result) = model.as_object().cloned() else {
        return model.clone();
    };
    let Some(overlay) = overlay.as_object() else {
        return model.clone();
    };
    for key in ["name", "reasoning", "input", "contextWindow", "maxTokens"] {
        set_if_present(&mut result, key, overlay);
    }
    if let Some(merged) = merge_object(
        result.get("thinkingLevelMap"),
        overlay.get("thinkingLevelMap"),
    ) {
        result.insert(String::from("thinkingLevelMap"), merged);
    }
    if let Some(merged) = merge_input_limits(result.get("inputLimits"), overlay.get("inputLimits"))
    {
        result.insert(String::from("inputLimits"), merged);
    }
    if let Some(cost_overlay) = overlay.get("cost").and_then(Value::as_object) {
        let mut cost = result
            .get("cost")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        for key in [
            "input",
            "output",
            "cacheRead",
            "cacheWrite",
            "imageOutput",
            "tiers",
        ] {
            set_if_present(&mut cost, key, cost_overlay);
        }
        result.insert(String::from("cost"), Value::Object(cost));
    }
    if let Some(merged) = merge_object(result.get("promptCache"), overlay.get("promptCache")) {
        result.insert(String::from("promptCache"), merged);
    }
    if let Some(merged) = merge_object(result.get("samplingParams"), overlay.get("samplingParams"))
    {
        result.insert(String::from("samplingParams"), merged);
    }
    if let Some(merged) = merge_sampling_by_level(
        result.get("samplingParamsByThinkingLevel"),
        overlay.get("samplingParamsByThinkingLevel"),
    ) {
        result.insert(String::from("samplingParamsByThinkingLevel"), merged);
    }
    if let Some(merged) = merge_compat(result.get("compat"), overlay.get("compat")) {
        result.insert(String::from("compat"), merged);
    }
    Value::Object(result)
}

fn is_chat_json(model: &Value) -> bool {
    model
        .get("type")
        .and_then(Value::as_str)
        .is_none_or(|kind| kind == "chat")
}

fn find_model_defaults<'a>(
    models: &'a [Value],
    model_id: &str,
    api: Option<&str>,
) -> Option<&'a Value> {
    let chat = |model: &&Value| is_chat_json(model);
    models
        .iter()
        .filter(chat)
        .find(|model| model.get("id").and_then(Value::as_str) == Some(model_id))
        .or_else(|| {
            api.and_then(|api| {
                models
                    .iter()
                    .filter(chat)
                    .find(|model| model.get("api").and_then(Value::as_str) == Some(api))
            })
        })
        .or_else(|| {
            models.iter().filter(chat).find(|model| {
                model.get("api").and_then(Value::as_str) == Some("openai-completions")
            })
        })
        .or_else(|| models.iter().find(|model| is_chat_json(model)))
}

fn insert_optional(target: &mut Map<String, Value>, key: &str, value: Option<Value>) {
    if let Some(value) = value {
        target.insert(key.to_owned(), value);
    }
}

fn model_from_json(
    provider_id: &str,
    definition: &Value,
    provider: &Map<String, Value>,
    defaults: Option<&Value>,
) -> Result<Value, ComposeError> {
    let Some(definition) = definition.as_object() else {
        return Err(ComposeError::new(provider_id, "invalid model definition"));
    };
    let id = get_str(definition, "id").unwrap_or_default();
    let api = get_str(definition, "api")
        .or_else(|| get_str(provider, "api"))
        .or_else(|| defaults.and_then(|m| get_str(m.as_object()?, "api")));
    let Some(api) = api.filter(|api| !api.is_empty()) else {
        return Err(ComposeError::new(
            provider_id,
            format!(
                "Provider {provider_id}, model {id}: no \"api\" specified. Set at provider or model level."
            ),
        ));
    };
    let base_url = get_str(definition, "baseUrl")
        .or_else(|| get_str(provider, "baseUrl"))
        .or_else(|| defaults.and_then(|m| get_str(m.as_object()?, "baseUrl")));
    if base_url.is_none_or(str::is_empty) {
        return Err(ComposeError::new(
            provider_id,
            format!("Provider {provider_id}: \"baseUrl\" is required when defining custom models."),
        ));
    }
    if get_number(definition, "contextWindow").is_some_and(|n| n <= 0.0) {
        return Err(ComposeError::new(
            provider_id,
            format!("Provider {provider_id}, model {id}: invalid contextWindow"),
        ));
    }
    if get_number(definition, "maxTokens").is_some_and(|n| n <= 0.0) {
        return Err(ComposeError::new(
            provider_id,
            format!("Provider {provider_id}, model {id}: invalid maxTokens"),
        ));
    }
    let mut model = Map::new();
    model.insert(String::from("id"), Value::from(id));
    model.insert(
        String::from("name"),
        Value::from(get_str(definition, "name").unwrap_or(id)),
    );
    model.insert(String::from("api"), Value::from(api));
    model.insert(String::from("provider"), Value::from(provider_id));
    model.insert(
        String::from("baseUrl"),
        Value::from(base_url.unwrap_or_default()),
    );
    model.insert(
        String::from("reasoning"),
        Value::from(get_bool(definition, "reasoning").unwrap_or(false)),
    );
    insert_optional(
        &mut model,
        "thinkingLevelMap",
        definition.get("thinkingLevelMap").cloned(),
    );
    model.insert(
        String::from("input"),
        definition
            .get("input")
            .cloned()
            .unwrap_or_else(|| Value::Array(vec![Value::from("text")])),
    );
    insert_optional(
        &mut model,
        "inputLimits",
        definition.get("inputLimits").cloned(),
    );
    model.insert(
        String::from("cost"),
        definition.get("cost").cloned().unwrap_or_else(
            || serde_json::json!({"input": 0.0, "output": 0.0, "cacheRead": 0.0, "cacheWrite": 0.0}),
        ),
    );
    insert_optional(
        &mut model,
        "promptCache",
        definition.get("promptCache").cloned(),
    );
    model.insert(
        String::from("contextWindow"),
        definition
            .get("contextWindow")
            .cloned()
            .unwrap_or_else(|| Value::from(128_000)),
    );
    model.insert(
        String::from("maxTokens"),
        definition
            .get("maxTokens")
            .cloned()
            .unwrap_or_else(|| Value::from(16_384)),
    );
    insert_optional(
        &mut model,
        "samplingParams",
        definition.get("samplingParams").cloned(),
    );
    insert_optional(
        &mut model,
        "samplingParamsByThinkingLevel",
        definition.get("samplingParamsByThinkingLevel").cloned(),
    );
    insert_optional(
        &mut model,
        "compat",
        merge_compat(provider.get("compat"), definition.get("compat")),
    );
    Ok(Value::Object(model))
}

fn compose_internal_error(provider_id: &str, error: impl fmt::Display) -> ComposeError {
    ComposeError::new(provider_id, format!("failed to compose models: {error}"))
}

/// Applies the models.json and modelOverrides layers to a base provider catalog.
///
/// Headers in models.json are request-time configuration and are not copied
/// onto the returned catalog models.
///
/// # Errors
///
/// Returns upstream's structural composition errors. The base models and a
/// schema-valid configuration compose successfully.
pub fn compose_models(
    provider_id: &str,
    base: &[AnyModel],
    config: Option<&ProviderConfig<'_>>,
) -> Result<Vec<AnyModel>, ComposeError> {
    let mut models = Vec::with_capacity(base.len());
    for model in base {
        models.push(
            serde_json::to_value(model)
                .map_err(|error| compose_internal_error(provider_id, error))?,
        );
    }
    let Some(config) = config else {
        return models
            .into_iter()
            .map(|model| {
                serde_json::from_value(model)
                    .map_err(|error| compose_internal_error(provider_id, error))
            })
            .collect();
    };
    let raw = config.raw();
    if config.oauth().is_some_and(|oauth| !oauth.is_empty())
        && config.base_url().is_none_or(str::is_empty)
    {
        return Err(ComposeError::new(
            provider_id,
            format!("Provider {provider_id}: \"baseUrl\" is required when \"oauth\" is set."),
        ));
    }
    let has_models = raw
        .get("models")
        .and_then(Value::as_array)
        .is_some_and(|entries| !entries.is_empty());
    let has_overrides = get_object(raw, "modelOverrides").is_some_and(|m| !m.is_empty());
    let has_text = |key: &str| get_str(raw, key).is_some_and(|value| !value.is_empty());
    if !has_models
        && !has_text("baseUrl")
        && get_object(raw, "headers").is_none()
        && get_object(raw, "compat").is_none()
        && !has_overrides
        && !has_text("apiKey")
        && !has_text("oauth")
        && raw.get("authHeader").is_none()
    {
        return Err(ComposeError::new(
            provider_id,
            format!(
                "Provider {provider_id}: must specify \"baseUrl\", \"headers\", \"compat\", \"modelOverrides\", or \"models\"."
            ),
        ));
    }

    for model in &mut models {
        let Some(object) = model.as_object().cloned() else {
            continue;
        };
        let mut result = object.clone();
        let base_url = if config.oauth() == Some("radius") {
            object.get("baseUrl").cloned()
        } else {
            config
                .base_url()
                .map(Value::from)
                .or_else(|| object.get("baseUrl").cloned())
        };
        if let Some(base_url) = base_url {
            result.insert(String::from("baseUrl"), base_url);
        }
        if is_chat_json(model) {
            if let Some(compat) = merge_compat(object.get("compat"), raw.get("compat")) {
                result.insert(String::from("compat"), compat);
            }
        } else if model.get("type").and_then(Value::as_str) == Some("classifier")
            && let Some(compat) = merge_object(object.get("compat"), raw.get("compat"))
        {
            result.insert(String::from("compat"), compat);
        }
        *model = Value::Object(result);
    }

    if let Some(definitions) = raw.get("models").and_then(Value::as_array) {
        for definition in definitions {
            let id = definition
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let existing = models.iter().position(|model| {
                is_chat_json(model) && model.get("id").and_then(Value::as_str) == Some(id.as_str())
            });
            let api = definition
                .get("api")
                .and_then(Value::as_str)
                .or_else(|| get_str(raw, "api"));
            let defaults = find_model_defaults(&models, &id, api).cloned();
            let model = model_from_json(provider_id, definition, raw, defaults.as_ref())?;
            if let Some(slot) = existing.and_then(|index| models.get_mut(index)) {
                *slot = model;
            } else {
                models.push(model);
            }
        }
    }

    if let Some(overrides) = get_object(raw, "modelOverrides") {
        for model in &mut models {
            if !is_chat_json(model) {
                continue;
            }
            if let Some(overlay) = model
                .get("id")
                .and_then(Value::as_str)
                .and_then(|id| overrides.get(id))
            {
                *model = apply_model_override(model, overlay);
            }
        }
    }

    models
        .into_iter()
        .map(|model| {
            serde_json::from_value(model)
                .map_err(|error| compose_internal_error(provider_id, error))
        })
        .collect()
}

#[cfg(test)]
#[expect(clippy::panic, reason = "test assertions fail by panicking")]
#[allow(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::shadow_unrelated,
    clippy::needless_pass_by_value,
    reason = "tests index fixed JSON fixtures and unwrap infallible test serialization"
)]
mod tests {
    use serde_json::json;

    use super::*;

    fn chat_model(id: &str) -> AnyModel {
        serde_json::from_value(json!({
            "id": id,
            "name": id,
            "api": "openai-completions",
            "provider": "test",
            "baseUrl": "https://base.example.test",
            "reasoning": false,
            "input": ["text"],
            "cost": {"input": 1, "output": 2, "cacheRead": 3, "cacheWrite": 4},
            "contextWindow": 1000,
            "maxTokens": 100,
            "compat": {
                "openRouterRouting": {"order": ["base"], "fallback": true},
                "topLevel": "base"
            }
        }))
        .unwrap_or_else(|error| panic!("model: {error}"))
    }

    fn config(value: &Value) -> ModelsConfig {
        let load = ModelsConfig::parse(
            &ovo_ai::json::to_string(value).unwrap_or_default(),
            Path::new("models.json"),
        );
        assert!(
            load.error.is_none(),
            "{}",
            load.error.unwrap_or_else(|| panic!())
        );
        load.config
    }

    proptest::proptest! {
        #[test]
        fn models_debug_keeps_configuration_private(seed in proptest::prelude::any::<u64>()) {
            let marker = format!("OvoPrivate{seed}");
            let document = json!({"providers":{"test":{
                "apiKey":format!("!printf {marker}"),
                "headers":{"Authorization":format!("Bearer {marker}")},
                "models":[{"id":"custom", "headers":{"X-Model":marker}}],
                "modelOverrides":{"base":{"headers":{"X-Override":marker}}}
            }}});
            let load = ModelsConfig::parse(&document.to_string(), Path::new("models.json"));
            assert!(load.error.is_none());
            let provider = load.config.provider("test").expect("provider");
            let views: [(&str, &dyn fmt::Debug); 5] = [
                ("load", &load),
                ("config", &load.config),
                ("provider", &provider),
                ("model", &provider.models()[0]),
                ("override", &provider.model_overrides()[0].1),
            ];
            let leaks: Vec<_> = views.into_iter()
                .filter(|(_, view)| format!("{view:?} {view:#?}").contains(&marker))
                .map(|(name, _)| name)
                .collect();
            proptest::prop_assert!(leaks.is_empty(), "exposed by {:?}", leaks);
        }
    }

    #[test]
    fn invalid_header_diagnostic_keeps_name_private() {
        let marker = format!("OvoHeader{}", std::process::id());
        let document = json!({"providers":{"test":{"headers":{(&marker):false}}}});
        let load = ModelsConfig::parse(&document.to_string(), Path::new("models.json"));
        let error = load.error.as_ref().expect("invalid header");
        assert!(!format!("{load:?} {error}").contains(&marker));
        assert!(error.to_string().contains("headers: must be string"));
    }

    #[test]
    fn strip_json_comments_leaves_string_literals_untouched() {
        assert_eq!(
            strip_json_comments(
                "{\n\"a\": \"a // b\", // gone\n\"b\": \"x,]\",\n\"c\": [1,2,],\n}\n"
            ),
            "{\n\"a\": \"a // b\", \n\"b\": \"x,]\",\n\"c\": [1,2]\n}\n"
        );
    }

    #[test]
    fn parse_reports_typebox_style_schema_errors() {
        let load = ModelsConfig::parse(
            r#"{"providers":{"bad":{"baseUrl":""}}}"#,
            Path::new("/tmp/models.json"),
        );
        let error = load.error.unwrap_or_else(|| panic!("schema error"));
        let text = error.to_string();
        assert!(
            text.starts_with("Invalid models.json schema:\n  - "),
            "{text}"
        );
        assert!(text.ends_with("\n\nFile: /tmp/models.json"), "{text}");
        assert!(
            text.contains("must not have fewer than 1 characters"),
            "{text}"
        );
    }

    #[test]
    fn composes_custom_models_with_upstream_defaults() {
        let config = config(&json!({
            "providers": {"test": {
                "baseUrl": "https://configured.example.test",
                "api": "openai-completions",
                "models": [{"id": "custom"}]
            }}
        }));
        let provider = config
            .provider("test")
            .unwrap_or_else(|| panic!("provider"));
        let models = compose_models("test", &[], Some(&provider))
            .unwrap_or_else(|error| panic!("compose: {error}"));
        assert_eq!(models.len(), 1);
        let value =
            serde_json::to_value(&models[0]).unwrap_or_else(|error| panic!("json: {error}"));
        assert_eq!(value["name"], "custom");
        assert_eq!(value["reasoning"], false);
        assert_eq!(value["input"], json!(["text"]));
        assert_eq!(
            value["cost"],
            json!({"input": 0.0, "output": 0.0, "cacheRead": 0.0, "cacheWrite": 0.0})
        );
        assert_eq!(value["contextWindow"], 128_000);
        assert_eq!(value["maxTokens"], 16_384);
        assert!(value.get("headers").is_none());
    }

    #[test]
    fn composes_provider_and_override_layers() {
        let config = config(&json!({
            "providers": {"test": {
                "baseUrl": "https://configured.example.test",
                "compat": {"openRouterRouting": {"order": ["provider"], "allow": true}},
                "modelOverrides": {"base-model": {
                    "name": "renamed",
                    "compat": {"openRouterRouting": {"order": ["override"]}}
                }}
            }}
        }));
        let provider = config
            .provider("test")
            .unwrap_or_else(|| panic!("provider"));
        let models = compose_models("test", &[chat_model("base-model")], Some(&provider))
            .unwrap_or_else(|error| panic!("compose: {error}"));
        let value =
            serde_json::to_value(&models[0]).unwrap_or_else(|error| panic!("json: {error}"));
        assert_eq!(value["baseUrl"], "https://configured.example.test");
        assert_eq!(value["name"], "renamed");
        assert_eq!(
            value["compat"]["openRouterRouting"],
            json!({"order": ["override"], "fallback": true, "allow": true})
        );
        assert_eq!(value["compat"]["topLevel"], "base");
    }

    #[test]
    fn compose_errors_match_upstream_text() {
        let config = config(&json!({
            "providers": {"test": {"baseUrl": "https://x", "models": [{"id": "custom"}]}}
        }));
        let provider = config
            .provider("test")
            .unwrap_or_else(|| panic!("provider"));
        let Err(error) = compose_models("test", &[], Some(&provider)) else {
            panic!("compose must fail");
        };
        assert_eq!(
            error.to_string(),
            "Provider test, model custom: no \"api\" specified. Set at provider or model level."
        );
        assert_eq!(
            error.registry_message(),
            "Provider \"test\": Provider test, model custom: no \"api\" specified. Set at provider or model level."
        );
    }
}
