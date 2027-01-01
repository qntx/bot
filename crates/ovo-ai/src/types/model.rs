// Ported from earendil-works/pi packages/ai/src/models-store.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/providers/model-schema.ts (MIT).
// Ported from earendil-works/pi packages/ai/src/types.ts (MIT).
//! Catalog model types from `providers/model-schema.ts` and `types.ts`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::api::{Api, ClassifierApi, ImageApi, ProviderId};

/// Pi thinking level (`THINKING_LEVELS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ThinkingLevel {
    /// Minimal thinking.
    #[serde(rename = "minimal")]
    Minimal,
    /// Low thinking.
    #[serde(rename = "low")]
    Low,
    /// Medium thinking.
    #[serde(rename = "medium")]
    Medium,
    /// High thinking.
    #[serde(rename = "high")]
    High,
    /// Extra-high thinking.
    #[serde(rename = "xhigh")]
    Xhigh,
    /// Maximum thinking.
    #[serde(rename = "max")]
    Max,
}

/// Thinking level including `"off"` (`MODEL_THINKING_LEVELS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[non_exhaustive]
pub enum ModelThinkingLevel {
    /// Thinking disabled.
    #[serde(rename = "off")]
    Off,
    /// Minimal thinking.
    #[serde(rename = "minimal")]
    Minimal,
    /// Low thinking.
    #[serde(rename = "low")]
    Low,
    /// Medium thinking.
    #[serde(rename = "medium")]
    Medium,
    /// High thinking.
    #[serde(rename = "high")]
    High,
    /// Extra-high thinking.
    #[serde(rename = "xhigh")]
    Xhigh,
    /// Maximum thinking.
    #[serde(rename = "max")]
    Max,
}

impl ThinkingLevel {
    /// The wire name (`"minimal"` … `"max"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }
}

impl From<ThinkingLevel> for ModelThinkingLevel {
    fn from(level: ThinkingLevel) -> Self {
        match level {
            ThinkingLevel::Minimal => Self::Minimal,
            ThinkingLevel::Low => Self::Low,
            ThinkingLevel::Medium => Self::Medium,
            ThinkingLevel::High => Self::High,
            ThinkingLevel::Xhigh => Self::Xhigh,
            ThinkingLevel::Max => Self::Max,
        }
    }
}

impl ModelThinkingLevel {
    /// The wire name (`"off"` … `"max"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }

    /// Parses the wire name (`"off"` … `"max"`).
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "off" => Some(Self::Off),
            "minimal" => Some(Self::Minimal),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" => Some(Self::Xhigh),
            "max" => Some(Self::Max),
            _ => None,
        }
    }

    /// The level without `off`; `None` for [`ModelThinkingLevel::Off`].
    #[must_use]
    pub const fn thinking(self) -> Option<ThinkingLevel> {
        match self {
            Self::Off => None,
            Self::Minimal => Some(ThinkingLevel::Minimal),
            Self::Low => Some(ThinkingLevel::Low),
            Self::Medium => Some(ThinkingLevel::Medium),
            Self::High => Some(ThinkingLevel::High),
            Self::Xhigh => Some(ThinkingLevel::Xhigh),
            Self::Max => Some(ThinkingLevel::Max),
        }
    }
}

/// Provider value for a thinking level; `null` marks it unsupported.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(untagged)]
#[non_exhaustive]
pub enum ThinkingLevelMapValue {
    /// Provider-native level string.
    Value(String),
    /// Level unsupported (`null`).
    Unsupported,
}

/// Maps pi thinking levels to provider/model-specific values.
///
/// Each key is tri-state: absent means the provider default, `null` marks the
/// level unsupported, a string is the provider-native value.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
pub struct ThinkingLevelMap {
    /// Mapping for the `off` level.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    #[cfg_attr(feature = "specta", specta(type = Option<ThinkingLevelMapValue>))]
    pub off: Option<ThinkingLevelMapValue>,
    /// Mapping for the `minimal` level.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    #[cfg_attr(feature = "specta", specta(type = Option<ThinkingLevelMapValue>))]
    pub minimal: Option<ThinkingLevelMapValue>,
    /// Mapping for the `low` level.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    #[cfg_attr(feature = "specta", specta(type = Option<ThinkingLevelMapValue>))]
    pub low: Option<ThinkingLevelMapValue>,
    /// Mapping for the `medium` level.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    #[cfg_attr(feature = "specta", specta(type = Option<ThinkingLevelMapValue>))]
    pub medium: Option<ThinkingLevelMapValue>,
    /// Mapping for the `high` level.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    #[cfg_attr(feature = "specta", specta(type = Option<ThinkingLevelMapValue>))]
    pub high: Option<ThinkingLevelMapValue>,
    /// Mapping for the `xhigh` level.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    #[cfg_attr(feature = "specta", specta(type = Option<ThinkingLevelMapValue>))]
    pub xhigh: Option<ThinkingLevelMapValue>,
    /// Mapping for the `max` level.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    #[cfg_attr(feature = "specta", specta(type = Option<ThinkingLevelMapValue>))]
    pub max: Option<ThinkingLevelMapValue>,
}

impl ThinkingLevelMap {
    /// The mapped value for an extended thinking level.
    #[must_use]
    pub fn value_for(&self, level: &str) -> Option<&ThinkingLevelMapValue> {
        match level {
            "off" => self.off.as_ref(),
            "minimal" => self.minimal.as_ref(),
            "low" => self.low.as_ref(),
            "medium" => self.medium.as_ref(),
            "high" => self.high.as_ref(),
            "xhigh" => self.xhigh.as_ref(),
            "max" => self.max.as_ref(),
            _ => None,
        }
    }
}

/// Deserialize `T` then wrap in `Some`, so `Option<T>` fields can
/// distinguish an absent key (the `default` gives `None`) from an explicit
/// `null` (`Some(T)` where `T` decodes `null`).
fn deserialize_some<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

/// Input modality of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[non_exhaustive]
pub enum ModelInputModality {
    /// Text input.
    #[serde(rename = "text")]
    Text,
    /// Image input.
    #[serde(rename = "image")]
    Image,
}

/// Prompt cache retention preference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum CacheRetention {
    /// No caching.
    #[serde(rename = "none")]
    None,
    /// Short-lived cache entries.
    #[serde(rename = "short")]
    Short,
    /// Long-lived cache entries.
    #[serde(rename = "long")]
    Long,
}

/// Cost in USD per million tokens.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCostRates {
    /// Input cost.
    pub input: f64,
    /// Output cost.
    pub output: f64,
    /// Cache-read cost.
    pub cache_read: f64,
    /// Cache-write cost.
    pub cache_write: f64,
}

/// A request-wide pricing tier; the highest matching threshold applies.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "camelCase")]
pub struct ModelCostTier {
    /// Applies when total request input exceeds this token count.
    pub input_tokens_above: f64,
    /// Input cost in this tier.
    pub input: f64,
    /// Output cost in this tier.
    pub output: f64,
    /// Cache-read cost in this tier.
    pub cache_read: f64,
    /// Cache-write cost in this tier.
    pub cache_write: f64,
}

/// Catalog cost of a model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "camelCase")]
pub struct ModelCost {
    /// Input cost.
    pub input: f64,
    /// Output cost.
    pub output: f64,
    /// Cache-read cost.
    pub cache_read: f64,
    /// Cache-write cost.
    pub cache_write: f64,
    /// Image output cost per million tokens for models that generate
    /// images; output tokens the provider reports as image tokens are
    /// priced at this rate instead of `output`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_output: Option<f64>,
    /// Request-wide pricing tiers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tiers: Option<Vec<ModelCostTier>>,
    /// Unknown cost fields preserved verbatim (the upstream schema is open).
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Prompt cache lifetimes in seconds per retention tier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
pub struct ModelPromptCache {
    /// Lifetime of short-retention entries.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub short: Option<f64>,
    /// Lifetime of long-retention entries.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub long: Option<f64>,
}

/// Cache-safe image resize profile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "camelCase")]
pub struct ModelImageResizeOptions {
    /// Maximum image width in pixels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_width: Option<u64>,
    /// Maximum image height in pixels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_height: Option<u64>,
    /// Maximum base64-encoded payload size in bytes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_bytes: Option<u64>,
    /// JPEG re-encode quality, 1–100.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jpeg_quality: Option<u64>,
}

/// Image input limits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "camelCase")]
pub struct ModelImageInputLimits {
    /// Cache-safe resize profile applied before a new image enters history.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resize: Option<ModelImageResizeOptions>,
    /// Maximum images accepted in one provider message.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_per_message: Option<u64>,
    /// Maximum images accepted across one provider request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_per_request: Option<u64>,
}

/// Provider input limits and cache-safe preprocessing metadata.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "camelCase")]
pub struct ModelInputLimits {
    /// Maximum serialized provider request size in bytes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_request_bytes: Option<u64>,
    /// Image-specific limits.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub images: Option<ModelImageInputLimits>,
}

/// The literal `"chat"` type tag (present or absent).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[non_exhaustive]
pub enum ChatType {
    /// Chat model.
    #[serde(rename = "chat")]
    Chat,
}

/// Chat model: usable with `stream()` and friends. `type` is optional —
/// absent means chat.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "camelCase")]
pub struct Model {
    /// Model identifier.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Chat API family.
    pub api: Api,
    /// Provider offering the model.
    pub provider: ProviderId,
    /// API endpoint base URL.
    pub base_url: String,
    /// Accepted input modalities.
    pub input: Vec<ModelInputModality>,
    /// Provider input limits and cache-safe preprocessing metadata.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_limits: Option<ModelInputLimits>,
    /// Catalog cost.
    pub cost: ModelCost,
    /// Extra HTTP headers the provider requires.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub headers: Option<Map<String, Value>>,
    /// Place among similar matches in model lists and fuzzy model
    /// lookups. Lower sorts first; unset is 0. One scale across all
    /// providers: lookups compare it between models of different providers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rank: Option<f64>,
    /// Short note that model lists show next to the model in search, such
    /// as "preset" or "hf cache".
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Model type tag; absent means chat.
    #[serde(skip_serializing_if = "Option::is_none", rename = "type")]
    pub kind: Option<ChatType>,
    /// Whether the model supports thinking.
    pub reasoning: bool,
    /// Maps pi thinking levels to provider/model-specific values.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_level_map: Option<ThinkingLevelMap>,
    /// Prompt cache lifetimes per retention tier.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache: Option<ModelPromptCache>,
    /// Context window in tokens.
    pub context_window: u64,
    /// Maximum output tokens.
    pub max_tokens: u64,
    /// Default sampling parameters for this model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampling_params: Option<Map<String, Value>>,
    /// Sampling parameter overrides selected by the pi thinking level.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampling_params_by_thinking_level: Option<Map<String, Value>>,
    /// Compatibility overrides; shape depends on `api`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compat: Option<Map<String, Value>>,
    /// Unknown catalog fields preserved verbatim.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// The literal `"image"` type tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ImageModelType {
    /// Image model.
    #[serde(rename = "image")]
    Image,
}

/// Output modality of an image model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ImageModelOutput {
    /// Text output.
    #[serde(rename = "text")]
    Text,
    /// Image output.
    #[serde(rename = "image")]
    Image,
}

/// Image-generation model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageModel {
    /// Model identifier.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Image API family.
    pub api: ImageApi,
    /// Provider offering the model.
    pub provider: ProviderId,
    /// API endpoint base URL.
    pub base_url: String,
    /// Accepted input modalities.
    pub input: Vec<ModelInputModality>,
    /// Provider input limits and cache-safe preprocessing metadata.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_limits: Option<ModelInputLimits>,
    /// Catalog cost.
    pub cost: ModelCost,
    /// Extra HTTP headers the provider requires.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub headers: Option<Map<String, Value>>,
    /// Place among similar matches in model lists and fuzzy model
    /// lookups. Lower sorts first; unset is 0. One scale across all
    /// providers: lookups compare it between models of different providers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rank: Option<f64>,
    /// Short note that model lists show next to the model in search, such
    /// as "preset" or "hf cache".
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Model type tag.
    #[serde(rename = "type")]
    pub kind: ImageModelType,
    /// Output modalities; always includes `"image"`.
    pub output: Vec<ImageModelOutput>,
    /// Unknown catalog fields preserved verbatim.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// The literal `"classifier"` type tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ClassifierModelType {
    /// Classifier model.
    #[serde(rename = "classifier")]
    Classifier,
}

/// Structured classifier model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClassifierModel {
    /// Model identifier.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Classifier API family.
    pub api: ClassifierApi,
    /// Provider offering the model.
    pub provider: ProviderId,
    /// API endpoint base URL.
    pub base_url: String,
    /// Accepted input modalities.
    pub input: Vec<ModelInputModality>,
    /// Provider input limits and cache-safe preprocessing metadata.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_limits: Option<ModelInputLimits>,
    /// Catalog cost.
    pub cost: ModelCost,
    /// Extra HTTP headers the provider requires.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub headers: Option<Map<String, Value>>,
    /// Place among similar matches in model lists and fuzzy model
    /// lookups. Lower sorts first; unset is 0. One scale across all
    /// providers: lookups compare it between models of different providers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rank: Option<f64>,
    /// Short note that model lists show next to the model in search, such
    /// as "preset" or "hf cache".
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Model type tag.
    #[serde(rename = "type")]
    pub kind: ClassifierModelType,
    /// Context window in tokens.
    pub context_window: u64,
    /// Compatibility overrides for System One APIs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compat: Option<Map<String, Value>>,
    /// Unknown catalog fields preserved verbatim.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// `ModelsStoreEntry`: the persisted provider catalog entry.
///
/// `checkedAt` and `lastModified` are signed Unix milliseconds; `etag` is
/// the validator exactly as the catalog server sent it, including any
/// quotes. Absent optional fields are omitted when serialized.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelsStoreEntry {
    /// Persisted model list — elements with an unknown `type` are
    /// dropped, matching upstream `withKnownModelTypes`.
    #[serde(deserialize_with = "models_store_models")]
    pub models: Vec<AnyModel>,
    /// `checkedAt` (epoch ms).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checked_at: Option<i64>,
    /// `lastModified` (epoch ms).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_modified: Option<i64>,
    /// `etag`, verbatim.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub etag: Option<String>,
}

/// Decode `models` element by element: elements whose type this version
/// knows decode (malformed known-type elements still error); unknown
/// `type` values are dropped. As upstream `getModelType`, an absent type
/// is chat.
fn models_store_models<'de, D>(d: D) -> Result<Vec<AnyModel>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let elements = Vec::<Value>::deserialize(d)?;
    let mut models = Vec::new();
    for element in elements {
        let unknown = match element.get("type") {
            None | Some(Value::Null) => false,
            Some(Value::String(kind)) => !matches!(kind.as_str(), "chat" | "image" | "classifier"),
            Some(_) => true,
        };
        if unknown {
            continue;
        }
        models.push(serde_json::from_value(element).map_err(serde::de::Error::custom)?);
    }
    Ok(models)
}

/// Any catalog entry; `type` absent or `"chat"` means chat model.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
#[non_exhaustive]
pub enum AnyModel {
    /// Chat model (`type` absent or `"chat"`).
    Chat(Box<Model>),
    /// Image-generation model.
    Image(ImageModel),
    /// Structured classifier model.
    Classifier(ClassifierModel),
}

impl AnyModel {
    /// The model identifier shared by every variant.
    #[must_use]
    pub fn id(&self) -> &str {
        match self {
            Self::Chat(model) => model.id.as_str(),
            Self::Image(model) => model.id.as_str(),
            Self::Classifier(model) => model.id.as_str(),
        }
    }

    /// Extra HTTP headers shared by every variant.
    #[must_use]
    pub fn headers(&self) -> Option<&Map<String, Value>> {
        match self {
            Self::Chat(model) => model.headers.as_ref(),
            Self::Image(model) => model.headers.as_ref(),
            Self::Classifier(model) => model.headers.as_ref(),
        }
    }
}

impl<'de> Deserialize<'de> for AnyModel {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        match value.get("type").and_then(Value::as_str) {
            None | Some("chat") => Model::deserialize(&value)
                .map(|model| Self::Chat(Box::new(model)))
                .map_err(serde::de::Error::custom),
            Some("image") => ImageModel::deserialize(&value)
                .map(Self::Image)
                .map_err(serde::de::Error::custom),
            Some("classifier") => ClassifierModel::deserialize(&value)
                .map(Self::Classifier)
                .map_err(serde::de::Error::custom),
            Some(other) => Err(serde::de::Error::custom(format!(
                "unknown model type {other:?}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ModelThinkingLevel;

    #[test]
    fn model_thinking_level_round_trips_strings() {
        for (level, name) in [
            (ModelThinkingLevel::Off, "off"),
            (ModelThinkingLevel::Minimal, "minimal"),
            (ModelThinkingLevel::Low, "low"),
            (ModelThinkingLevel::Medium, "medium"),
            (ModelThinkingLevel::High, "high"),
            (ModelThinkingLevel::Xhigh, "xhigh"),
            (ModelThinkingLevel::Max, "max"),
        ] {
            assert_eq!(level.as_str(), name);
            assert_eq!(ModelThinkingLevel::parse(name), Some(level));
        }
        assert_eq!(ModelThinkingLevel::parse(""), None);
        assert_eq!(ModelThinkingLevel::parse("OFF"), None);
        assert_eq!(ModelThinkingLevel::parse("unknown"), None);
    }
}
