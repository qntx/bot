// Ported from earendil-works/pi packages/ai/src/providers/all.ts (MIT).
//! The built-in model catalog: the pinned pi-ai package's
//! `dist/providers/data/<provider>.json` for every registered provider,
//! embedded and parsed on first use.
//!
//! `scripts/sync-catalog.ts` copies the files and `scripts/check-catalog.ts`
//! keeps them byte-identical to the package; [`PIN`] names its version and
//! [`GENERATED_AT`] records the upstream catalog manifest timestamp.

pub mod openrouter;
#[cfg(feature = "http")]
pub mod remote;

use std::collections::HashMap;
use std::sync::LazyLock;

pub use openrouter::openrouter_cost;
#[cfg(feature = "http")]
pub use openrouter::{personalize_openrouter_catalog, with_personalized_catalog};
#[cfg(feature = "http")]
pub use remote::{
    DEFAULT_CATALOG_BASE_URL, REMOTE_CATALOG_REFRESH_INTERVAL_MS, RemoteCatalogOptions,
    with_remote_catalog,
};
use serde_json::{Map, Value};

use crate::json::array_index;
use crate::models_error::{ModelsError, ModelsErrorCode};
use crate::provider::{ModelType, model_type};
use crate::text::{ParsedJsIsoDate, parse_js_iso_date};
use crate::types::model::AnyModel;

/// The `@earendil-works/pi-ai` version the catalog comes from.
pub const PIN: &str = include_str!("../../catalog/PIN").trim_ascii();

/// The upstream `.manifest.json` `generatedAt` timestamp shared by all
/// embedded built-in provider catalogs.
pub const GENERATED_AT: &str = include_str!("../../catalog/GENERATED_AT").trim_ascii();

/// Parse [`GENERATED_AT`] into epoch milliseconds.
#[must_use]
pub fn generated_at_ms() -> Option<i64> {
    match parse_js_iso_date(GENERATED_AT) {
        Some(ParsedJsIsoDate::UtcMs(ms)) => Some(ms),
        _ => None,
    }
}

/// The embedded catalog files, by provider id.
const CATALOGS: [(&str, &str); 43] = [
    (
        "amazon-bedrock",
        include_str!("../../catalog/amazon-bedrock.json"),
    ),
    ("ant-ling", include_str!("../../catalog/ant-ling.json")),
    ("anthropic", include_str!("../../catalog/anthropic.json")),
    ("azure", include_str!("../../catalog/azure.json")),
    ("baseten", include_str!("../../catalog/baseten.json")),
    ("cerebras", include_str!("../../catalog/cerebras.json")),
    (
        "cloudflare-ai-gateway",
        include_str!("../../catalog/cloudflare-ai-gateway.json"),
    ),
    (
        "cloudflare-workers-ai",
        include_str!("../../catalog/cloudflare-workers-ai.json"),
    ),
    ("deepseek", include_str!("../../catalog/deepseek.json")),
    ("fireworks", include_str!("../../catalog/fireworks.json")),
    (
        "github-copilot",
        include_str!("../../catalog/github-copilot.json"),
    ),
    ("google", include_str!("../../catalog/google.json")),
    (
        "google-ai-ultra",
        include_str!("../../catalog/google-ai-ultra.json"),
    ),
    (
        "google-vertex",
        include_str!("../../catalog/google-vertex.json"),
    ),
    ("groq", include_str!("../../catalog/groq.json")),
    (
        "huggingface",
        include_str!("../../catalog/huggingface.json"),
    ),
    (
        "kimi-coding",
        include_str!("../../catalog/kimi-coding.json"),
    ),
    ("meta", include_str!("../../catalog/meta.json")),
    ("minimax", include_str!("../../catalog/minimax.json")),
    ("minimax-cn", include_str!("../../catalog/minimax-cn.json")),
    ("mistral", include_str!("../../catalog/mistral.json")),
    ("moonshotai", include_str!("../../catalog/moonshotai.json")),
    (
        "moonshotai-cn",
        include_str!("../../catalog/moonshotai-cn.json"),
    ),
    ("nvidia", include_str!("../../catalog/nvidia.json")),
    ("openai", include_str!("../../catalog/openai.json")),
    (
        "openai-codex",
        include_str!("../../catalog/openai-codex.json"),
    ),
    ("opencode", include_str!("../../catalog/opencode.json")),
    (
        "opencode-go",
        include_str!("../../catalog/opencode-go.json"),
    ),
    ("openrouter", include_str!("../../catalog/openrouter.json")),
    (
        "qwen-token-plan",
        include_str!("../../catalog/qwen-token-plan.json"),
    ),
    (
        "qwen-token-plan-cn",
        include_str!("../../catalog/qwen-token-plan-cn.json"),
    ),
    (
        "qwen-token-plan-individual",
        include_str!("../../catalog/qwen-token-plan-individual.json"),
    ),
    (
        "qwen-token-plan-individual-cn",
        include_str!("../../catalog/qwen-token-plan-individual-cn.json"),
    ),
    ("radius", include_str!("../../catalog/radius.json")),
    ("together", include_str!("../../catalog/together.json")),
    (
        "vercel-ai-gateway",
        include_str!("../../catalog/vercel-ai-gateway.json"),
    ),
    ("xai", include_str!("../../catalog/xai.json")),
    ("xiaomi", include_str!("../../catalog/xiaomi.json")),
    (
        "xiaomi-token-plan-ams",
        include_str!("../../catalog/xiaomi-token-plan-ams.json"),
    ),
    (
        "xiaomi-token-plan-cn",
        include_str!("../../catalog/xiaomi-token-plan-cn.json"),
    ),
    (
        "xiaomi-token-plan-sgp",
        include_str!("../../catalog/xiaomi-token-plan-sgp.json"),
    ),
    ("zai", include_str!("../../catalog/zai.json")),
    (
        "zai-coding-cn",
        include_str!("../../catalog/zai-coding-cn.json"),
    ),
];

/// A catalog's chat, image and classifier models, each in pi's order.
#[derive(Debug)]
struct Flattened {
    chat: Vec<AnyModel>,
    image: Vec<AnyModel>,
    classifier: Vec<AnyModel>,
}

/// A provider's flattened catalog, or why it does not parse.
type Parsed = (&'static str, Result<Flattened, String>);

/// The parsed catalogs, in [`CATALOGS`] order.
static PARSED: LazyLock<Vec<Parsed>> = LazyLock::new(|| {
    CATALOGS
        .iter()
        .map(|(provider, text)| (*provider, parse(text)))
        .collect()
});

/// The providers with an embedded catalog.
pub fn providers() -> impl Iterator<Item = &'static str> {
    CATALOGS.iter().map(|(provider, _)| *provider)
}

/// The provider's built-in models of one type, in pi's order
/// (`getBuiltinModels`, `getBuiltinImageModels`,
/// `getBuiltinClassifierModels`).
///
/// # Errors
/// Returns a `model_source` error when the provider has no embedded catalog
/// or its catalog does not parse.
pub fn models(provider: &str, kind: ModelType) -> Result<Vec<AnyModel>, ModelsError> {
    let flattened = parsed(provider)?;
    Ok(match kind {
        ModelType::Chat => flattened.chat.clone(),
        ModelType::Image => flattened.image.clone(),
        ModelType::Classifier => flattened.classifier.clone(),
    })
}

/// `getAllBuiltinModels`: chat, then image, then classifier models.
///
/// # Errors
/// As [`models`].
pub fn all_models(provider: &str) -> Result<Vec<AnyModel>, ModelsError> {
    let flattened = parsed(provider)?;
    Ok(flattened
        .chat
        .iter()
        .chain(&flattened.image)
        .chain(&flattened.classifier)
        .cloned()
        .collect())
}

fn parsed(provider: &str) -> Result<&'static Flattened, ModelsError> {
    let error = |message: String| ModelsError::new(ModelsErrorCode::ModelSource, message);
    let Some((_, catalog)) = PARSED.iter().find(|(id, _)| *id == provider) else {
        return Err(error(format!(
            "No built-in catalog for provider: {provider}"
        )));
    };
    catalog.as_ref().map_err(|message| {
        error(format!(
            "Built-in catalog for {provider} is invalid: {message}"
        ))
    })
}

/// Read a catalog file (models grouped by API) and flatten each type.
fn parse(text: &str) -> Result<Flattened, String> {
    let groups: Map<String, Value> =
        crate::json::from_str(text).map_err(|error| error.to_string())?;
    let mut chat = Vec::new();
    let mut image = Vec::new();
    let mut classifier = Vec::new();
    for (_, group) in groups {
        let Value::Object(group) = group else {
            return Err(String::from("an API group is not an object"));
        };
        for (_, model) in group {
            let model: AnyModel =
                serde_json::from_value(model).map_err(|error| error.to_string())?;
            match model_type(&model) {
                ModelType::Chat => chat.push(model),
                ModelType::Image => image.push(model),
                ModelType::Classifier => classifier.push(model),
            }
        }
    }
    Ok(Flattened {
        chat: flatten(chat),
        image: flatten(image),
        classifier: flatten(classifier),
    })
}

/// `flattenModelCatalog`: the models of one type across the API groups,
/// keyed by id like `Object.fromEntries` (a repeated id keeps its first
/// position and takes the last value), in JavaScript property order:
/// canonical array-index ids first, ascending, then the rest in order.
fn flatten(models: Vec<AnyModel>) -> Vec<AnyModel> {
    let mut positions: HashMap<String, usize> = HashMap::with_capacity(models.len());
    let mut by_id: Vec<AnyModel> = Vec::with_capacity(models.len());
    for model in models {
        let id = model.id();
        if let Some(&slot) = positions.get(id) {
            if let Some(existing) = by_id.get_mut(slot) {
                *existing = model;
            }
        } else {
            let slot = by_id.len();
            positions.insert(id.to_owned(), slot);
            by_id.push(model);
        }
    }
    let mut indexed = Vec::new();
    let mut named = Vec::with_capacity(by_id.len());
    for model in by_id {
        if let Some(index) = array_index(model.id()) {
            indexed.push((index, model));
        } else {
            named.push(model);
        }
    }
    if indexed.is_empty() {
        return named;
    }
    indexed.sort_unstable_by_key(|(index, _)| *index);
    let mut ordered = Vec::with_capacity(indexed.len() + named.len());
    ordered.extend(indexed.into_iter().map(|(_, model)| model));
    ordered.extend(named);
    ordered
}
