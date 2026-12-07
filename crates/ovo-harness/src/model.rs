//! Model selection (`core/model-resolver.ts` and `core/auth-guidance.ts`).

use std::sync::Arc;

use ovo_ai::models::Models;
use ovo_ai::types::model::{Model, ThinkingLevel};
use ovo_session::NewEntry;

/// Default chat model ids in upstream's provider-map order.
pub const DEFAULT_MODEL_PER_PROVIDER: [(&str, &str); 42] = [
    ("amazon-bedrock", "us.anthropic.claude-opus-5-5"),
    ("ant-ling", "Ling-3.1-flash"),
    ("anthropic", "claude-opus-5-5"),
    ("openai", "gpt-6.2-sol"),
    ("azure", "gpt-6.2-sol"),
    ("openai-codex", "gpt-6.2-sol"),
    ("radius", "balanced"),
    ("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
    ("deepseek", "deepseek-v4-pro"),
    ("google", "gemini-4-argon"),
    ("google-vertex", "gemini-4-argon"),
    ("github-copilot", "gpt-6.1-sol"),
    ("openrouter", "moonshotai/kimi-k2.7-code"),
    ("vercel-ai-gateway", "zai/glm-5.3"),
    ("xai", "grok-4.7"),
    ("groq", "openai/gpt-oss-120b"),
    ("cerebras", "gpt-oss-120b"),
    ("zai", "glm-5.3"),
    ("zai-coding-cn", "glm-5.3"),
    ("mistral", "mistral-medium-latest"),
    ("minimax", "MiniMax-M3"),
    ("minimax-cn", "MiniMax-M3"),
    ("moonshotai", "kimi-k2.7-code"),
    ("moonshotai-cn", "kimi-k2.7-code"),
    ("huggingface", "moonshotai/Kimi-K2.7-Code"),
    ("fireworks", "accounts/fireworks/models/kimi-k3"),
    ("together", "moonshotai/Kimi-K3"),
    ("baseten", "zai-org/GLM-5.3"),
    ("opencode", "kimi-k3.1-pro"),
    ("opencode-go", "kimi-k3.1-pro"),
    ("kimi-coding", "kimi-for-coding"),
    ("meta", "muse-spark-1.3"),
    ("cloudflare-workers-ai", "@cf/zai-org/glm-5.3"),
    ("cloudflare-ai-gateway", "workers-ai/@cf/zai-org/glm-5.3"),
    ("qwen-token-plan", "qwen3.8-max"),
    ("qwen-token-plan-cn", "qwen3.8-max"),
    ("qwen-token-plan-individual", "qwen3.8-max"),
    ("qwen-token-plan-individual-cn", "qwen3.8-max"),
    ("xiaomi", "mimo-v2.6-pro"),
    ("xiaomi-token-plan-cn", "mimo-v2.6-pro"),
    ("xiaomi-token-plan-ams", "mimo-v2.6-pro"),
    ("xiaomi-token-plan-sgp", "mimo-v2.6-pro"),
];

/// A successfully resolved CLI model.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ResolvedModel {
    /// Selected catalog or custom fallback model.
    pub model: Model,
    /// Thinking level parsed from the pattern.
    pub thinking_level: Option<ThinkingLevel>,
    /// Non-fatal upstream warning.
    pub warning: Option<String>,
}

/// Model-selection failure.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ModelError {
    /// User-facing resolution error, already formatted upstream-style.
    #[error("{0}")]
    Resolve(String),
    /// Authentication lookup failed.
    #[error("{0}")]
    Auth(String),
}

fn valid_thinking_level(level: &str) -> Option<ThinkingLevel> {
    match level {
        "minimal" => Some(ThinkingLevel::Minimal),
        "low" => Some(ThinkingLevel::Low),
        "medium" => Some(ThinkingLevel::Medium),
        "high" => Some(ThinkingLevel::High),
        "xhigh" => Some(ThinkingLevel::Xhigh),
        "max" => Some(ThinkingLevel::Max),
        _ => None,
    }
}

fn split_thinking_suffix(text: &str) -> Option<(String, ThinkingLevel)> {
    let index = text.rfind(':')?;
    let level = valid_thinking_level(text.get(index + 1..)?)?;
    Some((text.get(..index)?.to_owned(), level))
}

fn split_provider_prefix<'a>(text: &str, models: &'a [Model]) -> Option<(&'a str, String)> {
    let lower = text.to_lowercase();
    let mut best: Option<(&str, String)> = None;
    for model in models {
        let provider = model.provider.as_str();
        let prefix = provider.trim().to_lowercase();
        if prefix.is_empty()
            || best
                .as_ref()
                .is_some_and(|(known, _)| known.len() >= provider.len())
        {
            continue;
        }
        let Some(slash) = lower.find('/').filter(|slash| *slash >= prefix.len()) else {
            continue;
        };
        if lower.get(..slash).map(str::trim) != Some(prefix.as_str()) {
            continue;
        }
        let model_text = text.get(slash + 1..).unwrap_or_default().trim().to_owned();
        if !model_text.is_empty() {
            best = Some((provider, model_text));
        }
    }
    best
}

fn same_model(left: &Model, right: &Model) -> bool {
    left.provider == right.provider && left.id == right.id
}

fn fuzzy_matches(text: &str, models: &[Model]) -> Vec<Model> {
    let lower = text.to_lowercase();
    models
        .iter()
        .filter(|model| {
            model.id.to_lowercase().contains(&lower) || model.name.to_lowercase().contains(&lower)
        })
        .cloned()
        .collect()
}

fn is_alias(id: &str) -> bool {
    if id.ends_with("-latest") {
        return true;
    }
    let Some(suffix) = id.rsplit('-').next() else {
        return true;
    };
    !(suffix.len() == 8 && suffix.bytes().all(|byte| byte.is_ascii_digit()))
}

fn best_fuzzy_match(matches: &[Model]) -> Option<Model> {
    let aliases = matches
        .iter()
        .filter(|model| is_alias(&model.id))
        .cloned()
        .collect::<Vec<_>>();
    let pool = if aliases.is_empty() {
        matches.to_vec()
    } else {
        aliases
    };
    pool.into_iter()
        .max_by(|left, right| left.id.cmp(&right.id))
}

#[expect(
    clippy::large_enum_variant,
    reason = "Resolved carries a Model; the enum is constructed once per resolution and never stored long-term"
)]
enum ReferenceResult {
    Resolved {
        model: Model,
        thinking_level: Option<ThinkingLevel>,
        warning: Option<String>,
    },
    Ambiguous {
        candidates: Vec<Model>,
        usable_count: usize,
        warning: Option<String>,
    },
    NotFound {
        target: Option<ReferenceTarget>,
    },
}

struct ReferenceTarget {
    provider: String,
    provider_models: Vec<Model>,
    model_text: String,
    model_id: String,
    thinking_level: Option<ThinkingLevel>,
}

#[expect(
    clippy::useless_let_if_seq,
    clippy::indexing_slicing,
    reason = "select_reference mirrors core/model-resolver.ts: the let-then-if is the named-match fallback path and the index is the post-filter max_by winner"
)]
fn select_reference(
    text: &str,
    pool: &[Model],
    fuzzy: bool,
    usable: &dyn Fn(&str) -> bool,
) -> Option<ReferenceResult> {
    let lower = text.to_lowercase();
    let raw = pool
        .iter()
        .filter(|model| model.id.to_lowercase() == lower)
        .cloned()
        .collect::<Vec<_>>();
    let split = split_provider_prefix(text, pool);
    let mut named = None;
    if let Some((provider, model_text)) = split {
        let provider_models = pool
            .iter()
            .filter(|model| model.provider.as_str() == provider)
            .cloned()
            .collect::<Vec<_>>();
        let lower_model_text = model_text.to_lowercase();
        named = provider_models
            .iter()
            .find(|model| model.id.to_lowercase() == lower_model_text)
            .cloned()
            .or_else(|| {
                raw.iter()
                    .find(|model| model.provider.as_str() == provider)
                    .cloned()
            })
            .or_else(|| {
                fuzzy
                    .then(|| best_fuzzy_match(&fuzzy_matches(&model_text, &provider_models)))
                    .flatten()
            });
    }
    let others = raw
        .iter()
        .filter(|model| named.as_ref().is_none_or(|named| !same_model(model, named)))
        .cloned()
        .collect::<Vec<_>>();
    let mut candidates = Vec::new();
    if let Some(named_model) = &named {
        candidates.push(named_model.clone());
    }
    candidates.extend(others.clone());
    if candidates.is_empty() {
        return None;
    }
    let single_provider = candidates
        .iter()
        .map(|model| model.provider.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len()
        == 1;
    if single_provider {
        return candidates
            .into_iter()
            .next()
            .map(|model| ReferenceResult::Resolved {
                model,
                thinking_level: None,
                warning: None,
            });
    }
    if let Some(named_model) = &named
        && usable(named_model.provider.as_str())
    {
        return Some(ReferenceResult::Resolved {
            model: named_model.clone(),
            thinking_level: None,
            warning: None,
        });
    }
    let usable_others = others
        .iter()
        .filter(|model| usable(model.provider.as_str()))
        .cloned()
        .collect::<Vec<_>>();
    if usable_others.len() == 1 {
        return Some(ReferenceResult::Resolved {
            model: usable_others[0].clone(),
            thinking_level: None,
            warning: None,
        });
    }
    if usable_others.is_empty()
        && let Some(named_model) = named
    {
        return Some(ReferenceResult::Resolved {
            model: named_model,
            thinking_level: None,
            warning: None,
        });
    }
    Some(ReferenceResult::Ambiguous {
        candidates,
        usable_count: usable_others.len(),
        warning: None,
    })
}

fn select_fuzzy(matches: Vec<Model>, usable: &dyn Fn(&str) -> bool) -> Option<ReferenceResult> {
    if matches.is_empty() {
        return None;
    }
    let multiple_providers = matches
        .iter()
        .map(|model| model.provider.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len()
        > 1;
    let usable_matches = if multiple_providers {
        matches
            .iter()
            .filter(|model| usable(model.provider.as_str()))
            .cloned()
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let pool = if usable_matches.is_empty() {
        matches
    } else {
        usable_matches.clone()
    };
    let best = best_fuzzy_match(&pool)?;
    let tied = pool
        .iter()
        .filter(|model| model.id == best.id)
        .cloned()
        .collect::<Vec<_>>();
    if tied
        .iter()
        .map(|model| model.provider.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len()
        == 1
    {
        return Some(ReferenceResult::Resolved {
            model: best,
            thinking_level: None,
            warning: None,
        });
    }
    Some(ReferenceResult::Ambiguous {
        candidates: tied,
        usable_count: if usable_matches.is_empty() {
            0
        } else {
            usable_matches.len()
        },
        warning: None,
    })
}

#[expect(
    clippy::match_wildcard_for_single_variants,
    reason = "ReferenceResult is #[non_exhaustive]; the wildcard must repeat the Resolved/Ambiguous field rewrites"
)]
fn resolve_text(
    text: &str,
    strict_suffix: bool,
    fuzzy: bool,
    pool: &[Model],
    usable: &dyn Fn(&str) -> bool,
) -> ReferenceResult {
    if let Some(reference) = select_reference(text, pool, fuzzy, usable) {
        return reference;
    }
    if fuzzy && let Some(fuzzy_result) = select_fuzzy(fuzzy_matches(text, pool), usable) {
        return fuzzy_result;
    }
    if let Some((base, level)) = split_thinking_suffix(text) {
        let inner = resolve_text(&base, strict_suffix, fuzzy, pool, usable);
        return match inner {
            ReferenceResult::Resolved {
                model,
                warning,
                thinking_level: _,
            } => ReferenceResult::Resolved {
                model,
                thinking_level: if warning.is_none() { Some(level) } else { None },
                warning,
            },
            ReferenceResult::Ambiguous {
                candidates,
                usable_count,
                warning,
            } => ReferenceResult::Ambiguous {
                candidates,
                usable_count,
                warning,
            },
            not_found => not_found,
        };
    }
    if strict_suffix {
        return ReferenceResult::NotFound { target: None };
    }
    let Some(index) = text.rfind(':') else {
        return ReferenceResult::NotFound { target: None };
    };
    let suffix = text.get(index + 1..).unwrap_or_default();
    let inner = resolve_text(
        text.get(..index).unwrap_or_default(),
        strict_suffix,
        fuzzy,
        pool,
        usable,
    );
    match inner {
        ReferenceResult::Resolved { model, .. } => ReferenceResult::Resolved {
            model,
            thinking_level: None,
            warning: Some(format!(
                "Invalid thinking level \"{suffix}\" in pattern \"{text}\". Using default instead."
            )),
        },
        ReferenceResult::Ambiguous {
            candidates,
            usable_count,
            ..
        } => ReferenceResult::Ambiguous {
            candidates,
            usable_count,
            warning: Some(format!(
                "Invalid thinking level \"{suffix}\" in pattern \"{text}\". Using default instead."
            )),
        },
        not_found => not_found,
    }
}

#[expect(
    clippy::shadow_unrelated,
    clippy::or_fun_call,
    reason = "resolve_reference mirrors core/model-resolver.ts: `provider` is rebound per branch and `model_text.clone()` is the fallback for the suffix base"
)]
fn resolve_reference(
    text: &str,
    provider: Option<&str>,
    models: &[Model],
    usable: &dyn Fn(&str) -> bool,
) -> ReferenceResult {
    let text = text.trim();
    if text.is_empty() {
        return ReferenceResult::NotFound { target: None };
    }
    let constraint = provider.map(str::to_lowercase);
    let pool = constraint.as_ref().map_or_else(
        || models.to_vec(),
        |constraint| {
            models
                .iter()
                .filter(|model| model.provider.as_str().to_lowercase() == *constraint)
                .cloned()
                .collect()
        },
    );
    let result = resolve_text(text, true, true, &pool, usable);
    if !matches!(result, ReferenceResult::NotFound { .. }) {
        return result;
    }
    let split = split_provider_prefix(text, &pool);
    let anchor = if constraint.is_some() {
        pool.first()
    } else {
        split.as_ref().and_then(|(provider, _)| {
            pool.iter()
                .find(|model| model.provider.as_str() == *provider)
        })
    };
    let Some(anchor) = anchor else {
        return result;
    };
    let model_text = split.map_or_else(|| text.to_owned(), |(_, text)| text);
    let suffix = split_thinking_suffix(&model_text);
    let provider_models = std::iter::once(anchor.clone())
        .chain(
            pool.iter()
                .filter(|model| model.provider == anchor.provider && !same_model(model, anchor))
                .cloned(),
        )
        .collect();
    ReferenceResult::NotFound {
        target: Some(ReferenceTarget {
            provider: anchor.provider.to_string(),
            provider_models,
            model_id: suffix
                .as_ref()
                .map_or(model_text.clone(), |(base, _)| base.clone()),
            model_text,
            thinking_level: suffix.map(|(_, level)| level),
        }),
    }
}

#[expect(
    clippy::assigning_clones,
    reason = "build_fallback_model mirrors core/model-resolver.ts: the fallback id/name are to_owned from the input model_id"
)]
fn build_fallback_model(provider_models: &[Model], model_id: &str) -> Model {
    let first = provider_models.first().cloned().unwrap_or_else(|| Model {
        id: model_id.to_owned(),
        name: model_id.to_owned(),
        api: ovo_ai::types::api::Api::from("unknown"),
        provider: ovo_ai::types::api::ProviderId::from("unknown"),
        base_url: String::new(),
        input: Vec::new(),
        input_limits: None,
        cost: ovo_ai::types::model::ModelCost {
            input: 0.0,
            output: 0.0,
            cache_read: 0.0,
            cache_write: 0.0,
            tiers: None,
        },
        headers: None,
        kind: None,
        reasoning: false,
        thinking_level_map: None,
        prompt_cache: None,
        context_window: 0,
        max_tokens: 0,
        sampling_params: None,
        sampling_params_by_thinking_level: None,
        compat: None,
        extra: serde_json::Map::new(),
    });
    let default_id = DEFAULT_MODEL_PER_PROVIDER
        .iter()
        .find(|(provider, _)| *provider == first.provider.as_str())
        .map(|(_, id)| *id);
    let mut model = default_id
        .and_then(|id| provider_models.iter().find(|model| model.id == id).cloned())
        .unwrap_or(first);
    model.id = model_id.to_owned();
    model.name = model_id.to_owned();
    model
}

/// Resolve `--provider`/`--model` exactly as `resolveCliModel`. The function
/// is async because ovo auth state is resolved asynchronously.
///
/// # Errors
/// Returns [`ModelError::Resolve`] with upstream's display text, or
/// [`ModelError::Auth`] when credential lookup fails.
#[expect(
    clippy::shadow_unrelated,
    clippy::needless_collect,
    reason = "resolve_cli_model mirrors core/model-resolver.ts: `provider` is rebound per branch and the BTreeSet collects provider ids for the auth loop"
)]
pub async fn resolve_cli_model(
    models: &Models,
    provider: Option<&str>,
    pattern: &str,
    thinking: Option<ThinkingLevel>,
    inline_api_key: bool,
) -> Result<ResolvedModel, ModelError> {
    let all = models.get_models(None);
    if all.is_empty() {
        return Err(ModelError::Resolve(
            "No models available. Check your installation or add models to models.json.".to_owned(),
        ));
    }
    let provider = if let Some(requested) = provider {
        let Some(provider) = all
            .iter()
            .find(|model| model.provider.as_str().to_lowercase() == requested.to_lowercase())
            .map(|model| model.provider.to_string())
        else {
            return Err(ModelError::Resolve(format!(
                "Unknown provider \"{requested}\". Use --list-models to see available providers/models."
            )));
        };
        Some(provider)
    } else {
        None
    };

    let mut authenticated = std::collections::BTreeSet::new();
    if !inline_api_key {
        for provider_id in all
            .iter()
            .map(|model| model.provider.to_string())
            .collect::<std::collections::BTreeSet<_>>()
        {
            if models
                .check_auth(&provider_id)
                .await
                .map_err(|error| ModelError::Auth(error.to_string()))?
                .is_some()
            {
                authenticated.insert(provider_id);
            }
        }
    }
    let usable = |provider: &str| !inline_api_key && authenticated.contains(provider);
    let result = resolve_reference(pattern, provider.as_deref(), &all, &usable);
    match result {
        ReferenceResult::Resolved {
            model,
            thinking_level,
            warning,
        } => Ok(ResolvedModel {
            model,
            thinking_level,
            warning,
        }),
        ReferenceResult::Ambiguous {
            candidates,
            usable_count,
            warning: _,
        } => {
            let mut matches = candidates
                .iter()
                .map(|model| format!("{}/{}", model.provider, model.id))
                .collect::<Vec<_>>();
            matches.sort();
            let auth_hint = if inline_api_key {
                "--api-key does not choose a provider."
            } else if usable_count == 0 {
                "No matching provider is authenticated."
            } else {
                "More than one matching provider is authenticated."
            };
            Err(ModelError::Resolve(format!(
                "Model \"{pattern}\" is ambiguous across providers: {}. {auth_hint} Use --provider or provider/model.",
                matches.join(", ")
            )))
        }
        ReferenceResult::NotFound { target: None } => Err(ModelError::Resolve(format!(
            "Model \"{pattern}\" not found. Use --list-models to see available models."
        ))),
        ReferenceResult::NotFound {
            target: Some(target),
        } => {
            let model_id = if thinking.is_some() {
                target.model_text
            } else {
                target.model_id
            };
            let fallback_thinking = if thinking.is_some() {
                None
            } else {
                target.thinking_level
            };
            let mut fallback = build_fallback_model(&target.provider_models, &model_id);
            let requested = thinking.or(fallback_thinking);
            if requested.is_some() {
                fallback.reasoning = true;
            }
            Ok(ResolvedModel {
                model: fallback,
                thinking_level: fallback_thinking,
                warning: Some(format!(
                    "Model \"{model_id}\" not found for provider \"{}\". Using custom model id.",
                    target.provider
                )),
            })
        }
    }
}

/// First available model matching `defaultModelPerProvider` in map order,
/// else the first available model.
///
/// # Errors
/// Returns [`ModelError::Auth`] when availability resolution fails.
pub async fn find_initial_model(models: &Models) -> Result<Option<Model>, ModelError> {
    let available = models
        .get_available(None)
        .await
        .map_err(|error| ModelError::Auth(error.to_string()))?;
    for (provider, id) in DEFAULT_MODEL_PER_PROVIDER {
        if let Some(model) = available
            .iter()
            .find(|model| model.provider.as_str() == provider && model.id == id)
        {
            return Ok(Some(model.clone()));
        }
    }
    Ok(available.first().cloned())
}

/// Provider login help text. `/login` is upstream's user-visible text; ovo's
/// CLI does not implement that command in this slice.
#[must_use]
pub fn provider_login_help(package_dir: &std::path::Path) -> String {
    let docs = package_dir.join("docs");
    format!(
        "Use /login to log into a provider via OAuth or API key. See:\n  {}\n  {}",
        docs.join("providers.md").display(),
        docs.join("models.md").display()
    )
}

/// `formatNoModelsAvailableMessage`.
#[must_use]
pub fn format_no_models_available_message(package_dir: &std::path::Path) -> String {
    format!("No models available. {}", provider_login_help(package_dir))
}

/// `formatNoModelSelectedMessage`.
#[must_use]
pub fn format_no_model_selected_message(package_dir: &std::path::Path) -> String {
    format!(
        "No model selected.\n\n{}\n\nThen use /model to select a model.",
        provider_login_help(package_dir)
    )
}

/// `formatNoApiKeyFoundMessage`.
#[must_use]
pub fn format_no_api_key_found_message(provider: &str, package_dir: &std::path::Path) -> String {
    let display = if provider == "unknown" {
        "the selected model"
    } else {
        provider
    };
    format!(
        "No API key found for {display}.\n\n{}",
        provider_login_help(package_dir)
    )
}

#[expect(
    clippy::too_long_first_doc_paragraph,
    reason = "the doc paragraph mirrors getBranchSelection's one-line description"
)]
/// Read the newest model-selection entry from branch order, oldest to
/// newest, falling back to assistant-message provider/model metadata,
/// and resolve it against the registered catalog
/// (`getBranchSelection`; no virtual models).
#[must_use]
pub fn get_branch_selection(
    branch_entries: &[serde_json::Map<String, serde_json::Value>],
    registered: &[Model],
) -> Option<Model> {
    for entry in branch_entries.iter().rev() {
        let (provider, id) =
            if entry.get("type").and_then(serde_json::Value::as_str) == Some("model_change") {
                (
                    entry.get("provider").and_then(serde_json::Value::as_str),
                    entry.get("modelId").and_then(serde_json::Value::as_str),
                )
            } else if entry.get("type").and_then(serde_json::Value::as_str) == Some("message") {
                let message = entry.get("message");
                if message
                    .and_then(|message| message.get("role"))
                    .and_then(serde_json::Value::as_str)
                    == Some("assistant")
                {
                    (
                        message
                            .and_then(|message| message.get("provider"))
                            .and_then(serde_json::Value::as_str),
                        message
                            .and_then(|message| message.get("model"))
                            .and_then(serde_json::Value::as_str),
                    )
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
        if let (Some(provider), Some(id)) = (provider, id)
            && let Some(model) = registered
                .iter()
                .find(|model| model.provider.as_str() == provider && model.id == id)
        {
            return Some(model.clone());
        }
    }
    None
}

/// Constructor for a model-change entry.
#[must_use]
pub fn model_change_entry(model: &Model) -> NewEntry {
    NewEntry::ModelChange {
        provider: model.provider.to_string(),
        model_id: model.id.clone(),
    }
}

/// A registry reference used by runtime wiring.
pub type SharedModels = Arc<Models>;

fn branch_model_selection(
    branch_entries: &[serde_json::Map<String, serde_json::Value>],
) -> Option<(String, String)> {
    for entry in branch_entries.iter().rev() {
        let (provider, id) =
            if entry.get("type").and_then(serde_json::Value::as_str) == Some("model_change") {
                (
                    entry.get("provider").and_then(serde_json::Value::as_str),
                    entry.get("modelId").and_then(serde_json::Value::as_str),
                )
            } else if entry.get("type").and_then(serde_json::Value::as_str) == Some("message") {
                let message = entry.get("message");
                if message
                    .and_then(|message| message.get("role"))
                    .and_then(serde_json::Value::as_str)
                    == Some("assistant")
                {
                    (
                        message
                            .and_then(|message| message.get("provider"))
                            .and_then(serde_json::Value::as_str),
                        message
                            .and_then(|message| message.get("model"))
                            .and_then(serde_json::Value::as_str),
                    )
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
        if let (Some(provider), Some(id)) = (provider, id) {
            return Some((provider.to_owned(), id.to_owned()));
        }
    }
    None
}

#[expect(
    clippy::useless_let_if_seq,
    clippy::format_push_string,
    reason = "initial_model_runtime mirrors core/model-resolver.ts: the let-then-if is the restore-vs-fallback branch; write! into a String would add an infallible Result to discard"
)]
pub(crate) async fn initial_model_runtime(
    models: &Models,
    branch_entries: &[serde_json::Map<String, serde_json::Value>],
    has_existing: bool,
    package_dir: &std::path::Path,
) -> Result<(Option<Model>, Option<String>), ModelError> {
    let registered = models.get_models(None);
    let mut fallback_message = None;
    if has_existing && let Some((provider, model_id)) = branch_model_selection(branch_entries) {
        let restored = registered
            .iter()
            .find(|model| model.provider.as_str() == provider && model.id == model_id)
            .cloned();
        let authed = restored.is_some()
            && models
                .check_auth(&provider)
                .await
                .map_err(|error| ModelError::Auth(error.to_string()))?
                .is_some();
        if let Some(model) = restored.filter(|_| authed) {
            return Ok((Some(model), None));
        }
        fallback_message = Some(format!("Could not restore model {provider}/{model_id}"));
    }
    if let Some(model) = find_initial_model(models).await? {
        if let Some(mut message) = fallback_message {
            message.push_str(&format!(". Using {}/{}", model.provider, model.id));
            return Ok((Some(model), Some(message)));
        }
        return Ok((Some(model), None));
    }
    Ok((None, Some(format_no_models_available_message(package_dir))))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used, reason = "unit tests use fixed inputs")]
    use ovo_ai::models::{CreateModelsOptions, create_models};
    use ovo_testkit::faux::{FauxOptions, faux_provider};

    use super::*;

    fn models() -> Arc<Models> {
        let faux = faux_provider(FauxOptions::default()).expect("faux");
        let models = create_models(CreateModelsOptions::default());
        models.set_provider(faux.provider);
        models
    }

    #[tokio::test(flavor = "current_thread")]
    async fn model_resolution_exact_match_and_thinking_suffix() {
        let models = models();
        let resolved = resolve_cli_model(&models, Some("faux"), "faux-1:high", None, false)
            .await
            .expect("resolved");
        assert_eq!(resolved.model.id, "faux-1");
        assert_eq!(resolved.thinking_level, Some(ThinkingLevel::High));
        assert!(resolved.warning.is_none());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn model_resolution_unknown_provider_errors() {
        let models = models();
        let error = resolve_cli_model(&models, Some("missing"), "x", None, false)
            .await
            .expect_err("unknown provider");
        assert!(
            matches!(error, ModelError::Resolve(message) if message.contains("Unknown provider \"missing\""))
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn model_resolution_missing_provider_model_uses_custom_fallback() {
        let models = models();
        let resolved = resolve_cli_model(&models, Some("faux"), "custom", None, false)
            .await
            .expect("fallback");
        assert_eq!(resolved.model.id, "custom");
        assert_eq!(
            resolved.warning.as_deref(),
            Some("Model \"custom\" not found for provider \"faux\". Using custom model id.")
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn find_initial_model_uses_first_available_model() {
        let models = models();
        let model = find_initial_model(&models)
            .await
            .expect("model")
            .expect("some");
        assert_eq!(model.provider.as_str(), "faux");
        assert_eq!(model.id, "faux-1");
    }
}
