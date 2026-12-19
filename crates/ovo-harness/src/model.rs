//! Model selection (`core/model-resolver.ts` and `core/auth-guidance.ts`).

use ovo_ai::models::Models;
use ovo_ai::types::model::{Model, ThinkingLevel};

/// Default chat model ids in upstream's provider-map order.
pub const DEFAULT_MODEL_PER_PROVIDER: [(&str, &str); 43] = [
    ("amazon-bedrock", "us.anthropic.claude-opus-5-5"),
    ("ant-ling", "Ling-3.1-flash"),
    ("anthropic", "claude-opus-5-5"),
    ("openai", "gpt-6.2-sol"),
    ("azure", "gpt-6.2-sol"),
    ("openai-codex", "gpt-6.2-sol"),
    ("radius", "deepseek-v4.1-flash"),
    ("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
    ("deepseek", "deepseek-v4-pro"),
    ("google", "gemini-4-argon"),
    ("google-vertex", "gemini-4-argon"),
    ("google-ai-ultra", "gemini-4-hydrogen"),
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

/// Why an ambiguous model pattern could not select a provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AmbiguityHint {
    /// An inline API key was supplied; it does not select a provider.
    InlineApiKey,
    /// No matching provider has credentials.
    NoneAuthenticated,
    /// Several matching providers have credentials.
    SeveralAuthenticated,
}

impl std::fmt::Display for AmbiguityHint {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::InlineApiKey => "--api-key does not choose a provider.",
            Self::NoneAuthenticated => "No matching provider is authenticated.",
            Self::SeveralAuthenticated => "More than one matching provider is authenticated.",
        })
    }
}

/// Model-selection failure.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ModelError {
    /// The registry contains no models.
    #[error("No models available. Check your installation or add models to models.json.")]
    NoModels,
    /// The requested provider is not in the registry.
    #[error(
        "Unknown provider \"{provider}\". Use --list-models to see available providers/models."
    )]
    UnknownProvider {
        /// Provider text requested by the user.
        provider: String,
    },
    /// One model pattern selects models from several providers.
    #[error(
        "Model \"{pattern}\" is ambiguous across providers: {}. {hint} Use --provider or provider/model.",
        matches.join(", ")
    )]
    Ambiguous {
        /// Model pattern requested by the user.
        pattern: String,
        /// Provider-qualified candidate ids, sorted at construction.
        matches: Vec<String>,
        /// Authentication guidance for narrowing the candidates.
        hint: AmbiguityHint,
    },
    /// The pattern matched no catalog model and cannot use a provider fallback.
    #[error("Model \"{pattern}\" not found. Use --list-models to see available models.")]
    NotFound {
        /// Model pattern requested by the user.
        pattern: String,
    },
    /// Authentication lookup failed.
    #[error(transparent)]
    Auth(ovo_ai::models_error::ModelsError),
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

/// A scope pattern matches a model by `provider/id` or bare `id`.
fn glob_scoped_match(pattern: &str, model: &Model) -> bool {
    glob_match(pattern, &format!("{}/{}", model.provider, model.id))
        || glob_match(pattern, &model.id)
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

fn collator() -> Option<icu_collator::CollatorBorrowed<'static>> {
    let mut options = icu_collator::options::CollatorOptions::default();
    options.strength = Some(icu_collator::options::Strength::Tertiary);
    options.alternate_handling = Some(icu_collator::options::AlternateHandling::NonIgnorable);
    icu_collator::Collator::try_new(icu_collator::CollatorPreferences::default(), options).ok()
}

fn locale_compare(left: &str, right: &str) -> std::cmp::Ordering {
    collator().map_or_else(|| left.cmp(right), |collator| collator.compare(left, right))
}

#[expect(
    clippy::float_cmp,
    reason = "upstream filters `(model.rank ?? 0) === lowestRank` — JS strict equality"
)]
fn best_fuzzy_match(matches: &[Model]) -> Option<Model> {
    if matches.is_empty()
        || matches
            .iter()
            .any(|model| model.rank.is_some_and(f64::is_nan))
    {
        return None;
    }
    let lowest_rank = matches
        .iter()
        .map(|model| model.rank.unwrap_or(0.0))
        .fold(f64::INFINITY, f64::min);
    let ranked = matches
        .iter()
        .filter(|model| model.rank.unwrap_or(0.0) == lowest_rank)
        .cloned()
        .collect::<Vec<_>>();
    let aliases = ranked
        .iter()
        .filter(|model| is_alias(&model.id))
        .cloned()
        .collect::<Vec<_>>();
    let mut pool = if aliases.is_empty() { ranked } else { aliases };
    pool.sort_by(|left, right| locale_compare(&right.id, &left.id));
    pool.into_iter().next()
}

#[expect(
    clippy::large_enum_variant,
    reason = "Resolved carries a full Model; the enum is a short-lived return value built once per resolution and never stored"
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
        thinking_level: Option<ThinkingLevel>,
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
    let named = if let Some((provider, model_text)) = split {
        let provider_models = pool
            .iter()
            .filter(|model| model.provider.as_str() == provider)
            .cloned()
            .collect::<Vec<_>>();
        let lower_model_text = model_text.to_lowercase();
        provider_models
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
            })
    } else {
        None
    };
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
        return usable_others
            .into_iter()
            .next()
            .map(|model| ReferenceResult::Resolved {
                model,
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
        thinking_level: None,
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
        thinking_level: None,
        warning: None,
    })
}

fn resolve_text(
    text: &str,
    suffix_mode: SuffixMode,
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
    if suffix_mode != SuffixMode::None
        && let Some((base, level)) = split_thinking_suffix(text)
    {
        let inner = resolve_text(&base, suffix_mode, fuzzy, pool, usable);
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
                ..
            } => ReferenceResult::Ambiguous {
                candidates,
                usable_count,
                thinking_level: if warning.is_none() { Some(level) } else { None },
                warning,
            },
            not_found @ ReferenceResult::NotFound { .. } => not_found,
        };
    }
    if suffix_mode != SuffixMode::Lenient {
        return ReferenceResult::NotFound { target: None };
    }
    let Some(index) = text.rfind(':') else {
        return ReferenceResult::NotFound { target: None };
    };
    let suffix = text.get(index + 1..).unwrap_or_default();
    let inner = resolve_text(
        text.get(..index).unwrap_or_default(),
        suffix_mode,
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
            thinking_level,
            ..
        } => ReferenceResult::Ambiguous {
            candidates,
            usable_count,
            thinking_level,
            warning: Some(format!(
                "Invalid thinking level \"{suffix}\" in pattern \"{text}\". Using default instead."
            )),
        },
        not_found @ ReferenceResult::NotFound { .. } => not_found,
    }
}

/// `thinkingSuffix` modes (`ModelReferenceRequest.thinkingSuffix`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum SuffixMode {
    /// The suffix stays part of the id.
    None,
    /// A valid thinking level parses; anything else stays part of the id.
    Strict,
    /// Like strict, but an invalid suffix drops with a warning.
    Lenient,
}

fn resolve_reference(
    text: &str,
    provider: Option<&str>,
    models: &[Model],
    usable: &dyn Fn(&str) -> bool,
) -> ReferenceResult {
    resolve_reference_mode(text, provider, models, usable, SuffixMode::Strict, true)
}

fn resolve_reference_mode(
    text: &str,
    provider: Option<&str>,
    models: &[Model],
    usable: &dyn Fn(&str) -> bool,
    suffix_mode: SuffixMode,
    fuzzy: bool,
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
    let result = resolve_text(text, suffix_mode, fuzzy, &pool, usable);
    if !matches!(result, ReferenceResult::NotFound { .. }) {
        return result;
    }
    let split = split_provider_prefix(text, &pool);
    let anchor = if constraint.is_some() {
        pool.first()
    } else {
        split.as_ref().and_then(|(provider_name, _)| {
            pool.iter()
                .find(|model| model.provider.as_str() == *provider_name)
        })
    };
    let Some(anchor) = anchor else {
        return result;
    };
    let model_text = split.map_or_else(|| text.to_owned(), |(_, model_pattern)| model_pattern);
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
                .map_or_else(|| model_text.clone(), |(base, _)| base.clone()),
            model_text,
            thinking_level: suffix.map(|(_, level)| level),
        }),
    }
}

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
            image_output: None,
            tiers: None,
            extra: serde_json::Map::new(),
        },
        headers: None,
        rank: None,
        label: None,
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
    model_id.clone_into(&mut model.id);
    model_id.clone_into(&mut model.name);
    model
}

/// Resolve `--provider`/`--model` exactly as `resolveCliModel`. The function
/// is async because ovo auth state is resolved asynchronously.
///
/// # Errors
/// Returns a typed resolution error with upstream's display text, or
/// [`ModelError::Auth`] when credential lookup fails.
#[expect(
    clippy::needless_collect,
    reason = "the BTreeSet dedupes provider ids and fixes the authentication loop order before repeated async credential lookups"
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
        return Err(ModelError::NoModels);
    }
    let resolved_provider = if let Some(requested) = provider {
        let Some(canonical) = all
            .iter()
            .find(|model| model.provider.as_str().to_lowercase() == requested.to_lowercase())
            .map(|model| model.provider.to_string())
        else {
            return Err(ModelError::UnknownProvider {
                provider: requested.to_owned(),
            });
        };
        Some(canonical)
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
                .map_err(ModelError::Auth)?
                .is_some()
            {
                authenticated.insert(provider_id);
            }
        }
    }
    let usable = |provider_id: &str| !inline_api_key && authenticated.contains(provider_id);
    let result = resolve_reference(pattern, resolved_provider.as_deref(), &all, &usable);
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
            ..
        } => {
            let mut matches = candidates
                .iter()
                .map(|model| format!("{}/{}", model.provider, model.id))
                .collect::<Vec<_>>();
            matches.sort();
            let hint = if inline_api_key {
                AmbiguityHint::InlineApiKey
            } else if usable_count == 0 {
                AmbiguityHint::NoneAuthenticated
            } else {
                AmbiguityHint::SeveralAuthenticated
            };
            Err(ModelError::Ambiguous {
                pattern: pattern.to_owned(),
                matches,
                hint,
            })
        }
        ReferenceResult::NotFound { target: None } => Err(ModelError::NotFound {
            pattern: pattern.to_owned(),
        }),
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

/// `findInitialModel` steps 2-4 (model-resolver.ts L566-L599).
///
/// The settings default provider/model when that provider has configured
/// auth, then the per-provider defaults over the available models, then
/// the first available.
///
/// # Errors
/// Returns [`ModelError::Auth`] when availability resolution fails.
pub async fn find_initial_model(
    models: &Models,
    default_provider: Option<&str>,
    default_model: Option<&str>,
) -> Result<Option<Model>, ModelError> {
    if let (Some(provider), Some(model_id)) = (default_provider, default_model)
        && let Some(found) = models.get_model(provider, model_id)
        && models
            .check_auth(found.provider.as_str())
            .await
            .map_err(ModelError::Auth)?
            .is_some()
    {
        return Ok(Some(found));
    }
    let available = models.get_available(None).await.map_err(ModelError::Auth)?;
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

pub(crate) async fn initial_model_runtime(
    models: &Models,
    branch_entries: &[serde_json::Map<String, serde_json::Value>],
    has_existing: bool,
    package_dir: &std::path::Path,
    default_provider: Option<&str>,
    default_model: Option<&str>,
) -> Result<(Option<Model>, Option<String>), ModelError> {
    let registered = models.get_models(None);
    let fallback_message = if has_existing
        && let Some((provider, model_id)) = branch_model_selection(branch_entries)
    {
        let restored = registered
            .iter()
            .find(|model| model.provider.as_str() == provider && model.id == model_id)
            .cloned();
        let authed = restored.is_some()
            && models
                .check_auth(&provider)
                .await
                .map_err(ModelError::Auth)?
                .is_some();
        if let Some(model) = restored.filter(|_| authed) {
            return Ok((Some(model), None));
        }
        Some(format!("Could not restore model {provider}/{model_id}"))
    } else {
        None
    };
    if let Some(model) = find_initial_model(models, default_provider, default_model).await? {
        if let Some(message) = fallback_message {
            let message = format!("{message}. Using {}/{}", model.provider, model.id);
            return Ok((Some(model), Some(message)));
        }
        return Ok((Some(model), None));
    }
    Ok((None, Some(format_no_models_available_message(package_dir))))
}

/// A model selected by a scope pattern, with the pattern's explicit
/// thinking level when present (`ScopedModel`).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ScopedModel {
    /// The selected model.
    pub model: Model,
    /// Thinking level explicitly set in the pattern (`provider/*:high`).
    pub thinking_level: Option<ThinkingLevel>,
}

/// Why a scope pattern produced a warning (`ModelScopeDiagnostic.code`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ScopeDiagnosticCode {
    /// `no-match`.
    NoMatch,
    /// `invalid-thinking-level`.
    InvalidThinkingLevel,
    /// `ambiguous`.
    Ambiguous,
}

/// One model-scope warning.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ScopeDiagnostic {
    /// Diagnostic code.
    pub code: ScopeDiagnosticCode,
    /// Message text.
    pub message: String,
    /// The pattern that produced it.
    pub pattern: String,
}

/// `resolveModelScopeFromModels` outcome.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct ScopeResult {
    /// Scoped models in pattern order, deduplicated.
    pub scoped_models: Vec<ScopedModel>,
    /// Warnings in pattern order.
    pub diagnostics: Vec<ScopeDiagnostic>,
}

fn ambiguous_scope_diagnostic(pattern: &str, candidates: &[Model]) -> ScopeDiagnostic {
    let mut providers: Vec<String> = candidates
        .iter()
        .map(|model| model.provider.to_string())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    providers.sort();
    ScopeDiagnostic {
        code: ScopeDiagnosticCode::Ambiguous,
        message: format!(
            "Pattern \"{pattern}\" matches several providers: {}. Use provider/id to choose one.",
            providers.join(", ")
        ),
        pattern: pattern.to_owned(),
    }
}

/// Glob matching in minimatch's `nocase` mode (`*`/`?` never cross `/`,
/// backslash escapes). Extglob forms (`+(a|b)`, `!(x)`) are unsupported
/// (class `minimatch-extglob`): they simply fail to match. A pattern
/// globset cannot parse (an unterminated `[`, which minimatch treats as
/// a literal) only exact-matches.
fn glob_match(pattern: &str, candidate: &str) -> bool {
    let Ok(glob) = globset::GlobBuilder::new(pattern)
        .case_insensitive(true)
        .literal_separator(true)
        .backslash_escape(true)
        .build()
    else {
        return false;
    };
    glob.compile_matcher().is_match(candidate)
}

/// `resolveModelScopeFromModels` (model-resolver.ts L332-L406).
///
/// Exact first, globs over `provider/id` and the bare id, `:level`
/// suffixes, no-match/invalid-thinking-level/ambiguous diagnostics.
/// Every model in `models` is usable, so credentials cannot choose
/// between providers.
#[must_use]
pub fn resolve_model_scope(patterns: &[String], models: &[Model]) -> ScopeResult {
    let usable = |_provider: &str| true;
    let mut result = ScopeResult::default();
    let add = |model: &Model, thinking_level: Option<ThinkingLevel>, out: &mut ScopeResult| {
        if !out
            .scoped_models
            .iter()
            .any(|scoped| same_model(&scoped.model, model))
        {
            out.scoped_models.push(ScopedModel {
                model: model.clone(),
                thinking_level,
            });
        }
    };
    for pattern in patterns {
        if pattern.contains('*') || pattern.contains('?') || pattern.contains('[') {
            let (glob_pattern, thinking_level) = split_thinking_suffix(pattern).map_or_else(
                || (pattern.clone(), None),
                |(base, level)| (base, Some(level)),
            );
            let exact = resolve_reference_mode(
                &glob_pattern,
                None,
                models,
                &usable,
                SuffixMode::None,
                false,
            );
            let mut matches: Vec<Model> = Vec::new();
            match exact {
                ReferenceResult::Resolved { model, .. } => matches.push(model),
                ReferenceResult::Ambiguous { candidates, .. } => {
                    result
                        .diagnostics
                        .push(ambiguous_scope_diagnostic(pattern, &candidates));
                    matches = candidates;
                }
                ReferenceResult::NotFound { .. } => {
                    matches = models
                        .iter()
                        .filter(|model| glob_scoped_match(&glob_pattern, model))
                        .cloned()
                        .collect();
                }
            }
            if matches.is_empty() {
                result.diagnostics.push(ScopeDiagnostic {
                    code: ScopeDiagnosticCode::NoMatch,
                    message: format!("No models match pattern \"{pattern}\""),
                    pattern: pattern.clone(),
                });
            }
            for model in &matches {
                add(model, thinking_level, &mut result);
            }
            continue;
        }

        let resolved =
            resolve_reference_mode(pattern, None, models, &usable, SuffixMode::Lenient, true);
        let (matches, thinking_level) = match &resolved {
            ReferenceResult::Resolved {
                model,
                thinking_level,
                warning,
            } => {
                if let Some(warning) = warning {
                    result.diagnostics.push(ScopeDiagnostic {
                        code: ScopeDiagnosticCode::InvalidThinkingLevel,
                        message: warning.clone(),
                        pattern: pattern.clone(),
                    });
                }
                (vec![model.clone()], *thinking_level)
            }
            ReferenceResult::Ambiguous {
                candidates,
                thinking_level,
                warning,
                ..
            } => {
                if let Some(warning) = warning {
                    result.diagnostics.push(ScopeDiagnostic {
                        code: ScopeDiagnosticCode::InvalidThinkingLevel,
                        message: warning.clone(),
                        pattern: pattern.clone(),
                    });
                }
                result
                    .diagnostics
                    .push(ambiguous_scope_diagnostic(pattern, candidates));
                (candidates.clone(), *thinking_level)
            }
            ReferenceResult::NotFound { .. } => {
                result.diagnostics.push(ScopeDiagnostic {
                    code: ScopeDiagnosticCode::NoMatch,
                    message: format!("No models match pattern \"{pattern}\""),
                    pattern: pattern.clone(),
                });
                (Vec::new(), None)
            }
        };
        for model in &matches {
            add(model, thinking_level, &mut result);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    #![expect(clippy::panic, reason = "unit tests use fixed inputs")]

    use std::sync::Arc;

    use ovo_ai::models::{CreateModelsOptions, create_models};
    use ovo_testkit::faux::{FauxModelDefinition, FauxOptions, faux_provider};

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
            matches!(error, ModelError::UnknownProvider { ref provider } if provider == "missing")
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

    fn scope_model(provider: &str, id: &str) -> Model {
        Model {
            id: id.to_owned(),
            name: id.to_owned(),
            api: ovo_ai::types::api::Api::from("anthropic-messages"),
            provider: ovo_ai::types::api::ProviderId::from(provider.to_owned()),
            base_url: String::from("https://example.invalid"),
            input: vec![ovo_ai::types::model::ModelInputModality::Text],
            input_limits: None,
            cost: ovo_ai::types::model::ModelCost {
                input: 0.0,
                output: 0.0,
                cache_read: 0.0,
                cache_write: 0.0,
                image_output: None,
                tiers: None,
                extra: serde_json::Map::new(),
            },
            headers: None,
            rank: None,
            label: None,
            kind: None,
            reasoning: true,
            thinking_level_map: None,
            prompt_cache: None,
            context_window: 128_000,
            max_tokens: 8192,
            sampling_params: None,
            sampling_params_by_thinking_level: None,
            compat: None,
            extra: serde_json::Map::new(),
        }
    }

    /// The upstream resolver suite's `allModels`: the two `mockModels`
    /// plus the colon-id `OpenRouter` entries.
    fn scope_catalog() -> Vec<Model> {
        vec![
            scope_model("anthropic", "claude-sonnet-4-5"),
            scope_model("openai", "gpt-4o"),
            scope_model("openrouter", "qwen/qwen3-coder:exacto"),
            scope_model("openrouter", "openai/gpt-4o:extended"),
        ]
    }

    fn scoped_pairs(result: &ScopeResult) -> Vec<(String, Option<ThinkingLevel>)> {
        result
            .scoped_models
            .iter()
            .map(|scoped| {
                (
                    format!("{}/{}", scoped.model.provider, scoped.model.id),
                    scoped.thinking_level,
                )
            })
            .collect()
    }

    #[test]
    fn resolve_model_scope_returns_scoped_models_and_structured_diagnostics() {
        // Upstream model-resolver.test.ts `resolveModelScopeWithDiagnostics`:
        // "returns scoped models and structured diagnostics without writing
        // console warnings".
        let patterns: Vec<String> = ["sonnet:high", "gpt-4o:invalid", "missing"]
            .iter()
            .map(ToString::to_string)
            .collect();
        let result = resolve_model_scope(&patterns, &scope_catalog());
        let ids: Vec<&str> = result
            .scoped_models
            .iter()
            .map(|scoped| scoped.model.id.as_str())
            .collect();
        assert_eq!(ids, ["claude-sonnet-4-5", "gpt-4o"]);
        let thinking: Vec<Option<ThinkingLevel>> = result
            .scoped_models
            .iter()
            .map(|scoped| scoped.thinking_level)
            .collect();
        assert_eq!(thinking, [Some(ThinkingLevel::High), None]);
        assert_eq!(
            result.diagnostics,
            vec![
                ScopeDiagnostic {
                    code: ScopeDiagnosticCode::InvalidThinkingLevel,
                    message: String::from(
                        "Invalid thinking level \"invalid\" in pattern \"gpt-4o:invalid\". Using default instead."
                    ),
                    pattern: String::from("gpt-4o:invalid"),
                },
                ScopeDiagnostic {
                    code: ScopeDiagnosticCode::NoMatch,
                    message: String::from("No models match pattern \"missing\""),
                    pattern: String::from("missing"),
                },
            ]
        );
    }

    #[test]
    fn resolve_model_scope_adds_every_provider_for_a_shared_id_with_a_warning() {
        // Upstream: "adds every provider for a pattern matching the same id
        // on several providers, with a warning".
        let mut catalog = scope_catalog();
        catalog.push(scope_model("azure", "gpt-4o"));
        catalog.push(scope_model("openai-codex", "gpt-4o-mini"));
        for (pattern, thinking) in [("gpt-4o:high", Some(ThinkingLevel::High)), ("GPT-4o", None)] {
            let patterns: Vec<String> = vec![pattern.to_owned()];
            let result = resolve_model_scope(&patterns, &catalog);
            let mut pairs = scoped_pairs(&result);
            pairs.sort_by(|left, right| left.0.cmp(&right.0));
            assert_eq!(
                pairs,
                vec![
                    (String::from("azure/gpt-4o"), thinking),
                    (String::from("openai/gpt-4o"), thinking),
                ]
            );
            assert_eq!(
                result.diagnostics,
                vec![ScopeDiagnostic {
                    code: ScopeDiagnosticCode::Ambiguous,
                    message: format!(
                        "Pattern \"{pattern}\" matches several providers: azure, openai. Use provider/id to choose one."
                    ),
                    pattern: pattern.to_owned(),
                }]
            );
        }
    }

    #[test]
    fn resolve_model_scope_resolves_bracketed_ids_as_exact_references() {
        // Upstream: "resolves bracketed model ids as exact references
        // before glob matching".
        let mut catalog = scope_catalog();
        catalog.push(scope_model("custom", "bracketed-model[1m]"));
        let patterns: Vec<String> = vec![String::from("custom/bracketed-model[1m]")];
        let result = resolve_model_scope(&patterns, &catalog);
        let ids: Vec<&str> = result
            .scoped_models
            .iter()
            .map(|scoped| scoped.model.id.as_str())
            .collect();
        assert_eq!(ids, ["bracketed-model[1m]"]);
        assert_eq!(result.diagnostics, Vec::new());
    }

    #[test]
    fn resolve_model_scope_resolves_bracketed_ids_with_thinking_levels() {
        // Upstream: "resolves bracketed model ids with thinking levels as
        // exact references before glob matching".
        let mut catalog = scope_catalog();
        catalog.push(scope_model("custom", "bracketed-model[1m]"));
        let patterns: Vec<String> = vec![String::from("custom/bracketed-model[1m]:high")];
        let result = resolve_model_scope(&patterns, &catalog);
        let pairs = scoped_pairs(&result);
        assert_eq!(
            pairs,
            vec![(
                String::from("custom/bracketed-model[1m]"),
                Some(ThinkingLevel::High)
            )]
        );
        assert_eq!(result.diagnostics, Vec::new());
    }

    #[test]
    fn fuzzy_resolution_prefers_the_lowest_rank() {
        // Upstream model-resolver.test.ts: "fuzzy matches prefer the lowest rank".
        let mut catalog = Vec::new();
        for (id, rank) in [
            ("qwen3.8-27b", None),
            ("unsloth/Qwen3.8-27B-GGUF:Q4_K_M", Some(2.0)),
            ("z-lab/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M", Some(3.0)),
        ] {
            let mut model = scope_model("llama.cpp", id);
            model.rank = rank;
            catalog.push(model);
        }
        let usable = |_provider: &str| true;
        let result = resolve_reference("qwen3.8", None, &catalog, &usable);
        let ReferenceResult::Resolved { model, .. } = result else {
            panic!("qwen3.8 did not resolve");
        };
        assert_eq!(model.id, "qwen3.8-27b");

        // Upstream: "rank orders fuzzy matches inside an explicit provider".
        let scoped = resolve_reference("27b", Some("llama.cpp"), &catalog, &usable);
        let ReferenceResult::Resolved {
            model: scoped_model,
            ..
        } = scoped
        else {
            panic!("27b did not resolve");
        };
        assert_eq!(scoped_model.id, "qwen3.8-27b");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn find_initial_model_ignores_an_unauthenticated_saved_default() {
        // Upstream model-resolver.test.ts: "findInitialModel ignores an
        // unauthenticated saved default".
        let definition = || FauxModelDefinition {
            id: String::from("deepseek-v4-flash"),
            name: None,
            reasoning: true,
            context_window: 128_000,
            max_tokens: 8192,
            input: None,
            rank: None,
            label: None,
        };
        let deepseek = faux_provider(FauxOptions {
            provider: Some(String::from("deepseek")),
            models: vec![definition()],
            auth: Some(false),
            ..FauxOptions::default()
        })
        .expect("deepseek provider");
        let spark = faux_provider(FauxOptions {
            provider: Some(String::from("spark-two")),
            models: vec![definition()],
            ..FauxOptions::default()
        })
        .expect("spark-two provider");
        let models = create_models(CreateModelsOptions::default());
        models.set_provider(deepseek.provider);
        models.set_provider(spark.provider);
        let model = find_initial_model(&models, Some("deepseek"), Some("deepseek-v4-flash"))
            .await
            .expect("model")
            .expect("some");
        assert_eq!(model.provider.as_str(), "spark-two");
        assert_eq!(model.id, "deepseek-v4-flash");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn find_initial_model_uses_first_available_model() {
        let models = models();
        let model = find_initial_model(&models, None, None)
            .await
            .expect("model")
            .expect("some");
        assert_eq!(model.provider.as_str(), "faux");
        assert_eq!(model.id, "faux-1");
    }
}
