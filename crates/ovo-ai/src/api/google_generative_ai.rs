// Ported from earendil-works/pi packages/ai/src/api/google-generative-ai.ts (MIT).
//! The `google-generative-ai` adapter (upstream `api/google-generative-ai.ts`).
//!
//! [`build_request`](crate::api::google_generative_ai::build_request) ports
//! `buildParams` and `createClient`: pi's
//! `GenerateContentParameters` (what `onPayload` sees) plus url and headers.
//! The `@google/genai` SDK transformation that turns the params into the
//! wire body lives in [`crate::api::google_shared::wire`] and applies after
//! any `onPayload` replacement, exactly like the SDK applies it to the
//! hook's output. The streaming side lives in the `stream` module
//! (feature `http`).

use serde_json::{Map, Value};

use super::google_shared::{
    GoogleThinking, build_params, get_google_budget, resolve_google_thinking_level,
    to_google_thinking_level, uses_google_thinking_level, wire,
};
use crate::options::{SimpleStreamOptions, StreamOptions};
use crate::transcript::TranscriptContext;
use crate::types::model::Model;

/// The api identifier this adapter serves.
pub const API: &str = "google-generative-ai";

/// `GoogleOptions` — `StreamOptions` plus the google-specific fields.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct GoogleOptions {
    /// The underlying `StreamOptions`.
    pub base: StreamOptions,
    /// `toolChoice`.
    pub tool_choice: Option<String>,
    /// `thinking` — `streamSimple` resolves it; `stream` callers set it.
    pub thinking: Option<GoogleThinking>,
}

impl std::fmt::Debug for GoogleOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GoogleOptions")
            .field("base", &self.base)
            .field("tool_choice", &self.tool_choice)
            .finish_non_exhaustive()
    }
}

impl GoogleOptions {
    /// `streamSimple`'s option resolution: the clamped level becomes a
    /// `thinkingLevel` or a `thinkingBudget`, or thinking is disabled.
    ///
    /// # Errors
    /// Upstream's unsupported thinking-level mapping error.
    pub fn from_simple(
        model: &Model,
        context: &TranscriptContext,
        options: &SimpleStreamOptions,
    ) -> Result<Self, String> {
        let base = crate::options::build_base_options(model, context, Some(options), None);
        let tool_choice = options.tool_choice.as_ref().map(|choice| {
            match choice {
                crate::types::tool::ToolChoice::Auto => "auto",
                crate::types::tool::ToolChoice::None => "none",
            }
            .to_owned()
        });
        let disabled = || GoogleThinking {
            enabled: false,
            budget_tokens: None,
            level: None,
        };
        let Some(reasoning) = options.reasoning else {
            return Ok(Self {
                base,
                tool_choice,
                thinking: Some(disabled()),
                ..Self::default()
            });
        };
        let clamped = crate::cost::clamp_thinking_level(model, reasoning.into());
        let Some(level) = clamped.thinking() else {
            return Ok(Self {
                base,
                tool_choice,
                thinking: Some(disabled()),
                ..Self::default()
            });
        };
        let resolved = resolve_google_thinking_level(model, level);
        let thinking = match resolved {
            Ok(resolved) if uses_google_thinking_level(model) => GoogleThinking {
                enabled: true,
                budget_tokens: None,
                level: Some(to_google_thinking_level(resolved)),
            },
            Ok(resolved) => GoogleThinking {
                enabled: true,
                budget_tokens: Some(get_google_budget(
                    model,
                    resolved,
                    options.thinking_budgets.as_ref(),
                )),
                level: None,
            },
            Err(error) => return Err(error),
        };
        Ok(Self {
            base,
            tool_choice,
            thinking: Some(thinking),
            ..Self::default()
        })
    }
}

/// One request to `streamGenerateContent`, ready to send.
#[derive(Clone, PartialEq, Eq)]
pub struct GoogleRequest {
    /// The url without the model path: `<baseUrl>` — the full url is
    /// `<url>/<modelPath>:streamGenerateContent?alt=sse` once the
    /// post-`onPayload` params fix the path.
    pub url_base: String,
    /// Request headers after pi's merge plus the SDK's additions.
    pub headers: Map<String, Value>,
    /// pi's `GenerateContentParameters` — `onPayload` sees and may replace
    /// these before the SDK transformation.
    pub params: Map<String, Value>,
}

impl std::fmt::Debug for GoogleRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GoogleRequest")
            .field("url_base", &self.url_base)
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .field("params", &self.params.keys().collect::<Vec<_>>())
            .finish()
    }
}

/// `buildParams` + `createClient` for the Gemini Developer API.
///
/// # Errors
/// Upstream's errors: an aborted signal, a strict-sampling failure, an
/// unsupported thinking-level mapping surfaced during tool conversion.
pub fn build_request(
    model: &Model,
    context: &TranscriptContext,
    options: &GoogleOptions,
) -> Result<GoogleRequest, String> {
    let params = build_params(
        model,
        context,
        &options.base,
        options.tool_choice.as_deref(),
        options.thinking.as_ref(),
    )?;
    // `createClient`: a custom `baseUrl` already carries the api version,
    // so the SDK appends nothing (`apiVersion: ""`); the default host gets
    // the SDK's `v1`.
    let url_base = if model.base_url.trim().is_empty() {
        String::from("https://generativelanguage.googleapis.com/v1")
    } else {
        model.base_url.trim_end_matches('/').to_owned()
    };
    let headers = request_headers(model, &options.base);
    Ok(GoogleRequest {
        url_base,
        headers,
        params,
    })
}

/// pi's merged headers plus the SDK's: `content-type` and the
/// `x-goog-api-key` auth header (which yields to a caller-set one, like
/// `addKeyHeader`).
fn request_headers(model: &Model, base: &StreamOptions) -> Map<String, Value> {
    let target = crate::identity::ClientIdentityTarget {
        provider: model.provider.as_str().to_owned(),
        base_url: model.base_url.clone(),
    };
    let mut identity = Map::new();
    for (name, value) in crate::identity::get_identity_headers(
        &target,
        base.identity.as_ref(),
        crate::identity::OVO_PRODUCT,
        crate::identity::OVO_VERSION,
    ) {
        identity.insert(name, Value::from(value));
    }
    let mut merged = crate::http::headers::provider_headers_to_record(&[
        Some(&identity),
        model.headers.as_ref(),
        base.headers.as_ref(),
    ])
    .unwrap_or_default();
    merged.insert("content-type".into(), Value::from("application/json"));
    let api_key = base
        .api_key
        .as_ref()
        .map_or_default(secrecy::ExposeSecret::expose_secret);
    let key_present = merged
        .keys()
        .any(|name| name.eq_ignore_ascii_case("x-goog-api-key"));
    if !api_key.is_empty() && !key_present {
        merged.insert("x-goog-api-key".into(), Value::from(api_key));
    }
    merged
}

/// The full url and wire body for the post-`onPayload` params: the SDK
/// transformation plus the path assembly (`<base>/<modelPath>`
/// `:streamGenerateContent?alt=sse`).
///
/// # Errors
/// The converter errors for misplaced fields or an invalid model.
pub fn wire_request(url_base: &str, params: &Value) -> Result<(String, Vec<u8>), String> {
    let transformed = wire::transform(params, wire::Variant::Mldev)?;
    let url = super::google_shared::stream_generate_content_url(url_base, &transformed.model_path);
    Ok((url, transformed.body))
}

#[cfg(feature = "http")]
mod stream {
    use std::sync::Arc;
    use std::sync::atomic::AtomicU64;

    use serde_json::Value;

    use super::{GoogleOptions, build_request, wire_request};
    use crate::api::stream_support::{STREAM_CAPACITY, finish_provider, initial_message};
    use crate::http::client::HttpClient;
    use crate::options::{SimpleStreamOptions, StreamOptions};
    use crate::provider::ChatApi;
    use crate::stream::AssistantStream;
    use crate::stream::publication::ProviderFailure;
    use crate::transcript::TranscriptContext;
    use crate::types::model::Model;

    /// The `google-generative-ai` chat API.
    ///
    /// The tool-call id counter is per instance (deviation in the design,
    /// accepted in owner review 1): upstream shares one counter per
    /// process, but the ids are opaque unique strings either way.
    #[derive(Clone, Debug)]
    pub struct GoogleGenerativeAiApi {
        http: Arc<HttpClient>,
        tool_counter: Arc<AtomicU64>,
    }

    impl GoogleGenerativeAiApi {
        /// An adapter sending requests through the shared `http` pool.
        #[must_use]
        pub fn new(http: Arc<HttpClient>) -> Self {
            Self {
                http,
                tool_counter: Arc::new(AtomicU64::new(0)),
            }
        }

        /// `stream` with the google-specific options.
        #[must_use]
        pub fn stream_with(
            &self,
            model: &Model,
            context: TranscriptContext,
            options: GoogleOptions,
        ) -> AssistantStream {
            let base = initial_message(model);
            let model = model.clone();
            let http = Arc::clone(&self.http);
            let tool_counter = Arc::clone(&self.tool_counter);
            let fallback = base.clone();
            AssistantStream::spawn(base, STREAM_CAPACITY, move |mut sender| async move {
                let signal = options.base.signal.clone().unwrap_or_default();
                let outcome = run(
                    &http,
                    tool_counter.as_ref(),
                    &model,
                    &context,
                    &options,
                    &mut sender,
                )
                .await;
                finish_provider(sender, outcome, signal.is_cancelled()).await;
            })
            .unwrap_or_else(|error| AssistantStream::failed(fallback, error.to_string()))
        }
    }

    impl ChatApi for GoogleGenerativeAiApi {
        fn stream(
            &self,
            model: &Model,
            context: TranscriptContext,
            options: StreamOptions,
        ) -> AssistantStream {
            let options = GoogleOptions {
                base: options,
                ..GoogleOptions::default()
            };
            self.stream_with(model, context, options)
        }

        /// `streamSimple`: the simple reasoning level clamped to the model.
        fn stream_simple(
            &self,
            model: &Model,
            context: TranscriptContext,
            options: SimpleStreamOptions,
        ) -> AssistantStream {
            let options = match GoogleOptions::from_simple(model, &context, &options) {
                Ok(options) => options,
                Err(error) => return AssistantStream::failed(initial_message(model), error),
            };
            self.stream_with(model, context, options)
        }
    }

    /// Build the request and hand it to the shared fold; the error string
    /// is the message upstream's `catch` records.
    async fn run(
        http: &Arc<HttpClient>,
        tool_counter: &AtomicU64,
        model: &Model,
        context: &TranscriptContext,
        options: &GoogleOptions,
        sender: &mut crate::stream::AssistantStreamSender,
    ) -> Result<crate::stream::DoneReason, ProviderFailure> {
        let base = &options.base;
        if base
            .api_key
            .as_ref()
            .map_or_default(secrecy::ExposeSecret::expose_secret)
            .is_empty()
        {
            return Err(format!("No API key for provider: {}", model.provider).into());
        }
        let signal = base.signal.clone().unwrap_or_default();
        let normalized = crate::transcript::collapse_system_messages(context);
        let request = build_request(model, &normalized, options)?;
        // `onPayload` at upstream's call site: the hook's replacement
        // becomes the params whole (`params = nextParams`).
        let mut params = Value::Object(request.params.clone());
        if let Some(hook) = &base.on_payload
            && let Some(next) = hook(&params, model)
                .await
                .map_err(|error| error.to_string())?
        {
            params = next;
        }
        let (url, body) = wire_request(&request.url_base, &params)?;
        crate::api::google_shared::stream::send_and_fold(
            http,
            crate::api::google_shared::stream::PreparedRequest {
                url: &url,
                headers: &request.headers,
                body,
            },
            crate::api::google_shared::stream::FoldInput {
                model,
                base,
                label: "Google",
                variant: crate::api::google_shared::wire::Variant::Mldev,
                tool_counter,
            },
            &signal,
            sender,
        )
        .await
    }
}

#[cfg(feature = "http")]
pub use stream::GoogleGenerativeAiApi;
