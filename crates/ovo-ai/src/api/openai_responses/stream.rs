//! Streaming side of the openai-responses adapter: the adapter's `stream`
//! (`openai-responses.ts`) over the shared Responses event fold.

use std::sync::Arc;

use bytes::Bytes;
use tokio_util::sync::CancellationToken;

use super::shared::{ResponsesState, catch_message, format_error, process};
use super::{OpenAiResponsesOptions, configuration_update_effort, prepare_request};
use crate::api::openai_sdk::{SdkError, status_error};
use crate::api::stream_support::{
    STREAM_CAPACITY, begin_request, closed, finish, initial_message, notify_response, post_json,
};
use crate::http::client::{HttpClient, SendError};
use crate::http::error_body::normalize_provider_error;
use crate::options::{SimpleStreamOptions, StreamOptions};
use crate::provider::ChatApi;
use crate::stream::{AssistantStream, AssistantStreamSender, DoneReason};
use crate::transcript::TranscriptContext;
use crate::types::content::StopReason;
use crate::types::model::Model;

/// Where Sign in with `ChatGPT` users check their usage.
const CHATGPT_USAGE_HINT: &str = "\nCheck your ChatGPT usage: https://chatgpt.com/settings/usage";

/// Shown when a `ChatGPT` workspace's per-user limit is reached.
const CHATGPT_WORKSPACE_LIMIT_HINT: &str = "\nYou've reached your ChatGPT workspace's usage limit. Ask your workspace admin to increase it at admin.openai.com → Workspace → Usage limits.";

/// The `openai-responses` chat API.
///
/// HTTP usage hints depend on the original formatted SDK error, including
/// the normalized body limit. Masking a visible usage code preserves its
/// hint. Shortening other fields cannot make a hidden code select a hint.
#[derive(Clone, Debug)]
pub struct OpenAiResponsesApi {
    http: Arc<HttpClient>,
}

impl OpenAiResponsesApi {
    /// An adapter sending requests through the shared `http` pool.
    #[must_use]
    pub const fn new(http: Arc<HttpClient>) -> Self {
        Self { http }
    }

    /// `stream` with the Responses options.
    #[must_use]
    pub fn stream_with(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: OpenAiResponsesOptions,
    ) -> AssistantStream {
        let base = initial_message(model);
        let model = model.clone();
        let http = Arc::clone(&self.http);
        let fallback = base.clone();
        AssistantStream::spawn(base, STREAM_CAPACITY, move |mut sender| async move {
            let signal = options.base.signal.clone().unwrap_or_default();
            let outcome = run(&http, &model, &context, &options, &signal, &mut sender).await;
            finish(sender, outcome, signal.is_cancelled()).await;
        })
        .unwrap_or_else(|error| AssistantStream::failed(fallback, error.to_string()))
    }
}

impl ChatApi for OpenAiResponsesApi {
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        let options = OpenAiResponsesOptions {
            base: options,
            ..OpenAiResponsesOptions::default()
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
        let options = OpenAiResponsesOptions::from_simple(model, &context, &options);
        self.stream_with(model, context, options)
    }
}

/// Send the request and process the events; the error string is the
/// message upstream's `catch` records.
async fn run(
    http: &HttpClient,
    model: &Model,
    context: &TranscriptContext,
    options: &OpenAiResponsesOptions,
    signal: &CancellationToken,
    sender: &mut AssistantStreamSender,
) -> Result<DoneReason, String> {
    let base = &options.base;
    let setup = prepare_request(model, context, options)?;
    let effort = configuration_update_effort(model, options);
    begin_request(sender, &setup.headers, effort).await?;
    let request = setup.build(model, options)?;
    let body = crate::api::stream_support::on_payload_body(
        base,
        &serde_json::Value::Object(request.params.clone()),
        &request.body,
        model,
        crate::api::stream_support::PayloadMerge::ReplaceReadingStream,
        None,
    )
    .await?;
    let body = Bytes::from(body);
    let sent = post_json(
        http,
        &request.url,
        &body,
        crate::http::client::PostHeaders {
            pairs: &crate::api::stream_support::header_pairs(&request.headers),
            redactor: Some(sender.redactor_mut()),
        },
        base,
        signal,
        model,
    )
    .await;
    let response = match sent {
        Ok(response) => response,
        // `retryProviderRequest` replaces any failure of an aborted request.
        Err(_) if signal.is_cancelled() => return Err(String::from("Request aborted")),
        Err(SendError::Provider(error)) => {
            let sdk_error = status_error(&error);
            if let Some(message) =
                crate::http::client::retry_delay_cap_error_message(&error, &sdk_error.message)
            {
                return Err(with_usage_limit_hint(message));
            }
            let hint = status_usage_limit_hint(&sdk_error, model);
            let mut message = catch_message(&sdk_error, model, sender.redactor());
            message.push_str(hint);
            return Err(message);
        }
        Err(SendError::Aborted) => return Err(String::from("Request aborted")),
        Err(error) => return Err(crate::http::error_body::with_cause_detail(&error)),
    };
    notify_response(base, &response, model).await;
    sender.start().await.map_err(|_| closed())?;

    let mut state = ResponsesState::new(
        model,
        &request.grammar_tool_input_properties,
        options.service_tier,
    );
    process(&mut state, response, signal, sender, base)
        .await
        .map_err(with_usage_limit_hint)?;
    if signal.is_cancelled() {
        return Err(String::from("Request was aborted"));
    }
    match state.stop_reason {
        StopReason::Pending => Err(String::from(
            "OpenAI Responses stream ended without a stop reason",
        )),
        StopReason::Aborted | StopReason::Error => Err(state
            .error_message
            .unwrap_or_else(|| String::from("An unknown error occurred"))),
        StopReason::Length => Ok(DoneReason::Length),
        StopReason::ToolUse => Ok(DoneReason::ToolUse),
        StopReason::Stop | StopReason::Deferred => Ok(DoneReason::Stop),
    }
    .map_err(with_usage_limit_hint)
}

// Even with unrelated credentials, withholding deep escapes can move a
// usage code inside the display limit. Only the original rendering counts.
fn status_usage_limit_hint(error: &SdkError, model: &Model) -> &'static str {
    let fields = serde_json::json!({"status": error.status, "error": error.error});
    let original = normalize_provider_error(&error.message, Some(&fields));
    usage_limit_hint(&format_error(&original, model))
}

fn with_usage_limit_hint(mut message: String) -> String {
    message.push_str(usage_limit_hint(&message));
    message
}

/// The hint pi appends when Sign in with `ChatGPT` hits a usage limit
/// shared with other apps or set by a workspace admin.
fn usage_limit_hint(message: &str) -> &'static str {
    if message.contains("subscription_sharing_usage_limit_exceeded") {
        CHATGPT_USAGE_HINT
    } else if message.contains("subscription_sharing_workplace_individual_usage_limit_exceeded") {
        CHATGPT_WORKSPACE_LIMIT_HINT
    } else {
        ""
    }
}
