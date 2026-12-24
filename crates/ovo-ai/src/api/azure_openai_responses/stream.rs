//! Streaming side of the azure-openai-responses adapter: the adapter's
//! `stream` over the shared Responses event fold.

use std::sync::Arc;

use bytes::Bytes;
use tokio_util::sync::CancellationToken;

use super::{AzureOpenAiResponsesOptions, AzureRequest, build_request};
use crate::api::openai_responses::shared::{ResponsesState, catch_message, process};
use crate::api::openai_sdk::status_error;
use crate::api::stream_support::{
    STREAM_CAPACITY, closed, finish, header_pairs, initial_message, notify_response,
    request_policy,
};
use crate::auth::env::Env;
use crate::http::client::{HttpClient, SendError};
use crate::http::retry::jitter;
use crate::options::{SimpleStreamOptions, StreamOptions};
use crate::provider::ChatApi;
use crate::stream::{AssistantStream, AssistantStreamSender, DoneReason};
use crate::transcript::TranscriptContext;
use crate::types::content::StopReason;
use crate::types::model::Model;

/// The `azure-openai-responses` chat API.
#[derive(Clone, Debug)]
pub struct AzureOpenAiResponsesApi {
    http: Arc<HttpClient>,
    env: Arc<dyn Env>,
}

impl AzureOpenAiResponsesApi {
    /// An adapter sending requests through the shared `http` pool, with
    /// `env` as the injected ambient environment.
    #[must_use]
    pub fn new(http: Arc<HttpClient>, env: Arc<dyn Env>) -> Self {
        Self { http, env }
    }

    /// Prepare one streaming request through the single production assembly
    /// path: resolve endpoint and deployment, build the Responses body,
    /// apply `onPayload`, and compose URL and headers.
    ///
    /// # Errors
    /// Upstream's missing-key, endpoint-resolution, request-conversion or
    /// serialization errors.
    pub async fn prepare(
        &self,
        model: &Model,
        context: &TranscriptContext,
        options: &AzureOpenAiResponsesOptions,
    ) -> Result<AzureRequest, String> {
        build_request(model, context, options, self.env.as_ref()).await
    }

    /// `stream` with the Azure Responses options.
    #[must_use]
    pub fn stream_with(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: AzureOpenAiResponsesOptions,
    ) -> AssistantStream {
        let base = initial_message(model);
        let model = model.clone();
        let api = self.clone();
        let fallback = base.clone();
        AssistantStream::spawn(base, STREAM_CAPACITY, move |mut sender| async move {
            let signal = options.base.signal.clone().unwrap_or_default();
            let outcome = run(&api, &model, &context, &options, &signal, &mut sender).await;
            finish(sender, outcome, signal.is_cancelled()).await;
        })
        .unwrap_or_else(|error| AssistantStream::failed(fallback, error.to_string()))
    }
}

impl ChatApi for AzureOpenAiResponsesApi {
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        let options = AzureOpenAiResponsesOptions {
            base: options,
            ..AzureOpenAiResponsesOptions::default()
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
        let options = AzureOpenAiResponsesOptions::from_simple(model, &context, &options);
        self.stream_with(model, context, options)
    }
}

/// Prepare the request and process the events; credential-bearing header
/// values are redacted from provider-controlled error text.
async fn run(
    api: &AzureOpenAiResponsesApi,
    model: &Model,
    context: &TranscriptContext,
    options: &AzureOpenAiResponsesOptions,
    signal: &CancellationToken,
    sender: &mut AssistantStreamSender,
) -> Result<DoneReason, String> {
    let prepared = api.prepare(model, context, options).await?;
    let outcome = send_and_fold(api, model, options, &prepared, signal, sender).await;
    outcome.map_err(|error| {
        crate::auth::redact::redact_api_key_and_bearer_header_values(&error, &prepared.headers)
    })
}

/// Send the request and process the events; the error string is the
/// message upstream's `catch` records.
async fn send_and_fold(
    api: &AzureOpenAiResponsesApi,
    model: &Model,
    options: &AzureOpenAiResponsesOptions,
    request: &AzureRequest,
    signal: &CancellationToken,
    sender: &mut AssistantStreamSender,
) -> Result<DoneReason, String> {
    let base = &options.base;
    let sent = api
        .http
        .post_json(
            &request.url,
            &Bytes::from(request.body.clone()),
            &header_pairs(&request.headers),
            &request_policy(base),
            signal,
            &jitter,
        )
        .await;
    let response = match sent {
        Ok(response) => response,
        // `retryProviderRequest` replaces any failure of an aborted request.
        Err(_) if signal.is_cancelled() => return Err(String::from("Request aborted")),
        Err(SendError::Provider(error)) => {
            return Err(catch_message(&status_error(&error), model));
        }
        Err(SendError::Aborted) => return Err(String::from("Request aborted")),
        Err(error) => return Err(crate::http::error_body::with_cause_detail(&error)),
    };
    notify_response(base, &response, model).await;
    sender.start().await.map_err(|_| closed())?;

    let mut state = ResponsesState::new(model, &request.grammar_tool_input_properties, None);
    process(&mut state, response, signal, sender, base).await?;
    if signal.is_cancelled() {
        return Err(String::from("Request was aborted"));
    }
    match state.stop_reason {
        StopReason::Pending => Err(String::from(
            "Azure OpenAI Responses stream ended without a stop reason",
        )),
        StopReason::Aborted | StopReason::Error => Err(state
            .error_message
            .unwrap_or_else(|| String::from("An unknown error occurred"))),
        StopReason::Length => Ok(DoneReason::Length),
        StopReason::ToolUse => Ok(DoneReason::ToolUse),
        StopReason::Stop | StopReason::Deferred => Ok(DoneReason::Stop),
    }
}
