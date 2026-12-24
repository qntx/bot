//! Streaming side of the azure-openai-responses adapter: the adapter's
//! `stream` over the shared Responses event fold.

use std::future::Future;
use std::sync::Arc;

use bytes::Bytes;
use tokio_util::sync::CancellationToken;

use super::{
    AzureEndpointOverrides, AzureOpenAiResponsesOptions, AzureRequest, AzureRequestTarget,
    build_request_with_target, resolve_request_target,
};
use crate::api::openai_responses::shared::{ResponsesState, catch_message, process};
use crate::api::openai_sdk::status_error;
use crate::api::stream_support::{
    STREAM_CAPACITY, closed, finish, initial_message, notify_response, post_json,
};
use crate::auth::env::Env;
use crate::http::client::{HttpClient, SendError};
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
    /// path: capture endpoint and deployment when the future is created, then
    /// build the Responses body, apply `onPayload`, and compose URL and headers.
    ///
    /// # Errors
    /// Upstream's missing-key, endpoint-resolution, request-conversion or
    /// serialization errors.
    pub fn prepare<'a>(
        &'a self,
        model: &'a Model,
        context: &'a TranscriptContext,
        options: &'a AzureOpenAiResponsesOptions,
    ) -> impl Future<Output = Result<AzureRequest, String>> + 'a {
        let target = resolve_request_target(
            model,
            AzureEndpointOverrides::of(options),
            options.base.env.as_ref(),
            self.env.as_ref(),
        );
        async move { build_request_with_target(model, context, options, &target).await }
    }

    /// `stream` with the Azure Responses options.
    #[must_use]
    pub fn stream_with(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: AzureOpenAiResponsesOptions,
    ) -> AssistantStream {
        let target = resolve_request_target(
            model,
            AzureEndpointOverrides::of(&options),
            options.base.env.as_ref(),
            self.env.as_ref(),
        );
        let base = initial_message(model);
        let model = model.clone();
        let api = self.clone();
        let fallback = base.clone();
        AssistantStream::spawn(base, STREAM_CAPACITY, move |mut sender| async move {
            let signal = options.base.signal.clone().unwrap_or_default();
            let outcome = run(
                &api,
                &model,
                &context,
                &options,
                &target,
                &signal,
                &mut sender,
            )
            .await;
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
    target: &AzureRequestTarget,
    signal: &CancellationToken,
    sender: &mut AssistantStreamSender,
) -> Result<DoneReason, String> {
    let prepared = build_request_with_target(model, context, options, target).await?;
    let outcome = send_and_fold(api, model, options, &prepared, signal, sender).await;
    outcome.map_err(|error| {
        crate::auth::redact::redact_key_and_bearer_header_values(
            &error,
            &prepared.headers,
            &["api-key"],
        )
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
    let body = Bytes::from(request.body.clone());
    let sent = post_json(
        &api.http,
        &request.url,
        &body,
        &request.headers,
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
                return Err(message);
            }
            return Err(catch_message(&sdk_error, model));
        }
        Err(SendError::Aborted) => return Err(String::from("Request aborted")),
        Err(error) => return Err(crate::http::error_body::with_cause_detail(&error)),
    };
    notify_response(base, &response, model).await;
    sender.start().await.map_err(|_| closed())?;

    let mut state =
        ResponsesState::without_service_tier_pricing(model, &request.grammar_tool_input_properties);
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
