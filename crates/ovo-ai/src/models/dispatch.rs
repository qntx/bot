//! `Models` dispatch — stream/complete/fetch entry points.

use std::future::Future;
use std::sync::Arc;

use super::auth::RequestParts;
use super::registry::Models;
use crate::models_error::{ModelsError, ModelsErrorCode};
use crate::options::{
    ClassifierOptions, DeferredCancelOptions, DeferredFetchOptions, ImagesOptions, RequestOptions,
    SimpleStreamOptions, StreamOptions, build_base_options,
};
use crate::provider::Provider;
use crate::stream::{AssistantStream, StreamTimingChain};
use crate::transcript::normalize_context;
use crate::types::classifier::{ClassifierContext, ClassifierResult};
use crate::types::context::Context;
use crate::types::deferred::DeferredHandle;
use crate::types::images::{AssistantImages, ImagesContext};
use crate::types::message::AssistantMessage;
use crate::types::model::AnyModel;
use crate::types::model::Model;
use crate::types::model::{ClassifierModel, ImageModel};

/// `lazyStream` — a synchronous stream that runs async setup behind
/// it; setup failures terminate with an error event.
pub(crate) fn lazy_stream(
    model: &Model,
    setup: impl Future<Output = Result<AssistantStream, ModelsError>> + Send + 'static,
    signal: Option<tokio_util::sync::CancellationToken>,
) -> AssistantStream {
    let base = empty_message(model);
    let fallback = base.clone();
    AssistantStream::spawn(base, 16, move |mut sender| async move {
        match setup.await {
            Ok(stream) => {
                AssistantStream::forward(stream, &mut sender).await;
            }
            Err(error) => {
                // lazy.ts: `signal?.aborted ? "aborted" : "error"` — a setup
                // failure under an aborted signal is the aborted terminal.
                let reason = if signal
                    .as_ref()
                    .is_some_and(tokio_util::sync::CancellationToken::is_cancelled)
                {
                    crate::stream::event::ErrorReason::Aborted
                } else {
                    crate::stream::event::ErrorReason::Error
                };
                sender.error(reason, format!("{error}")).await.ok();
            }
        }
    })
    .unwrap_or_else(|error| AssistantStream::failed(fallback, error.to_string()))
}
/// `lazyStream` for an immediate `ModelsError` — upstream's
/// `async () => { throw ... }` setup.
pub(crate) fn lazy_stream_error(model: &Model, message: String) -> AssistantStream {
    lazy_stream(
        model,
        async move { Err(ModelsError::new(ModelsErrorCode::Stream, message)) },
        None,
    )
}
/// An empty `AssistantMessage` skeleton for lazy streams.
fn empty_message(model: &Model) -> AssistantMessage {
    AssistantMessage::empty(model, crate::stream::accumulator::wall_ms())
}
pub(super) fn model_base_url(model: &AnyModel) -> String {
    match model {
        AnyModel::Chat(m) => m.base_url.clone(),
        AnyModel::Image(m) => m.base_url.clone(),
        AnyModel::Classifier(m) => m.base_url.clone(),
    }
}
/// `imageErrorResult` — the never-reject image path.
fn error_images(model: &ImageModel, message: &str) -> AssistantImages {
    AssistantImages {
        api: model.api.clone(),
        provider: model.provider.clone(),
        model: model.id.clone(),
        output: Vec::new(),
        response_id: None,
        usage: None,
        stop_reason: crate::types::images::ImagesStopReason::Error,
        error_message: Some(message.to_owned()),
        timestamp: crate::stream::accumulator::wall_ms(),
    }
}
/// `classifierErrorResult` — the never-reject classifier path.
fn error_classifier(model: &ClassifierModel, message: &str) -> ClassifierResult {
    ClassifierResult {
        api: model.api.clone(),
        provider: model.provider.clone(),
        model: model.id.clone(),
        answers: serde_json::Map::new(),
        usage: None,
        stop_reason: crate::types::classifier::ClassifierStopReason::Error,
        error_message: Some(message.to_owned()),
        timestamp: crate::stream::accumulator::wall_ms(),
    }
}
/// `RequestOptions` view of `StreamOptions` for `apply_auth` — the
/// shared request-side fields (`apiKey`/`headers`/`env`/`identity`/
/// `sessionId`/`transformHeaders`).
fn request_options(options: &StreamOptions) -> RequestOptions {
    RequestOptions {
        api_key: options.api_key.clone(),
        env: options.env.clone(),
        headers: options.headers.clone(),
        identity: options.identity.clone(),
        session_id: options.session_id.clone(),
        signal: options.signal.clone(),
        transform_headers: options.transform_headers.clone(),
        on_response: options.on_response.clone(),
    }
}

impl Models {
    /// Shared `stream`/`streamSimple` scaffold — transcript
    /// normalization, provider lookup, `applyAuth`, and the lazy
    /// stream; `call` assembles the per-flavor request options.
    pub(super) fn stream_chat(
        self: &Arc<Self>,
        model: &Model,
        context: &Context,
        auth_options: Option<RequestOptions>,
        call: impl FnOnce(
            Arc<dyn Provider>,
            Box<Model>,
            crate::transcript::TranscriptContext,
            RequestParts,
        ) -> AssistantStream
        + Send
        + 'static,
    ) -> AssistantStream {
        let transcript = normalize_context(context);
        let model = model.clone();
        let provider = match self.require_provider(&AnyModel::Chat(Box::new(model.clone()))) {
            Ok(p) => p,
            Err(error) => {
                return lazy_stream_error(&model, error.to_string());
            }
        };
        let models = Arc::clone(self);
        let request_model = model.clone();
        let signal = auth_options.as_ref().and_then(|o| o.signal.clone());
        lazy_stream(
            &model,
            async move {
                let (applied_model, parts) = models
                    .apply_auth(
                        provider.as_ref(),
                        &AnyModel::Chat(Box::new(request_model)),
                        auth_options.as_ref(),
                    )
                    .await?;
                let AnyModel::Chat(applied) = applied_model else {
                    return Err(ModelsError::new(
                        ModelsErrorCode::Provider,
                        "not a chat model",
                    ));
                };
                Ok(call(provider, applied, transcript, parts))
            },
            signal,
        )
    }
    /// `stream` — normalize context, resolve auth, delegate.
    #[must_use]
    pub fn stream(
        self: &Arc<Self>,
        model: &Model,
        context: &Context,
        options: Option<StreamOptions>,
    ) -> AssistantStream {
        self.stream_chat(
            model,
            context,
            options.as_ref().map(request_options),
            move |provider, applied, transcript, parts| {
                let mut stream_options = options.unwrap_or_default();
                stream_options.transform_headers = None;
                stream_options.api_key = parts.api_key;
                stream_options.headers = parts.headers;
                stream_options.env = parts.env;
                stream_options.identity = parts.identity;
                provider.stream(&applied, transcript, stream_options)
            },
        )
    }
    /// `complete` — `stream().result()`.
    pub async fn complete(
        self: &Arc<Self>,
        model: &Model,
        context: &Context,
        options: Option<StreamOptions>,
    ) -> AssistantMessage {
        self.stream(model, context, options).result().await
    }
    /// `streamSimple` — simple-options variant of [`Self::stream`]:
    /// `buildBaseOptions` folds `options` into the wire `StreamOptions`.
    #[must_use]
    pub fn stream_simple(
        self: &Arc<Self>,
        model: &Model,
        context: &Context,
        options: Option<SimpleStreamOptions>,
    ) -> AssistantStream {
        let auth_options = options.as_ref().map(|o| request_options(&o.base));
        self.stream_chat(
            model,
            context,
            auth_options,
            move |provider, applied, transcript, parts| {
                let mut base = build_base_options(
                    &applied,
                    &transcript,
                    options.as_ref(),
                    parts
                        .api_key
                        .as_ref()
                        .map(secrecy::ExposeSecret::expose_secret),
                );
                base.headers = parts.headers;
                base.env = parts.env;
                base.identity = parts.identity;
                let mut request_options = options.unwrap_or_default();
                request_options.base = base;
                provider.stream_simple(&applied, transcript, request_options)
            },
        )
    }
    /// `completeSimple` — `streamSimple().result()`.
    pub async fn complete_simple(
        self: &Arc<Self>,
        model: &Model,
        context: &Context,
        options: Option<SimpleStreamOptions>,
    ) -> AssistantMessage {
        self.stream_simple(model, context, options).result().await
    }
    /// `streamDeferred` — select the provider now and resume the response
    /// as a stream.
    ///
    /// The stream keeps that provider, or the lookup error, even when the
    /// registry changes immediately afterwards. Fetch support is checked
    /// before authentication resolves; the same provider resolves
    /// credentials and receives the effective model, headers, identity,
    /// environment, signal and response hook. `wait` is only the provider's
    /// long-poll budget — `Models` never polls automatically.
    #[must_use]
    pub fn stream_deferred(
        self: &Arc<Self>,
        model: &Model,
        handle: &DeferredHandle,
        options: Option<DeferredFetchOptions>,
    ) -> AssistantStream {
        let any_model = AnyModel::Chat(Box::new(model.clone()));
        let provider = self.require_provider(&any_model);
        let models = Arc::clone(self);
        let handle = handle.clone();
        let signal = options
            .as_ref()
            .and_then(|options| options.base.signal.clone());
        let timing = StreamTimingChain::new();
        lazy_stream(
            model,
            async move {
                let provider = provider?;
                if !provider.supports_fetch_deferred() {
                    return Err(ModelsError::new(
                        ModelsErrorCode::Provider,
                        format!(
                            "Provider {} does not support deferred responses",
                            provider.id()
                        ),
                    ));
                }
                let (applied_model, parts) = models
                    .apply_auth(
                        provider.as_ref(),
                        &any_model,
                        options.as_ref().map(|options| &options.base),
                    )
                    .await?;
                let AnyModel::Chat(applied) = applied_model else {
                    return Err(ModelsError::new(
                        ModelsErrorCode::Provider,
                        "not a chat model",
                    ));
                };
                let mut fetch_options = options.unwrap_or_default();
                fetch_options.base.api_key = parts.api_key;
                fetch_options.base.headers = parts.headers;
                fetch_options.base.env = parts.env;
                fetch_options.base.identity = parts.identity;
                fetch_options.base.transform_headers = None;
                provider
                    .fetch_deferred(&applied, &handle, fetch_options, timing)
                    .ok_or_else(|| {
                        ModelsError::new(
                            ModelsErrorCode::Provider,
                            format!(
                                "Provider {} does not support deferred responses",
                                applied.provider
                            ),
                        )
                    })
            },
            signal,
        )
    }

    /// `fetchDeferred` — `streamDeferred().result()`.
    ///
    /// The provider is selected when the returned future is first polled,
    /// not when it is created: replacing the provider in the registry before
    /// then means the replacement handles the fetch. Fetch support is
    /// checked before authentication resolves, the same provider resolves
    /// credentials and receives the dispatch, and `Models` never polls
    /// automatically.
    pub async fn fetch_deferred(
        self: &Arc<Self>,
        model: &Model,
        handle: &DeferredHandle,
        options: Option<DeferredFetchOptions>,
    ) -> AssistantMessage {
        self.stream_deferred(model, handle, options).result().await
    }

    /// `cancelDeferred` — cancel a deferred response by handle.
    ///
    /// The provider is selected when the returned future is first polled:
    /// replacing the provider in the registry before then means the
    /// replacement receives the cancellation. Cancel support is checked
    /// before authentication resolves, and the same provider resolves
    /// credentials and receives the dispatch.
    ///
    /// # Errors
    /// [`ModelsError`] when the provider or auth resolution does not support
    /// or permit the cancellation.
    pub async fn cancel_deferred(
        self: &Arc<Self>,
        model: &Model,
        handle: &DeferredHandle,
        options: Option<DeferredCancelOptions>,
    ) -> Result<(), ModelsError> {
        let any_model = AnyModel::Chat(Box::new(model.clone()));
        let provider = self.require_provider(&any_model)?;
        if !provider.supports_cancel_deferred() {
            return Err(ModelsError::new(
                ModelsErrorCode::Provider,
                format!(
                    "Provider {} does not support deferred responses",
                    model.provider
                ),
            ));
        }
        let (applied_model, parts) = self
            .apply_auth(provider.as_ref(), &any_model, options.as_ref())
            .await?;
        let AnyModel::Chat(applied) = applied_model else {
            return Err(ModelsError::new(
                ModelsErrorCode::Provider,
                "not a chat model",
            ));
        };
        let mut cancel_options = options.unwrap_or_default();
        cancel_options.api_key = parts.api_key;
        cancel_options.headers = parts.headers;
        cancel_options.env = parts.env;
        cancel_options.identity = parts.identity;
        cancel_options.transform_headers = None;
        provider
            .cancel_deferred(&applied, handle, cancel_options)
            .ok_or_else(|| {
                ModelsError::new(
                    ModelsErrorCode::Provider,
                    format!(
                        "Provider {} does not support deferred responses",
                        applied.provider
                    ),
                )
            })?
            .await
    }

    /// `generateImages` — image generation through the provider.
    ///
    /// # Errors
    /// Never rejects: upstream resolves `imageErrorResult` on a missing
    /// provider, unsupported api, or dispatch error.
    pub async fn generate_images(
        self: &Arc<Self>,
        model: &ImageModel,
        context: &ImagesContext,
        options: Option<ImagesOptions>,
    ) -> AssistantImages {
        let any = AnyModel::Image(model.clone());
        let Some(provider) = self.get_provider(model.provider.as_str()) else {
            return error_images(model, &format!("Unknown provider: {}", model.provider));
        };
        let parts = self
            .apply_auth(provider.as_ref(), &any, options.as_ref())
            .await;
        let parts = match parts {
            Ok((_, parts)) => parts,
            Err(error) => {
                return error_images(model, &error.to_string());
            }
        };
        let mut image_options = options.unwrap_or_default();
        image_options.api_key = parts.api_key;
        image_options.headers = parts.headers;
        image_options.env = parts.env;
        image_options.identity = parts.identity;
        let Some(future) = provider.generate_images(model, context.clone(), image_options) else {
            return error_images(
                model,
                &format!(
                    "Provider {} has no image API implementation for \"{}\"",
                    model.provider, model.api
                ),
            );
        };
        future.await
    }
    /// `classify` — structured classification through the provider.
    ///
    /// # Errors
    /// Never rejects: upstream resolves `classifierErrorResult` on a
    /// missing provider, unsupported api, or dispatch error.
    pub async fn classify(
        self: &Arc<Self>,
        model: &ClassifierModel,
        context: &ClassifierContext,
        options: Option<ClassifierOptions>,
    ) -> ClassifierResult {
        let any = AnyModel::Classifier(model.clone());
        let Some(provider) = self.get_provider(model.provider.as_str()) else {
            return error_classifier(model, &format!("Unknown provider: {}", model.provider));
        };
        let parts = self
            .apply_auth(provider.as_ref(), &any, options.as_ref())
            .await;
        let parts = match parts {
            Ok((_, parts)) => parts,
            Err(error) => {
                return error_classifier(model, &error.to_string());
            }
        };
        let mut classifier_options = options.unwrap_or_default();
        classifier_options.api_key = parts.api_key;
        classifier_options.headers = parts.headers;
        classifier_options.env = parts.env;
        classifier_options.identity = parts.identity;
        let Some(future) = provider.classify(model, context.clone(), classifier_options) else {
            return error_classifier(
                model,
                &format!(
                    "Provider {} has no classifier API implementation for \"{}\"",
                    model.provider, model.api
                ),
            );
        };
        future.await
    }
}
