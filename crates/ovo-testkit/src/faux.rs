//! `providers/faux.ts` — the scripted test provider.
//!
//! Streams queued `AssistantMessage` responses through the typed
//! event API with chunked deltas, optional pacing, usage estimation,
//! per-`sessionId` prompt-cache accounting, abort handling, and
//! deferred handles. No `http` feature needed.

use std::collections::{BTreeMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Wall-clock milliseconds — ovo-ai keeps its own `pub(crate)` copy;
/// a timestamp for tests needs no shared implementation.
fn wall_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

use ovo_ai::auth::resolve::ApiKeyAuth;
use ovo_ai::models_error::ModelsError;
use ovo_ai::options::{SimpleStreamOptions, StreamOptions};
use ovo_ai::provider::{
    ApiDispatch, ChatApi, Provider, ProviderAuth, ProviderSpec, create_provider,
};
use ovo_ai::stream::{AssistantStream, StreamTimingChain};
use ovo_ai::transcript::TranscriptContext;
use ovo_ai::types::content::{
    AssistantContentBlock, ImageContent, StopReason, TextContent, ThinkingContent, ToolCall,
    UserContentBlock,
};
use ovo_ai::types::deferred::DeferredHandle;
use ovo_ai::types::message::{AssistantMessage, Message, ToolResultMessage};
use ovo_ai::types::model::{AnyModel, Model};
use ovo_ai::types::usage::{Usage, UsageCost};
use serde_json::{Map, Value};

const DEFAULT_API: &str = "faux";
const DEFAULT_PROVIDER: &str = "faux";
const DEFAULT_MODEL_ID: &str = "faux-1";
const DEFAULT_MODEL_NAME: &str = "Faux Model";
const DEFAULT_BASE_URL: &str = "http://localhost:0";
const DEFAULT_MIN_TOKEN_SIZE: u32 = 3;
const DEFAULT_MAX_TOKEN_SIZE: u32 = 5;
const ABORTED_MESSAGE: &str = "Request was aborted";

/// The future a `FauxResponseFactory` returns; `Err` is the factory
/// throwing upstream (`error instanceof Error ? error.message : String`).
pub type FauxResponseFactoryFuture =
    Pin<Box<dyn Future<Output = Result<AssistantMessage, String>> + Send>>;

/// `FauxResponseFactory` — `(context, options, state, model) -> message`.
pub type FauxResponseFactory = Box<
    dyn Fn(
            &TranscriptContext,
            &SimpleStreamOptions,
            &FauxState,
            &Model,
        ) -> FauxResponseFactoryFuture
        + Send
        + Sync,
>;

/// `FauxResponseStep` — a fixed message or a factory that sees the
/// request context/options/state.
pub enum FauxResponseStep {
    /// A fixed assistant message.
    Message(Box<AssistantMessage>),
    /// `(context, options, state, model) -> message`.
    Factory(FauxResponseFactory),
}

/// `FauxProviderState` — observable counters.
#[derive(Clone, Debug, Default)]
pub struct FauxState {
    /// `callCount`.
    pub call_count: usize,
    /// `deferredFetchCount`.
    pub deferred_fetch_count: usize,
    /// `cancelledDeferred`.
    pub cancelled_deferred: Vec<DeferredHandle>,
}

/// `FauxModelDefinition` — `RegisterFauxProviderOptions.models`.
#[derive(Clone, Debug)]
pub struct FauxModelDefinition {
    /// `id`.
    pub id: String,
    /// `name` (default `id`).
    pub name: Option<String>,
    /// `reasoning`.
    pub reasoning: bool,
    /// `contextWindow`.
    pub context_window: u64,
    /// `maxTokens`.
    pub max_tokens: u64,
    /// `input` — default `["text", "image"]` upstream.
    pub input: Option<Vec<ovo_ai::types::model::ModelInputModality>>,
    /// `rank`.
    pub rank: Option<f64>,
    /// `label`.
    pub label: Option<String>,
}

/// `RegisterFauxProviderOptions.tokenSize` — chunk size bounds in
/// estimated tokens; each chunk is `size * 4` UTF-16 units.
#[derive(Clone, Copy, Debug, Default)]
pub struct FauxTokenSize {
    /// `tokenSize.min` (default 3, clamped ≥1 and ≤max).
    pub min: Option<u32>,
    /// `tokenSize.max` (default 5).
    pub max: Option<u32>,
}

/// `RegisterFauxProviderOptions.deferred`.
#[derive(Clone, Copy, Debug, Default)]
pub struct FauxDeferredOptions {
    /// Number of fetches that return the original handle before the
    /// scripted response becomes ready.
    pub pending_fetches: usize,
    /// `pollAfterMs` copied onto each handle.
    pub poll_after_ms: Option<u64>,
}

/// Caller-controlled deferred handle IDs. Each call supplies the complete
/// ID for one submission; callers exercising deterministic lifecycle behavior
/// return a fresh value every time.
#[derive(Clone)]
pub struct FauxDeferredIdSource {
    source: Arc<dyn Fn() -> String + Send + Sync>,
}

impl FauxDeferredIdSource {
    /// Create an ID source from a synchronous factory.
    #[must_use]
    pub fn new(source: impl Fn() -> String + Send + Sync + 'static) -> Self {
        Self {
            source: Arc::new(source),
        }
    }

    fn next_id(&self) -> String {
        (self.source)()
    }
}

impl std::fmt::Debug for FauxDeferredIdSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FauxDeferredIdSource")
            .finish_non_exhaustive()
    }
}

/// `RegisterFauxProviderOptions`.
#[derive(Debug, Default)]
pub struct FauxOptions {
    /// `api` — random suffix upstream; fixed string here.
    pub api: Option<String>,
    /// `provider`.
    pub provider: Option<String>,
    /// `models`.
    pub models: Vec<FauxModelDefinition>,
    /// Deferred-response lifecycle settings.
    pub deferred: Option<FauxDeferredOptions>,
    /// `tokensPerSecond` — pacing delay `estimateTokens(chunk) / tps`
    /// seconds per chunk; `None`/`<=0` yields to the task queue.
    pub tokens_per_second: Option<f64>,
    /// `tokenSize`.
    pub token_size: Option<FauxTokenSize>,
    /// Whether ambient auth resolves credentials. Defaults to true; `Some(false)`
    /// models a provider registered without configured credentials.
    pub auth: Option<bool>,
    /// Frozen wall clock of the vector environment, upstream `event-stream.ts`'s
    /// `#startedAt` (`AssistantMessageEventStream.#time`): when set, terminal
    /// messages whose timestamp is not before it get `durationMs: 0` — the
    /// deterministic stand-in for the duration a frozen clock measures as zero.
    pub frozen_now_ms: Option<i64>,
    /// Deferred handle IDs. `None` uses faux's ambient fresh-ID source.
    pub deferred_id_source: Option<FauxDeferredIdSource>,
}

/// `fauxAssistantMessage` options.
#[derive(Clone, Debug, Default)]
pub struct FauxMessageOptions {
    /// `stopReason` (default `"stop"`).
    pub stop_reason: Option<StopReason>,
    /// `errorMessage`.
    pub error_message: Option<String>,
    /// `responseId`.
    pub response_id: Option<String>,
    /// `timestamp` (default `Date.now()`).
    pub timestamp: Option<i64>,
}

/// The shared final slot of one deferred response. Resolution is spawned
/// independently of any fetch stream, matching pi's uncancellable promise:
/// dropping or aborting a fetch cannot drop the initialization and replay
/// the scripted step on a later fetch. The slot owns the task handle, so a
/// runtime shutdown or factory panic is itself observed exactly once as a
/// cached error instead of stranding every later fetch.
struct DeferredFinal {
    state: Mutex<DeferredFinalState>,
}

enum DeferredFinalState {
    Empty,
    Resolving(Arc<DeferredResolutionTask>),
    Ready(SharedFinalMessage),
}

struct DeferredResolutionTask {
    join: tokio::sync::Mutex<Option<tokio::task::JoinHandle<AssistantMessage>>>,
    failure: DeferredResolutionFailure,
}

/// Message metadata needed when the resolution task terminates without a
/// scripted result. The error message is constructed only at publication so
/// its timestamp is the first observation of that termination.
struct DeferredResolutionFailure {
    api: String,
    provider: String,
    model_id: String,
}

impl DeferredResolutionFailure {
    fn message(&self) -> AssistantMessage {
        create_error_message(
            "Faux deferred response resolution was interrupted",
            &self.api,
            &self.provider,
            &self.model_id,
        )
    }
}

enum DeferredFinalProgress {
    Resolving(Arc<DeferredResolutionTask>),
    Ready(SharedFinalMessage),
}

type SharedFinalMessage = Arc<Mutex<AssistantMessage>>;

impl DeferredFinal {
    const fn new() -> Self {
        Self {
            state: Mutex::new(DeferredFinalState::Empty),
        }
    }

    /// Start resolution at most once, then wait for the shared terminal.
    /// Concurrent callers share the same task; callers arriving after task
    /// termination publish or reuse exactly one cached message.
    async fn resolve_once(
        self: &Arc<Self>,
        resolution: impl Future<Output = AssistantMessage> + Send + 'static,
        failure: DeferredResolutionFailure,
    ) -> DeferredReady {
        match self.begin_resolution(resolution, failure) {
            DeferredFinalProgress::Ready(shared) => Self::snapshot(&shared),
            DeferredFinalProgress::Resolving(task) => self.wait_task(task).await,
        }
    }

    fn begin_resolution(
        self: &Arc<Self>,
        resolution: impl Future<Output = AssistantMessage> + Send + 'static,
        failure: DeferredResolutionFailure,
    ) -> DeferredFinalProgress {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &*state {
            DeferredFinalState::Ready(shared) => {
                return DeferredFinalProgress::Ready(Arc::clone(shared));
            }
            DeferredFinalState::Resolving(task) => {
                return DeferredFinalProgress::Resolving(Arc::clone(task));
            }
            DeferredFinalState::Empty => {}
        }
        let task = Arc::new(DeferredResolutionTask {
            join: tokio::sync::Mutex::new(Some(tokio::spawn(resolution))),
            failure,
        });
        *state = DeferredFinalState::Resolving(Arc::clone(&task));
        drop(state);
        DeferredFinalProgress::Resolving(task)
    }

    async fn wait_task(self: &Arc<Self>, task: Arc<DeferredResolutionTask>) -> DeferredReady {
        loop {
            if let Some(shared) = self.ready_shared() {
                return Self::snapshot(&shared);
            }
            let mut join = task.join.lock().await;
            if let Some(shared) = self.ready_shared() {
                drop(join);
                return Self::snapshot(&shared);
            }
            let Some(handle) = join.as_mut() else {
                drop(join);
                tokio::task::yield_now().await;
                continue;
            };
            let outcome = handle.await;
            *join = None;
            drop(join);
            let message = outcome.unwrap_or_else(|_| task.failure.message());
            let shared = self.publish_ready(message);
            return Self::snapshot(&shared);
        }
    }

    fn ready_shared(&self) -> Option<SharedFinalMessage> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &*state {
            DeferredFinalState::Ready(shared) => Some(Arc::clone(shared)),
            DeferredFinalState::Empty | DeferredFinalState::Resolving(_) => None,
        }
    }

    fn publish_ready(&self, message: AssistantMessage) -> SharedFinalMessage {
        let shared = Arc::new(Mutex::new(message));
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let DeferredFinalState::Ready(existing) = &*state {
            return Arc::clone(existing);
        }
        *state = DeferredFinalState::Ready(Arc::clone(&shared));
        shared
    }

    fn snapshot(shared: &SharedFinalMessage) -> DeferredReady {
        let message = shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        DeferredReady {
            shared: Arc::clone(shared),
            message,
        }
    }
}

/// Proof that the shared final slot is ready, plus the message snapshot this
/// fetch streams. Terminal timing mutates the shared message so a later
/// fetch sees the duration pi's first terminal wrote onto the shared object.
struct DeferredReady {
    shared: SharedFinalMessage,
    message: AssistantMessage,
}

impl DeferredReady {
    /// Apply pi's object-mutating `durationMs` rule once. Concurrent fetch
    /// streams race here rather than cloning different durations: the first
    /// terminal writes the shared message and later terminals reuse it.
    fn terminal(&self, timing: &StreamTimingChain, frozen_now_ms: Option<i64>) -> AssistantMessage {
        let mut shared = self
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let terminal = stamp_terminal(shared.clone(), timing, frozen_now_ms);
        *shared = terminal.clone();
        terminal
    }
}

/// One deferred response slot — the submission snapshot, lifecycle flags
/// and its single resolved final message.
struct DeferredEntry {
    /// The handle emitted at submission.
    handle: DeferredHandle,
    /// The scripted eventual response step.
    step: Arc<FauxResponseStep>,
    /// The submission transcript.
    context: TranscriptContext,
    /// The submission options with one-shot hooks and signals stripped.
    options: SimpleStreamOptions,
    /// The effective submission model.
    model: Model,
    /// Fetches remaining before the scripted response becomes ready.
    pending_fetches: usize,
    /// Whether cancellation observed this id.
    cancelled: bool,
    /// The one resolution shared by every completed fetch.
    final_response: Arc<DeferredFinal>,
}

impl std::fmt::Debug for DeferredEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeferredEntry")
            .field("handle", &self.handle)
            .field("pending_fetches", &self.pending_fetches)
            .field("cancelled", &self.cancelled)
            .finish_non_exhaustive()
    }
}

/// The resolution inputs shared by fetches once the pending count reaches
/// zero.
struct DeferredResolution {
    /// The scripted eventual response step.
    step: Arc<FauxResponseStep>,
    /// The submission transcript.
    context: TranscriptContext,
    /// The submission options.
    options: SimpleStreamOptions,
    /// The effective submission model.
    model: Model,
    /// The one resolution shared by every completed fetch.
    final_response: Arc<DeferredFinal>,
}

/// One fetch's atomic state transition.
enum DeferredFetch {
    /// Return another pending deferred terminal.
    Pending(DeferredHandle),
    /// Resolve or replay the final response.
    Resolve(Box<DeferredResolution>),
}

/// `FauxProviderHandle` — provider + scripting handles.
pub struct FauxProvider {
    /// `provider` — register via `Models::set_provider`.
    pub provider: Arc<dyn Provider>,
    /// `api`.
    pub api: String,
    models: Vec<Model>,
    first_model: Model,
    /// `state`.
    pub state: Arc<Mutex<FauxState>>,
    /// `responses` queue.
    responses: Arc<Mutex<VecDeque<Arc<FauxResponseStep>>>>,
}

impl std::fmt::Debug for FauxProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FauxProvider")
            .field("api", &self.api)
            .field("models", &self.models)
            .field("state", &self.state)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for FauxResponseStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Message(m) => f.debug_tuple("Message").field(m).finish(),
            Self::Factory(_) => f.debug_tuple("Factory").finish_non_exhaustive(),
        }
    }
}

impl FauxProvider {
    /// `setResponses(responses)` — replace the queue.
    pub fn set_responses(&self, responses: Vec<FauxResponseStep>) {
        *self
            .responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            responses.into_iter().map(Arc::new).collect();
    }

    /// `appendResponses(responses)` — add to the queue.
    pub fn append_responses(&self, responses: Vec<FauxResponseStep>) {
        self.responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .extend(responses.into_iter().map(Arc::new));
    }

    /// `getPendingResponseCount`.
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// The scripted chat models; non-empty by construction.
    #[must_use]
    pub fn models(&self) -> &[Model] {
        &self.models
    }

    /// `getModel()` — the first model; non-empty by construction, never
    /// panics.
    #[must_use]
    pub const fn get_model(&self) -> &Model {
        &self.first_model
    }

    /// `getModel(modelId)`.
    #[must_use]
    pub fn model_by_id(&self, model_id: &str) -> Option<&Model> {
        self.models.iter().find(|model| model.id == model_id)
    }
}

/// `fauxText` — a text block.
#[must_use]
pub fn faux_text(text: &str) -> AssistantContentBlock {
    AssistantContentBlock::Text(TextContent {
        text: text.to_owned(),
        text_signature: None,
    })
}

/// `fauxThinking` — a thinking block.
#[must_use]
pub fn faux_thinking(thinking: &str) -> AssistantContentBlock {
    AssistantContentBlock::Thinking(ThinkingContent {
        thinking: thinking.to_owned(),
        thinking_signature: None,
        redacted: None,
    })
}

/// `fauxToolCall` — a tool call; `id` defaults to `randomId("tool")`.
#[must_use]
pub fn faux_tool_call(
    name: &str,
    arguments: Map<String, Value>,
    id: Option<&str>,
) -> AssistantContentBlock {
    AssistantContentBlock::ToolCall(ToolCall {
        id: id.map_or_else(|| random_id("tool"), str::to_owned),
        name: name.to_owned(),
        arguments,
        thought_signature: None,
        namespace: None,
        arguments_error: None,
    })
}

/// `fauxAssistantMessage(content)` — a scripted response message.
#[must_use]
pub fn faux_assistant_message(content: Vec<AssistantContentBlock>) -> AssistantMessage {
    faux_assistant_message_with(content, &FauxMessageOptions::default())
}

/// `fauxAssistantMessage(content, options)`.
#[must_use]
pub fn faux_assistant_message_with(
    content: Vec<AssistantContentBlock>,
    options: &FauxMessageOptions,
) -> AssistantMessage {
    AssistantMessage {
        content,
        api: ovo_ai::types::api::Api::from(DEFAULT_API),
        provider: ovo_ai::types::api::ProviderId::from(DEFAULT_PROVIDER),
        model: String::from(DEFAULT_MODEL_ID),
        usage: default_usage(),
        stop_reason: options.stop_reason.unwrap_or(StopReason::Stop),
        timestamp: options.timestamp.unwrap_or_else(wall_ms),
        provider_thinking_level: None,
        response_id: options.response_id.clone(),
        response_model: None,
        raw_stop_reason: None,
        error_message: options.error_message.clone(),
        diagnostics: None,
        deferred: None,
        end_turn: None,
        duration_ms: None,
        thinking_level: None,
    }
}

/// `DEFAULT_USAGE`.
const fn default_usage() -> Usage {
    Usage {
        input: 0,
        output: 0,
        cache_read: 0,
        cache_write: 0,
        total_tokens: 0,
        cost: UsageCost {
            input: 0.0,
            output: 0.0,
            cache_read: 0.0,
            cache_write: 0.0,
            total: 0.0,
            total_from_provider: None,
        },
        cache_write1h: None,
        reasoning: None,
        image_output: None,
    }
}

/// `Math.random()` for chunk sizes and id suffixes — a scripted-test
/// source, not crypto: a counter seeded once from the clock, mixed
/// through splitmix64.
fn next_random() -> u64 {
    static STATE: AtomicU64 = AtomicU64::new(0);
    let seed = || {
        u64::try_from(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos()),
        )
        .unwrap_or(0x9E37_79B9_7F4A_7C15)
            | 1
    };
    if STATE.load(Ordering::Relaxed) == 0 {
        STATE.store(seed(), Ordering::Relaxed);
    }
    let mut value = STATE.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed);
    value ^= value >> 30;
    value = value.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

/// `randomId(prefix)` — `${prefix}:${Date.now()}:${base36 random}`.
fn random_id(prefix: &str) -> String {
    format!("{prefix}:{}:{:x}", wall_ms(), next_random())
}

/// `estimateTokens` — `Math.ceil(text.length / 4)`; `.length` is
/// UTF-16 units.
fn estimate_tokens(text: &str) -> u64 {
    ovo_ai::text::js_len(text).div_ceil(4) as u64
}

/// `contentToText` — a string or text/image blocks joined by newlines.
fn content_to_text(content: &ovo_ai::types::content::TextOrBlocksWithImages) -> String {
    match content {
        ovo_ai::types::content::TextOrBlocksWithImages::Text(text) => text.clone(),
        ovo_ai::types::content::TextOrBlocksWithImages::Blocks(blocks) => blocks
            .iter()
            .map(content_block_text)
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// One user/tool-result block: text verbatim, image as
/// `[image:{mime}:{data.length}]`.
fn content_block_text(block: &UserContentBlock) -> String {
    match block {
        UserContentBlock::Text(text) => text.text.clone(),
        UserContentBlock::Image(ImageContent { data, mime_type }) => {
            format!("[image:{}:{}]", mime_type, ovo_ai::text::js_len(data))
        }
        _ => String::new(),
    }
}

/// `assistantContentToText` — text/thinking verbatim, tool calls as
/// `{name}:{JSON.stringify(arguments)}`.
fn assistant_content_to_text(content: &[AssistantContentBlock]) -> String {
    content
        .iter()
        .map(|block| match block {
            AssistantContentBlock::Text(text) => text.text.clone(),
            AssistantContentBlock::Thinking(thinking) => thinking.thinking.clone(),
            AssistantContentBlock::ToolCall(call) => {
                let arguments = ovo_ai::json::to_string(&Value::Object(call.arguments.clone()))
                    .unwrap_or_else(|_| String::from("{}"));
                format!("{}:{}", call.name, arguments)
            }
            _ => String::new(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// `toolResultToText` — `{toolName}\n{content...}`.
fn tool_result_to_text(message: &ToolResultMessage) -> String {
    let mut parts = vec![message.tool_name.clone()];
    for block in &message.content {
        parts.push(content_block_text(block));
    }
    parts.join("\n")
}

/// `messageToText` — the transcript line per message role.
fn message_to_text(message: &Message) -> String {
    match message {
        Message::System(system) => {
            let mut parts = vec![ovo_ai::text::get_system_message_text(system)];
            for tool in system.tools_removed.as_deref().unwrap_or(&[]) {
                parts.push(format!(
                    "tool-:{}",
                    ovo_ai::json::to_string(tool).unwrap_or_else(|_| String::from("null"))
                ));
            }
            for tool in system.tools_added.as_deref().unwrap_or(&[]) {
                parts.push(format!(
                    "tool+:{}",
                    ovo_ai::json::to_string(tool).unwrap_or_else(|_| String::from("null"))
                ));
            }
            parts.retain(|part| !part.is_empty());
            parts.join("\n")
        }
        Message::User(user) => content_to_text(&user.content),
        Message::Assistant(assistant) => assistant_content_to_text(&assistant.content),
        Message::ToolResult(result) => tool_result_to_text(result),
        _ => String::new(),
    }
}

/// `joinedLength` — the whole prompt joins lines with blank lines.
fn joined_length(messages: &[String], count: usize) -> usize {
    let mut length = count.saturating_sub(1) * 2;
    for message in messages.iter().take(count) {
        length += ovo_ai::text::js_len(message);
    }
    length
}

/// `commonPrefixLength` — shared UTF-16 units at the fronts; the loop
/// stops at the first differing unit or the shorter string's end.
fn common_prefix_length(a: &str, b: &str) -> usize {
    let mut units = 0;
    for (left, right) in a.encode_utf16().zip(b.encode_utf16()) {
        if left != right {
            break;
        }
        units += 1;
    }
    units
}

/// `commonPromptPrefixLength` — equal messages compare whole;
/// characters compare only from the first message that differs.
fn common_prompt_prefix_length(previous: &[String], current: &[String]) -> usize {
    let mut index = 0;
    for (before, after) in previous.iter().zip(current.iter()) {
        if before != after {
            break;
        }
        index += 1;
    }
    let rest = |messages: &[String]| {
        if index == messages.len() {
            String::new()
        } else {
            let tail = messages.get(index..).unwrap_or_default();
            format!(
                "{}{}",
                if index > 0 { "\n\n" } else { "" },
                tail.join("\n\n")
            )
        }
    };
    joined_length(previous, index) + common_prefix_length(&rest(previous), &rest(current))
}

/// `withUsageEstimate` — upstream's usage accounting.
///
/// Prompt tokens = ~4-per-char over `{role}:{messageToText}` lines
/// joined by blank lines; `cacheRead`/`cacheWrite` come from the
/// provider's `promptCache` and the request's `sessionId`/
/// `cacheRetention`.
#[must_use]
pub fn with_usage_estimate<S: std::hash::BuildHasher>(
    message: AssistantMessage,
    context: &TranscriptContext,
    options: &StreamOptions,
    prompt_cache: &Mutex<std::collections::HashMap<String, Vec<String>, S>>,
) -> AssistantMessage {
    let prompt: Vec<String> = context
        .messages()
        .iter()
        .map(|entry| format!("{}:{}", message_role(entry), message_to_text(entry)))
        .collect();
    let prompt_tokens = joined_length(&prompt, prompt.len()).div_ceil(4) as u64;
    let output_tokens = estimate_tokens(&assistant_content_to_text(&message.content));
    let mut input = prompt_tokens;
    let mut cache_read = 0;
    let mut cache_write = 0;
    if let Some(session_id) = &options.session_id
        && options.cache_retention != Some(ovo_ai::options::CacheRetention::None)
    {
        let mut cache = prompt_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(previous_prompt) = cache.get(session_id.as_str()) {
            let cached_chars = common_prompt_prefix_length(previous_prompt, &prompt);
            cache_read = cached_chars.div_ceil(4) as u64;
            cache_write = prompt_tokens.saturating_sub(cache_read);
        } else {
            cache_write = prompt_tokens;
        }
        // Every prompt token is either read from or written to the
        // simulated cache.
        input = 0;
        cache.insert(session_id.clone(), prompt);
    }
    let mut estimated = message;
    estimated.usage = Usage {
        input,
        output: output_tokens,
        cache_read,
        cache_write,
        total_tokens: input + output_tokens + cache_read + cache_write,
        cost: UsageCost {
            input: 0.0,
            output: 0.0,
            cache_read: 0.0,
            cache_write: 0.0,
            total: 0.0,
            total_from_provider: None,
        },
        cache_write1h: None,
        reasoning: None,
        image_output: None,
    };
    estimated
}

/// The wire role name for the `"{role}:{text}"` prompt line.
const fn message_role(message: &Message) -> &'static str {
    match message {
        Message::System(_) => "system",
        Message::User(_) => "user",
        Message::Assistant(_) => "assistant",
        Message::ToolResult(_) => "toolResult",
        _ => "unknown",
    }
}

/// `splitStringByTokenSize` — `size * 4` UTF-16 units per chunk, the
/// size drawn from `[min, max]` like `Math.floor(Math.random() * ...)`.
fn split_string_by_token_size(text: &str, min_token_size: u32, max_token_size: u32) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut index = 0;
    while index < ovo_ai::text::js_len(text) {
        let spread = u64::from(max_token_size - min_token_size + 1);
        let token_size = u64::from(min_token_size) + next_random() % spread;
        let char_size = usize::try_from((token_size * 4).max(1)).unwrap_or(usize::MAX);
        chunks.push(ovo_ai::text::js_slice(text, index, index + char_size).to_owned());
        index += char_size;
    }
    if chunks.is_empty() {
        chunks.push(String::new());
    }
    chunks
}

/// `cloneMessage` — rewrite `api`/`provider`/`model`/`timestamp`/`usage`
/// on the scripted message.
fn clone_message(
    message: &AssistantMessage,
    api: &str,
    provider: &str,
    model_id: &str,
) -> AssistantMessage {
    let mut cloned = message.clone();
    cloned.api = ovo_ai::types::api::Api::from(api.to_owned());
    cloned.provider = ovo_ai::types::api::ProviderId::from(provider.to_owned());
    model_id.clone_into(&mut cloned.model);
    cloned
}

/// `createErrorMessage` — terminal message for a thrown/queued error.
fn create_error_message(
    error: &str,
    api: &str,
    provider: &str,
    model_id: &str,
) -> AssistantMessage {
    let mut message = faux_assistant_message(Vec::new());
    message.api = ovo_ai::types::api::Api::from(api.to_owned());
    message.provider = ovo_ai::types::api::ProviderId::from(provider.to_owned());
    model_id.clone_into(&mut message.model);
    message.stop_reason = StopReason::Error;
    message.error_message = Some(error.to_owned());
    message
}

/// The fixed shape of one faux stream: chunk bounds, optional pacing,
/// terminal timing and the deterministic clock override.
#[derive(Clone)]
struct StreamShape {
    min_token_size: u32,
    max_token_size: u32,
    tokens_per_second: Option<f64>,
    timing: StreamTimingChain,
    frozen_now_ms: Option<i64>,
}

/// `stampTerminal` — pi's stream timing rule. `frozen_now_ms` is the
/// deterministic harness clock used by vector replay; otherwise a response
/// timestamped after stream creation receives the elapsed terminal time.
fn stamp_terminal(
    mut terminal: AssistantMessage,
    timing: &StreamTimingChain,
    frozen_now_ms: Option<i64>,
) -> AssistantMessage {
    if terminal.duration_ms.is_some() {
        return terminal;
    }
    if let Some(frozen) = frozen_now_ms {
        if terminal.timestamp >= frozen {
            terminal.duration_ms = Some(0);
        }
    } else if let Some(duration) = timing.duration_ms(terminal.timestamp) {
        terminal.duration_ms = Some(duration);
    }
    terminal
}

/// `scheduleChunk` — `estimateTokens(chunk) / tokensPerSecond` seconds,
/// or a yield upstream's `queueMicrotask` stands in for.
async fn schedule_chunk(chunk: &str, tokens_per_second: Option<f64>) {
    match tokens_per_second {
        Some(tps) if tps > 0.0 => {
            let seconds = estimate_tokens(chunk) as f64 / tps;
            tokio::time::sleep(Duration::from_secs_f64(seconds)).await;
        }
        _ => tokio::task::yield_now().await,
    }
}

fn is_aborted(signal: Option<&tokio_util::sync::CancellationToken>) -> bool {
    signal.is_some_and(tokio_util::sync::CancellationToken::is_cancelled)
}

/// `streamWithDeltas` — `start`, per-block start/delta/end with
/// pacing, abort checks at upstream's two points, and the stop-reason
/// terminal switch.
async fn stream_with_deltas(
    mut sender: ovo_ai::stream::AssistantStreamSender,
    message: &AssistantMessage,
    shape: StreamShape,
    signal: Option<tokio_util::sync::CancellationToken>,
    deferred_ready: Option<&DeferredReady>,
) {
    let mut template = message.clone();
    template.content.clear();
    template.stop_reason = StopReason::Pending;
    sender.replace(template).await.ok();
    if is_aborted(signal.as_ref()) {
        abort_stream(sender).await;
        return;
    }
    sender.start().await.ok();
    for block in &message.content {
        if is_aborted(signal.as_ref()) {
            abort_stream(sender).await;
            return;
        }
        let aborted = match block {
            AssistantContentBlock::Thinking(thinking) => {
                emit_thinking(
                    &mut sender,
                    thinking,
                    shape.min_token_size,
                    shape.max_token_size,
                    shape.tokens_per_second,
                    signal.as_ref(),
                )
                .await
            }
            AssistantContentBlock::Text(text) => {
                emit_text(
                    &mut sender,
                    text,
                    shape.min_token_size,
                    shape.max_token_size,
                    shape.tokens_per_second,
                    signal.as_ref(),
                )
                .await
            }
            AssistantContentBlock::ToolCall(call) => {
                emit_tool_call(
                    &mut sender,
                    call,
                    shape.min_token_size,
                    shape.max_token_size,
                    shape.tokens_per_second,
                    signal.as_ref(),
                )
                .await
            }
            _ => false,
        };
        if aborted {
            abort_stream(sender).await;
            return;
        }
    }
    if message.stop_reason == StopReason::Pending {
        send_error_message(
            sender,
            create_error_message(
                "Faux response ended without a stop reason",
                message.api.as_str(),
                message.provider.as_str(),
                &message.model,
            ),
        )
        .await;
        return;
    }
    let terminal = deferred_ready.map_or_else(
        || stamp_terminal(message.clone(), &shape.timing, shape.frozen_now_ms),
        |ready| ready.terminal(&shape.timing, shape.frozen_now_ms),
    );
    finish_message(sender, terminal).await;
}

/// One thinking block: `thinking_start`, paced chunks, `thinking_end`.
/// `true` when the signal fired mid-block — the delta after
/// `scheduleChunk` is upstream's abort checkpoint.
async fn emit_thinking(
    sender: &mut ovo_ai::stream::AssistantStreamSender,
    block: &ThinkingContent,
    min_token_size: u32,
    max_token_size: u32,
    tokens_per_second: Option<f64>,
    signal: Option<&tokio_util::sync::CancellationToken>,
) -> bool {
    let index = sender.thinking_start().await.unwrap_or(usize::MAX);
    for chunk in split_string_by_token_size(&block.thinking, min_token_size, max_token_size) {
        schedule_chunk(&chunk, tokens_per_second).await;
        if is_aborted(signal) {
            return true;
        }
        sender.thinking_delta(index, &chunk).await.ok();
    }
    sender.thinking_end(index, block.clone()).await.ok();
    false
}

/// One text block: `text_start`, paced chunks, `text_end`.
async fn emit_text(
    sender: &mut ovo_ai::stream::AssistantStreamSender,
    block: &TextContent,
    min_token_size: u32,
    max_token_size: u32,
    tokens_per_second: Option<f64>,
    signal: Option<&tokio_util::sync::CancellationToken>,
) -> bool {
    let index = sender.text_start().await.unwrap_or(usize::MAX);
    for chunk in split_string_by_token_size(&block.text, min_token_size, max_token_size) {
        schedule_chunk(&chunk, tokens_per_second).await;
        if is_aborted(signal) {
            return true;
        }
        sender.text_delta(index, &chunk).await.ok();
    }
    sender.text_end(index, block.clone()).await.ok();
    false
}

/// One tool call: `toolcall_start` with empty arguments (the partial
/// grows like upstream's `{ ...block, arguments: {} }`), serialized
/// arguments chunked through `toolcall_delta`, `toolcall_end`.
async fn emit_tool_call(
    sender: &mut ovo_ai::stream::AssistantStreamSender,
    block: &ToolCall,
    min_token_size: u32,
    max_token_size: u32,
    tokens_per_second: Option<f64>,
    signal: Option<&tokio_util::sync::CancellationToken>,
) -> bool {
    let open = ToolCall {
        id: block.id.clone(),
        name: block.name.clone(),
        arguments: Map::new(),
        thought_signature: None,
        namespace: None,
        arguments_error: None,
    };
    let index = sender.toolcall_start(open).await.unwrap_or(usize::MAX);
    let arguments = ovo_ai::json::to_string(&Value::Object(block.arguments.clone()))
        .unwrap_or_else(|_| String::from("{}"));
    for chunk in split_string_by_token_size(&arguments, min_token_size, max_token_size) {
        schedule_chunk(&chunk, tokens_per_second).await;
        if is_aborted(signal) {
            return true;
        }
        sender.toolcall_delta(index, &chunk).await.ok();
    }
    sender.toolcall_fields(index, block.clone()).await.ok();
    sender.toolcall_end(index).await.ok();
    false
}

/// `createAbortedMessage(partial)` — stamp `Date.now()` then
/// `error:aborted` with `"Request was aborted"`.
async fn abort_stream(mut sender: ovo_ai::stream::AssistantStreamSender) {
    sender
        .metadata(ovo_ai::stream::Metadata::Timestamp(wall_ms()))
        .await
        .ok();
    sender
        .error(
            ovo_ai::stream::event::ErrorReason::Aborted,
            ABORTED_MESSAGE.to_owned(),
        )
        .await
        .ok();
}

/// The catch-path terminal — replace the live message with upstream's
/// fresh `createErrorMessage`, then `error:error`.
async fn send_error_message(
    mut sender: ovo_ai::stream::AssistantStreamSender,
    message: AssistantMessage,
) {
    let error_message = message.error_message.clone().unwrap_or_default();
    sender.replace(message).await.ok();
    sender
        .error(ovo_ai::stream::event::ErrorReason::Error, error_message)
        .await
        .ok();
}

/// The scripted `ChatApi` — drains the response queue per call.
struct FauxChatApi {
    api: String,
    provider: String,
    responses: Arc<Mutex<VecDeque<Arc<FauxResponseStep>>>>,
    deferred: Arc<Mutex<std::collections::HashMap<String, DeferredEntry>>>,
    state: Arc<Mutex<FauxState>>,
    prompt_cache: Arc<Mutex<std::collections::HashMap<String, Vec<String>>>>,
    deferred_options: Option<FauxDeferredOptions>,
    deferred_id_source: Option<FauxDeferredIdSource>,
    min_token_size: u32,
    max_token_size: u32,
    tokens_per_second: Option<f64>,
    frozen_now_ms: Option<i64>,
}

impl std::fmt::Debug for FauxChatApi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FauxChatApi").finish_non_exhaustive()
    }
}

impl FauxChatApi {
    fn state_snapshot(&self) -> FauxState {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl ChatApi for FauxChatApi {
    fn supports_fetch_deferred(&self) -> bool {
        true
    }

    fn supports_cancel_deferred(&self) -> bool {
        true
    }

    fn fetch_deferred(
        &self,
        model: &Model,
        handle: &DeferredHandle,
        options: ovo_ai::options::DeferredFetchOptions,
        timing: StreamTimingChain,
    ) -> Option<AssistantStream> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .deferred_fetch_count += 1;
        let deferred = Arc::clone(&self.deferred);
        let state = Arc::clone(&self.state);
        let prompt_cache = Arc::clone(&self.prompt_cache);
        let api = self.api.clone();
        let provider = self.provider.clone();
        let min_token_size = self.min_token_size;
        let max_token_size = self.max_token_size;
        let tokens_per_second = self.tokens_per_second;
        let frozen_now_ms = self.frozen_now_ms;
        let base = base_message(model);
        let fallback = base.clone();
        let request_model = model.clone();
        let handle = handle.clone();
        let timing = timing.nested();
        Some(
            AssistantStream::spawn(base, 16, move |sender| async move {
                if let Some(on_response) = &options.base.on_response {
                    let metadata = ovo_ai::options::ResponseMetadata {
                        status: 200,
                        headers: Map::new(),
                    };
                    on_response(&metadata, &request_model).await;
                }
                match take_fetch(&deferred, &handle) {
                    Err(error) => {
                        send_error_message(
                            sender,
                            create_error_message(&error, &api, &provider, &request_model.id),
                        )
                        .await;
                    }
                    Ok(DeferredFetch::Pending(pending_handle)) => {
                        let message = create_deferred_message(&request_model, &pending_handle);
                        stream_with_deltas(
                            sender,
                            &message,
                            StreamShape {
                                min_token_size,
                                max_token_size,
                                tokens_per_second,
                                timing,
                                frozen_now_ms,
                            },
                            options.base.signal.clone(),
                            None,
                        )
                        .await;
                    }
                    Ok(DeferredFetch::Resolve(resolution)) => {
                        let final_response = Arc::clone(&resolution.final_response);
                        let environment = DeferredResolutionEnvironment {
                            state: Arc::clone(&state),
                            prompt_cache: Arc::clone(&prompt_cache),
                            api: api.clone(),
                            provider: provider.clone(),
                        };
                        let failure = DeferredResolutionFailure {
                            api: environment.api.clone(),
                            provider: environment.provider.clone(),
                            model_id: resolution.model.id.clone(),
                        };
                        let ready = final_response
                            .resolve_once(
                                resolve_deferred_message(*resolution, environment),
                                failure,
                            )
                            .await;
                        stream_with_deltas(
                            sender,
                            &ready.message,
                            StreamShape {
                                min_token_size,
                                max_token_size,
                                tokens_per_second,
                                timing,
                                frozen_now_ms,
                            },
                            options.base.signal.clone(),
                            Some(&ready),
                        )
                        .await;
                    }
                }
            })
            .unwrap_or_else(|error| AssistantStream::failed(fallback, error.to_string())),
        )
    }

    fn cancel_deferred(
        &self,
        model: &Model,
        handle: &DeferredHandle,
        options: ovo_ai::options::DeferredCancelOptions,
    ) -> Option<ovo_ai::provider::BoxFuture<'static, Result<(), ModelsError>>> {
        let deferred = Arc::clone(&self.deferred);
        let state = Arc::clone(&self.state);
        let handle = handle.clone();
        let model = model.clone();
        Some(Box::pin(async move {
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .cancelled_deferred
                .push(handle.clone());
            if let Some(entry) = deferred
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get_mut(&handle.id)
            {
                entry.cancelled = true;
            }
            if let Some(on_response) = &options.on_response {
                let metadata = ovo_ai::options::ResponseMetadata {
                    status: 200,
                    headers: Map::new(),
                };
                on_response(&metadata, &model).await;
            }
            Ok(())
        }))
    }

    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: StreamOptions,
    ) -> AssistantStream {
        let mut simple = SimpleStreamOptions::default();
        simple.base = options;
        self.stream_simple(model, context, simple)
    }

    fn stream_simple(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> AssistantStream {
        let model = model.clone();
        let step = self
            .responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front();
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .call_count += 1;
        let snapshot = self.state_snapshot();
        let deferred_store = Arc::clone(&self.deferred);
        let prompt_cache = Arc::clone(&self.prompt_cache);
        let deferred_options = self.deferred_options;
        let deferred_id_source = self.deferred_id_source.clone();
        let api = self.api.clone();
        let provider = self.provider.clone();
        let signal = options.base.signal.clone();
        let min_token_size = self.min_token_size;
        let max_token_size = self.max_token_size;
        let tokens_per_second = self.tokens_per_second;
        let frozen_now_ms = self.frozen_now_ms;
        let base = base_message(&model);
        let fallback = base.clone();
        let timing = StreamTimingChain::new();
        AssistantStream::spawn(base, 16, move |sender| async move {
            if let Some(on_response) = &options.base.on_response {
                let metadata = ovo_ai::options::ResponseMetadata {
                    status: 200,
                    headers: Map::new(),
                };
                on_response(&metadata, &model).await;
            }
            let Some(step) = step else {
                let mut message = create_error_message(
                    "No more faux responses queued",
                    &api,
                    &provider,
                    &model.id,
                );
                message = with_usage_estimate(message, &context, &options.base, &prompt_cache);
                send_error_message(sender, message).await;
                return;
            };
            let deferred_requested = match options.deferred {
                Some(ovo_ai::options::DeferredRequest::Enabled(enabled)) => enabled,
                Some(ovo_ai::options::DeferredRequest::Options { .. }) => true,
                None => false,
            };
            if deferred_requested {
                let handle =
                    create_deferred_handle(&model, deferred_options, deferred_id_source.as_ref());
                deferred_store
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(
                        handle.id.clone(),
                        DeferredEntry {
                            handle: handle.clone(),
                            step,
                            context: context.clone(),
                            options: stored_submission_options(&options),
                            model: model.clone(),
                            pending_fetches: deferred_options.map_or(0, |d| d.pending_fetches),
                            cancelled: false,
                            final_response: Arc::new(DeferredFinal::new()),
                        },
                    );
                let message = create_deferred_message(&model, &handle);
                stream_with_deltas(
                    sender,
                    &message,
                    StreamShape {
                        min_token_size,
                        max_token_size,
                        tokens_per_second,
                        timing,
                        frozen_now_ms,
                    },
                    signal,
                    None,
                )
                .await;
                return;
            }
            let resolved = resolve_step(&step, &context, &options, &snapshot, &model).await;
            let mut message = match resolved {
                Ok(message) => clone_message(&message, &api, &provider, &model.id),
                Err(error) => {
                    send_error_message(
                        sender,
                        create_error_message(&error, &api, &provider, &model.id),
                    )
                    .await;
                    return;
                }
            };
            message = with_usage_estimate(message, &context, &options.base, &prompt_cache);
            stream_with_deltas(
                sender,
                &message,
                StreamShape {
                    min_token_size,
                    max_token_size,
                    tokens_per_second,
                    timing,
                    frozen_now_ms,
                },
                signal,
                None,
            )
            .await;
        })
        .unwrap_or_else(|error| AssistantStream::failed(fallback, error.to_string()))
    }
}

/// `fauxProvider(options)` — a `create_provider` assembly with the
/// scripted `ChatApi` and ambient auth.
///
/// # Errors
/// Returns `create_provider`'s error; the spec always supplies `api`, so it
/// does not occur in practice.
pub fn faux_provider(options: FauxOptions) -> Result<FauxProvider, ModelsError> {
    let auth = faux_auth(options.auth.unwrap_or(true));
    faux_provider_with_auth(options, auth)
}

/// `fauxProvider` with caller-supplied auth resolution. The response
/// lifecycle is identical; only the credential decision differs.
///
/// # Errors
/// Returns `create_provider`'s error; the spec always supplies `api`, so it
/// does not occur in practice.
pub fn faux_provider_with_auth(
    options: FauxOptions,
    auth: ProviderAuth,
) -> Result<FauxProvider, ModelsError> {
    let api = options.api.unwrap_or_else(|| String::from(DEFAULT_API));
    let provider = options
        .provider
        .unwrap_or_else(|| String::from(DEFAULT_PROVIDER));
    let size = options.token_size.unwrap_or_default();
    let min_token_size = size
        .min
        .unwrap_or(DEFAULT_MIN_TOKEN_SIZE)
        .min(size.max.unwrap_or(DEFAULT_MAX_TOKEN_SIZE))
        .max(1);
    let max_token_size = min_token_size.max(size.max.unwrap_or(DEFAULT_MAX_TOKEN_SIZE));
    let responses = Arc::new(Mutex::new(VecDeque::new()));
    let state = Arc::new(Mutex::new(FauxState::default()));
    let deferred = Arc::new(Mutex::new(std::collections::HashMap::new()));
    let prompt_cache = Arc::new(Mutex::new(std::collections::HashMap::new()));
    let chat = Arc::new(FauxChatApi {
        api: api.clone(),
        provider: provider.clone(),
        responses: Arc::clone(&responses),
        deferred: Arc::clone(&deferred),
        state: Arc::clone(&state),
        prompt_cache,
        deferred_options: options.deferred,
        deferred_id_source: options.deferred_id_source,
        min_token_size,
        max_token_size,
        tokens_per_second: options.tokens_per_second,
        frozen_now_ms: options.frozen_now_ms,
    });
    let models: Vec<AnyModel> = if options.models.is_empty() {
        vec![AnyModel::Chat(Box::new(default_model(&api, &provider)))]
    } else {
        options
            .models
            .iter()
            .map(|d| AnyModel::Chat(Box::new(faux_model(d, &api, &provider))))
            .collect()
    };
    let spec = ProviderSpec {
        id: provider,
        name: None,
        base_url: Some(String::from(DEFAULT_BASE_URL)),
        headers: None,
        auth,
        models,
        api: Some(ApiDispatch::Single(chat)),
        images: BTreeMap::new(),
        classifiers: BTreeMap::new(),
        fetch_models: None,
        filter_models: None,
        filter_all_models: None,
    };
    let built = create_provider(spec)?;
    let chat_models = built.get_models().to_vec();
    let provider_arc: Arc<dyn Provider> = Arc::new(built);
    // `chat_models` is non-empty: `create_provider` requires at least one
    // model for `getModel()` to be callable, and the spec always supplies
    // one.
    let Some(first_model) = chat_models.first().cloned() else {
        return Err(ModelsError::new(
            ovo_ai::models_error::ModelsErrorCode::ModelValidation,
            "faux provider has no models",
        ));
    };
    Ok(FauxProvider {
        provider: provider_arc,
        api,
        models: chat_models,
        first_model,
        state,
        responses,
    })
}

fn default_model(api: &str, provider: &str) -> Model {
    faux_model(
        &FauxModelDefinition {
            id: String::from(DEFAULT_MODEL_ID),
            name: Some(String::from(DEFAULT_MODEL_NAME)),
            reasoning: false,
            context_window: 128_000,
            max_tokens: 16_384,
            input: None,
            rank: None,
            label: None,
        },
        api,
        provider,
    )
}

fn faux_model(def: &FauxModelDefinition, api: &str, provider: &str) -> Model {
    Model {
        id: def.id.clone(),
        name: def.name.clone().unwrap_or_else(|| def.id.clone()),
        api: ovo_ai::types::api::Api::from(api.to_owned()),
        provider: ovo_ai::types::api::ProviderId::from(provider.to_owned()),
        base_url: String::from(DEFAULT_BASE_URL),
        input: def.input.clone().unwrap_or_else(|| {
            vec![
                ovo_ai::types::model::ModelInputModality::Text,
                ovo_ai::types::model::ModelInputModality::Image,
            ]
        }),
        input_limits: None,
        cost: ovo_ai::types::model::ModelCost {
            input: 0.0,
            output: 0.0,
            cache_read: 0.0,
            cache_write: 0.0,
            image_output: None,
            tiers: None,
            extra: Map::new(),
        },
        headers: None,
        rank: def.rank,
        label: def.label.clone(),
        kind: None,
        reasoning: def.reasoning,
        thinking_level_map: None,
        prompt_cache: None,
        context_window: def.context_window,
        max_tokens: def.max_tokens,
        sampling_params: None,
        sampling_params_by_thinking_level: None,
        compat: None,
        extra: Map::new(),
    }
}

/// The stream's base message: empty content, `pending` like upstream's
/// `partial`, attributed to `model`.
fn base_message(model: &Model) -> AssistantMessage {
    AssistantMessage::empty(model, wall_ms())
}

type PromptCache = std::collections::HashMap<String, Vec<String>>;

/// The provider-owned environment one deferred resolution needs after its
/// fetch streams can have been dropped.
struct DeferredResolutionEnvironment {
    state: Arc<Mutex<FauxState>>,
    prompt_cache: Arc<Mutex<PromptCache>>,
    api: String,
    provider: String,
}

/// The provider-facing handle created for one deferred submission. An
/// injected source supplies the complete fresh ID; otherwise faux uses its
/// ambient random-ID source.
fn create_deferred_handle(
    model: &Model,
    deferred_options: Option<FauxDeferredOptions>,
    deferred_id_source: Option<&FauxDeferredIdSource>,
) -> DeferredHandle {
    DeferredHandle {
        provider: model.provider.as_str().to_owned(),
        model_id: model.id.clone(),
        api: model.api.as_str().to_owned(),
        id: deferred_id_source.map_or_else(|| random_id("deferred"), FauxDeferredIdSource::next_id),
        expires_at: None,
        poll_after_ms: deferred_options.and_then(|options| options.poll_after_ms),
        data: None,
    }
}

/// Copy only the submission data resolution may need. Callbacks, the
/// submission signal and the deferred request itself are one-shot input to
/// the original stream; retaining them in the deferred entry can keep the
/// whole `Models` registry alive through a captured `Arc`.
fn stored_submission_options(options: &SimpleStreamOptions) -> SimpleStreamOptions {
    let mut stored = options.clone();
    stored.deferred = None;
    stored.base.signal = None;
    stored.base.transform_headers = None;
    stored.base.on_response = None;
    stored.base.on_payload = None;
    stored.base.on_provider_stream_event = None;
    stored
}

/// Resolve the stored submission once. Submission-only fields were stripped
/// before storage; factory errors become the cached error message instead of
/// escaping the independent resolution task.
async fn resolve_deferred_message(
    resolution: DeferredResolution,
    environment: DeferredResolutionEnvironment,
) -> AssistantMessage {
    let snapshot = environment
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    match resolve_step(
        &resolution.step,
        &resolution.context,
        &resolution.options,
        &snapshot,
        &resolution.model,
    )
    .await
    {
        Ok(message) => {
            let cloned = clone_message(
                &message,
                &environment.api,
                &environment.provider,
                &resolution.model.id,
            );
            with_usage_estimate(
                cloned,
                &resolution.context,
                &resolution.options.base,
                &environment.prompt_cache,
            )
        }
        Err(error) => create_error_message(
            &error,
            &environment.api,
            &environment.provider,
            &resolution.model.id,
        ),
    }
}

/// `createDeferredMessage` — empty content, zero usage, the durable
/// handle and the deferred terminal.
fn create_deferred_message(model: &Model, handle: &DeferredHandle) -> AssistantMessage {
    let mut message = base_message(model);
    message.stop_reason = StopReason::Deferred;
    message.deferred = Some(handle.clone());
    message
}

/// One fetch's atomic state transition: validate the complete handle,
/// consume one pending count, or clone the resolution inputs without
/// holding the store lock across the asynchronous resolution.
fn take_fetch(
    store: &Mutex<std::collections::HashMap<String, DeferredEntry>>,
    handle: &DeferredHandle,
) -> Result<DeferredFetch, String> {
    let mut deferred = store
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = deferred.get_mut(&handle.id) else {
        return Err(format!("Unknown faux deferred response: {}", handle.id));
    };
    if entry.handle.provider != handle.provider
        || entry.handle.model_id != handle.model_id
        || entry.handle.api != handle.api
    {
        return Err(format!("Unknown faux deferred response: {}", handle.id));
    }
    if entry.cancelled {
        return Err(format!(
            "Faux deferred response was cancelled: {}",
            handle.id
        ));
    }
    if entry.pending_fetches > 0 {
        entry.pending_fetches -= 1;
        return Ok(DeferredFetch::Pending(entry.handle.clone()));
    }
    let resolution = DeferredResolution {
        step: Arc::clone(&entry.step),
        context: entry.context.clone(),
        options: entry.options.clone(),
        model: entry.model.clone(),
        final_response: Arc::clone(&entry.final_response),
    };
    drop(deferred);
    Ok(DeferredFetch::Resolve(Box::new(resolution)))
}

/// `streamWithDeltas`'s terminal event — the message's usage and deferred
/// handle, then `done`/`error` from its `stopReason`.
async fn finish_message(
    mut sender: ovo_ai::stream::AssistantStreamSender,
    message: AssistantMessage,
) {
    sender.replace(message.clone()).await.ok();
    sender
        .metadata(ovo_ai::stream::Metadata::Usage(message.usage))
        .await
        .ok();
    if let Some(handle) = message.deferred.clone() {
        sender
            .metadata(ovo_ai::stream::Metadata::Deferred(handle))
            .await
            .ok();
    }
    match message.stop_reason {
        StopReason::Error | StopReason::Aborted => {
            let reason = if message.stop_reason == StopReason::Aborted {
                ovo_ai::stream::event::ErrorReason::Aborted
            } else {
                ovo_ai::stream::event::ErrorReason::Error
            };
            sender
                .error(reason, message.error_message.clone().unwrap_or_default())
                .await
                .ok();
        }
        reason => {
            let done = match reason {
                StopReason::Length => ovo_ai::stream::event::DoneReason::Length,
                StopReason::ToolUse => ovo_ai::stream::event::DoneReason::ToolUse,
                StopReason::Deferred => ovo_ai::stream::event::DoneReason::Deferred,
                _ => ovo_ai::stream::event::DoneReason::Stop,
            };
            sender.done(done).await.ok();
        }
    }
}

/// Resolve a queued `FauxResponseStep` to its `AssistantMessage`; the
/// `Err` is the factory's thrown error message.
async fn resolve_step(
    step: &FauxResponseStep,
    context: &TranscriptContext,
    options: &SimpleStreamOptions,
    state: &FauxState,
    model: &Model,
) -> Result<AssistantMessage, String> {
    match step {
        FauxResponseStep::Message(m) => Ok(m.as_ref().clone()),
        FauxResponseStep::Factory(f) => f(context, options, state, model).await,
    }
}

/// Faux's ambient auth — `resolve: () => ({ auth: {} })` so Models
/// requests run without credentials.
fn faux_auth(authenticated: bool) -> ProviderAuth {
    ProviderAuth {
        api_key: Some(ApiKeyAuth::custom(
            "Faux",
            Arc::new(move |_| {
                Box::pin(async move {
                    if authenticated {
                        Ok(Some(ovo_ai::auth::types::AuthResult {
                            auth: ovo_ai::auth::types::ModelAuth::default(),
                            env: None,
                            source: Some(String::from("faux")),
                        }))
                    } else {
                        Ok(None)
                    }
                })
            }),
        )),
        oauth: None,
    }
}
