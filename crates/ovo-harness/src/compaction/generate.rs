//! Model-driven compaction and branch-summary generation.

use std::sync::Arc;

use ovo_agent::StreamFn;
use ovo_ai::options::{CacheRetention, SimpleStreamOptions};
use ovo_ai::retry::{RetryCallbacks, RetryPolicy, retry_assistant_call};
use ovo_ai::text::content_text_blocks;
use ovo_ai::transcript::{TranscriptContext, normalize_context};
use ovo_ai::types::content::{TextContent, TextOrBlocksWithImages, UserContentBlock};
use ovo_ai::types::context::Context;
use ovo_ai::types::message::{AssistantMessage, Message, UserMessage};
use ovo_ai::types::model::{Model, ModelThinkingLevel};
use ovo_ai::types::usage::Usage;
use ovo_session::{ContextMessage, Entry, Sources};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use super::branch::{BranchSummaryResult, prepare_branch_entries};
use super::prepare::CompactionPreparation;
use super::summary::{
    BRANCH_SUMMARY_PREAMBLE, SUMMARIZATION_SYSTEM_PROMPT, branch_prompt, combine_usage,
    compute_file_lists, format_file_operations, history_prompt, serialize_conversation,
    summarization_failure, turn_prefix_prompt,
};

/// Inputs shared by every summarization model call.
#[derive(Clone)]
#[non_exhaustive]
pub struct SummarizationRequest {
    /// Session stream function.
    pub stream_fn: Arc<dyn StreamFn>,
    /// Model used for summarization.
    pub model: Model,
    /// Base simple-stream options (API-key override, identity, timeout, retry delay).
    pub options: SimpleStreamOptions,
    /// Effective thinking level.
    pub thinking_level: ModelThinkingLevel,
    /// Caller routing session id; `None` mints a fresh id per summarization call.
    pub session_id: Option<String>,
    /// Retry policy for transient summarization failures.
    pub retry: Option<RetryPolicy>,
    /// Clock/id source.
    pub sources: Arc<dyn Sources>,
    /// Cancellation token standing in for upstream's `AbortSignal`.
    pub signal: CancellationToken,
}

impl SummarizationRequest {
    /// Construct a request with default base options, no caller session id,
    /// thinking off, and no retry override; set the public fields to override.
    #[must_use]
    pub fn new(
        stream_fn: Arc<dyn StreamFn>,
        model: Model,
        sources: Arc<dyn Sources>,
        signal: CancellationToken,
    ) -> Self {
        Self {
            stream_fn,
            model,
            options: SimpleStreamOptions::default(),
            thinking_level: ModelThinkingLevel::Off,
            session_id: None,
            retry: None,
            sources,
            signal,
        }
    }
}

impl std::fmt::Debug for SummarizationRequest {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SummarizationRequest")
            .field("model", &self.model)
            .field("options", &self.options)
            .field("thinking_level", &self.thinking_level)
            .field("session_id", &self.session_id)
            .field("retry", &self.retry)
            .finish_non_exhaustive()
    }
}

fn request_options(request: &SummarizationRequest) -> SimpleStreamOptions {
    let mut options = request.options.clone();
    options.base.cache_retention = Some(CacheRetention::None);
    options.base.session_id = Some(
        request
            .session_id
            .clone()
            .unwrap_or_else(|| request.sources.uuid_v7()),
    );
    options.base.signal = Some(request.signal.clone());
    options.reasoning = if request.model.reasoning {
        request.thinking_level.thinking()
    } else {
        None
    };
    options
}

/// `completeSummarization`: one summarization stream wrapped in
/// `retryAssistantCall`, with cache retention disabled and routing session id
/// reused or freshly minted.
pub async fn complete_summarization(
    request: &SummarizationRequest,
    context: &TranscriptContext,
    callbacks: &mut RetryCallbacks,
) -> AssistantMessage {
    let options = request_options(request);
    let messages = context.messages().to_vec();
    let produce = || {
        let normalized = normalize_context(&Context {
            system_prompt: None,
            messages: messages.clone(),
            tools: None,
        });
        let stream = request
            .stream_fn
            .stream(&request.model, normalized, options.clone());
        async move { stream.result().await }
    };
    retry_assistant_call(produce, request.retry.as_ref(), &request.signal, callbacks).await
}

fn summarization_context(prompt_text: String, timestamp: i64) -> TranscriptContext {
    normalize_context(&Context {
        system_prompt: Some(SUMMARIZATION_SYSTEM_PROMPT.to_owned()),
        messages: vec![Message::User(UserMessage {
            content: TextOrBlocksWithImages::Blocks(vec![UserContentBlock::Text(TextContent {
                text: prompt_text,
                text_signature: None,
            })]),
            timestamp,
        })],
        tools: None,
    })
}

fn response_text(response: &AssistantMessage) -> String {
    content_text_blocks(&response.content, "\n")
}

fn has_tool_call(response: &AssistantMessage) -> bool {
    response.content.iter().any(|block| {
        matches!(
            block,
            ovo_ai::types::content::AssistantContentBlock::ToolCall(_)
        )
    })
}

/// Why summarization cannot be persisted.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SummarizationError {
    /// Provider error response.
    #[error("{label} failed: {message}")]
    Failed {
        /// Summarization label.
        label: String,
        /// Provider error or `"Unknown error"`.
        message: String,
    },
    /// Token-cap truncation.
    #[error("{label} failed: generation hit the token cap and the summary is incomplete")]
    Length {
        /// Summarization label.
        label: String,
    },
    /// The model called a tool instead of producing a summary.
    #[error("{label} attempted to call a tool")]
    ToolCall {
        /// Summarization label.
        label: String,
    },
}

fn check_response(response: &AssistantMessage, label: &str) -> Result<(), SummarizationError> {
    if let Some(failure) = summarization_failure(response, label) {
        if response.stop_reason == ovo_ai::types::content::StopReason::Length {
            return Err(SummarizationError::Length {
                label: label.to_owned(),
            });
        }
        let message = failure
            .strip_prefix(&format!("{label} failed: "))
            .unwrap_or("Unknown error")
            .to_owned();
        return Err(SummarizationError::Failed {
            label: label.to_owned(),
            message,
        });
    }
    if has_tool_call(response) {
        return Err(SummarizationError::ToolCall {
            label: label.to_owned(),
        });
    }
    Ok(())
}

fn context_to_llm(messages: &[ContextMessage]) -> Vec<Message> {
    let agent_messages = messages
        .iter()
        .filter_map(|message| message.to_agent_message().ok())
        .collect::<Vec<_>>();
    crate::convert::convert_to_llm(&agent_messages)
}

async fn generate_summary_with_usage(
    current_messages: &[ContextMessage],
    request: &SummarizationRequest,
    custom_instructions: Option<&str>,
    previous_summary: Option<&str>,
    callbacks: &mut RetryCallbacks,
) -> Result<(String, Usage), SummarizationError> {
    let llm_messages = context_to_llm(current_messages);
    let conversation_text = serialize_conversation(&llm_messages);
    let prompt = history_prompt(&conversation_text, previous_summary, custom_instructions);
    let context = summarization_context(prompt, request.sources.now_ms());
    let response = complete_summarization(request, &context, callbacks).await;
    check_response(&response, "Summarization")?;
    Ok((response_text(&response), response.usage))
}

async fn generate_turn_prefix_summary(
    messages: &[ContextMessage],
    request: &SummarizationRequest,
    custom_instructions: Option<&str>,
    callbacks: &mut RetryCallbacks,
) -> Result<(String, Usage), SummarizationError> {
    let llm_messages = context_to_llm(messages);
    let conversation_text = serialize_conversation(&llm_messages);
    let prompt = turn_prefix_prompt(&conversation_text, custom_instructions);
    let context = summarization_context(prompt, request.sources.now_ms());
    let response = complete_summarization(request, &context, callbacks).await;
    check_response(&response, "Turn prefix summarization")?;
    Ok((response_text(&response), response.usage))
}

/// Persisted/event shape of one successful compaction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct CompactionResult {
    /// Generated summary, including file-operation sections.
    pub summary: String,
    /// First entry retained verbatim.
    pub first_kept_entry_id: String,
    /// Estimated context tokens before compaction.
    pub tokens_before: u64,
    /// Estimated context tokens after appending the compaction.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_tokens_after: Option<u64>,
    /// Combined usage of the summarization calls.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    /// File tracking details (`readFiles`, `modifiedFiles`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
}

fn details_value(read_files: &[String], modified_files: &[String]) -> Value {
    let mut details = Map::new();
    details.insert(
        "readFiles".to_owned(),
        Value::Array(read_files.iter().cloned().map(Value::String).collect()),
    );
    details.insert(
        "modifiedFiles".to_owned(),
        Value::Array(modified_files.iter().cloned().map(Value::String).collect()),
    );
    Value::Object(details)
}

/// Generate the built-in compaction summary for a preparation. Aborted
/// responses are not inspected here, matching upstream; callers check the
/// cancellation token before persisting.
///
/// # Errors
/// Returns [`SummarizationError`] for provider errors, token-cap truncation,
/// or a tool call in either summary response.
pub async fn compact(
    preparation: &CompactionPreparation,
    request: &SummarizationRequest,
    custom_instructions: Option<&str>,
    callbacks: &mut RetryCallbacks,
) -> Result<CompactionResult, SummarizationError> {
    let (summary, summary_usage) =
        if preparation.is_split_turn && !preparation.turn_prefix_messages.is_empty() {
            let mut history_text = preparation
                .previous_summary
                .clone()
                .unwrap_or_else(|| "No prior history.".to_owned());
            let history_usage = if preparation.messages_to_summarize.is_empty() {
                None
            } else {
                let (text, usage) = generate_summary_with_usage(
                    &preparation.messages_to_summarize,
                    request,
                    custom_instructions,
                    preparation.previous_summary.as_deref(),
                    callbacks,
                )
                .await?;
                history_text = text;
                Some(usage)
            };
            let (turn_text, turn_usage) = generate_turn_prefix_summary(
                &preparation.turn_prefix_messages,
                request,
                custom_instructions,
                callbacks,
            )
            .await?;
            let merged =
                format!("{history_text}\n\n---\n\n**Turn Context (split turn):**\n\n{turn_text}");
            let usage = history_usage.map_or(turn_usage, |history_usage| {
                combine_usage(&history_usage, &turn_usage)
            });
            (merged, usage)
        } else {
            generate_summary_with_usage(
                &preparation.messages_to_summarize,
                request,
                custom_instructions,
                preparation.previous_summary.as_deref(),
                callbacks,
            )
            .await?
        };

    let (read_files, modified_files) = compute_file_lists(&preparation.file_ops);
    let summary = format!(
        "{summary}{}",
        format_file_operations(&read_files, &modified_files)
    );
    Ok(CompactionResult {
        summary,
        first_kept_entry_id: preparation.first_kept_entry_id.clone(),
        tokens_before: preparation.tokens_before,
        estimated_tokens_after: None,
        usage: Some(summary_usage),
        details: Some(details_value(&read_files, &modified_files)),
    })
}

/// Options of `generateBranchSummary`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct BranchSummaryOptions {
    /// Shared summarization request.
    pub request: SummarizationRequest,
    /// Additional focus appended to the default instructions.
    pub custom_instructions: Option<String>,
    /// Use custom instructions instead of the default prompt.
    pub replace_instructions: bool,
    /// Tokens reserved from the model context window (default 16384).
    pub reserve_tokens: Option<u64>,
}

impl BranchSummaryOptions {
    /// Construct branch-summary options with upstream defaults.
    #[must_use]
    pub const fn new(request: SummarizationRequest) -> Self {
        Self {
            request,
            custom_instructions: None,
            replace_instructions: false,
            reserve_tokens: None,
        }
    }
}

/// `generateBranchSummary`: select branch context within budget and summarize
/// it. Failures are part of the result, as upstream.
#[must_use]
pub async fn generate_branch_summary(
    entries: &[&Entry],
    options: &BranchSummaryOptions,
) -> BranchSummaryResult {
    let reserve_tokens = options.reserve_tokens.unwrap_or(16_384);
    let context_window = if options.request.model.context_window == 0 {
        128_000
    } else {
        options.request.model.context_window
    };
    let token_budget = context_window.saturating_sub(reserve_tokens);
    let preparation = prepare_branch_entries(entries, token_budget);
    if preparation.messages.is_empty() {
        return BranchSummaryResult {
            summary: Some("No content to summarize".to_owned()),
            usage: None,
            read_files: None,
            modified_files: None,
            aborted: false,
            error: None,
        };
    }

    let llm_messages = context_to_llm(&preparation.messages);
    let conversation_text = serialize_conversation(&llm_messages);
    let prompt = branch_prompt(
        &conversation_text,
        options.custom_instructions.as_deref(),
        options.replace_instructions,
    );
    let context = summarization_context(prompt, options.request.sources.now_ms());
    let mut callbacks = RetryCallbacks::default();
    let response = complete_summarization(&options.request, &context, &mut callbacks).await;
    if response.stop_reason == ovo_ai::types::content::StopReason::Aborted {
        return BranchSummaryResult {
            summary: None,
            usage: None,
            read_files: None,
            modified_files: None,
            aborted: true,
            error: None,
        };
    }
    if let Some(failure) = summarization_failure(&response, "Branch summarization") {
        return BranchSummaryResult {
            summary: None,
            usage: None,
            read_files: None,
            modified_files: None,
            aborted: false,
            error: Some(failure),
        };
    }
    if has_tool_call(&response) {
        return BranchSummaryResult {
            summary: None,
            usage: None,
            read_files: None,
            modified_files: None,
            aborted: false,
            error: Some("Branch summarization attempted to call a tool".to_owned()),
        };
    }

    let mut summary = format!("{BRANCH_SUMMARY_PREAMBLE}{}", response_text(&response));
    let (read_files, modified_files) = compute_file_lists(&preparation.file_ops);
    summary.push_str(&format_file_operations(&read_files, &modified_files));
    if summary.is_empty() {
        "No summary generated".clone_into(&mut summary);
    }
    BranchSummaryResult {
        summary: Some(summary),
        usage: Some(response.usage),
        read_files: Some(read_files),
        modified_files: Some(modified_files),
        aborted: false,
        error: None,
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::panic,
        clippy::indexing_slicing,
        clippy::shadow_unrelated,
        reason = "unit tests use fixed inputs and independent cases in sequence"
    )]
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    use ovo_ai::options::SimpleStreamOptions;
    use ovo_ai::stream::{AssistantStream, DoneReason};
    use ovo_ai::types::content::StopReason;
    use ovo_ai::types::message::AssistantMessage;
    use ovo_session::SystemSources;
    use ovo_testkit::faux::{
        FauxMessageOptions, FauxOptions, faux_assistant_message_with, faux_provider, faux_text,
        faux_tool_call,
    };

    use super::*;
    use crate::compaction::prepare::CompactionPreparation;
    use crate::compaction::summary::FileOperations;
    use crate::compaction::testutil::user_message;

    type Recorded = Arc<Mutex<Vec<(TranscriptContext, SimpleStreamOptions)>>>;

    fn summary_message(text: &str) -> AssistantMessage {
        let mut message =
            faux_assistant_message_with(vec![faux_text(text)], &FauxMessageOptions::default());
        message.usage.input = 10;
        message.usage.output = 10;
        message.usage.total_tokens = 20;
        message
    }

    fn recording_stream(
        responses: Arc<Mutex<VecDeque<AssistantMessage>>>,
        records: Recorded,
    ) -> Arc<dyn StreamFn> {
        Arc::new(
            move |_model: &Model, context: TranscriptContext, options: SimpleStreamOptions| {
                records.lock().expect("records").push((context, options));
                let response = responses
                    .lock()
                    .expect("responses")
                    .pop_front()
                    .unwrap_or_else(|| summary_message("default summary"));
                let reason = match response.stop_reason {
                    StopReason::Length => DoneReason::Length,
                    StopReason::ToolUse => DoneReason::ToolUse,
                    _ => DoneReason::Stop,
                };
                let base = response.clone();
                AssistantStream::spawn(base, 4, move |mut sender| async move {
                    sender.replace(response).await.ok();
                    sender.done(reason).await.ok();
                })
                .unwrap_or_else(|error| panic!("spawn stream: {error}"))
            },
        )
    }

    fn fixture(responses: Vec<AssistantMessage>) -> (SummarizationRequest, Recorded) {
        let records: Recorded = Arc::new(Mutex::new(Vec::new()));
        let queue = Arc::new(Mutex::new(responses.into_iter().collect::<VecDeque<_>>()));
        let faux = faux_provider(FauxOptions::default()).expect("faux");
        let mut model = faux.get_model().clone();
        model.id = "test-model".to_owned();
        model.reasoning = false;
        model.context_window = 200_000;
        model.max_tokens = 8_192;
        let request = SummarizationRequest {
            stream_fn: recording_stream(queue, Arc::clone(&records)),
            model,
            options: SimpleStreamOptions::default(),
            thinking_level: ModelThinkingLevel::Medium,
            session_id: None,
            retry: None,
            sources: Arc::new(SystemSources),
            signal: CancellationToken::new(),
        };
        (request, records)
    }

    fn preparation(split: bool, history: bool) -> CompactionPreparation {
        CompactionPreparation {
            first_kept_entry_id: "entry-keep".to_owned(),
            messages_to_summarize: if history {
                vec![user_message("Summarize this.")]
            } else {
                Vec::new()
            },
            turn_prefix_messages: if split {
                vec![user_message("Summarize this.")]
            } else {
                Vec::new()
            },
            is_split_turn: split,
            tokens_before: 100,
            previous_summary: split.then(|| "previous checkpoint".to_owned()),
            file_ops: FileOperations::default(),
            settings: crate::compaction::CompactionSettings::default(),
        }
    }

    fn prompt_text(recorded: &(TranscriptContext, SimpleStreamOptions)) -> String {
        ovo_ai::json::to_string(&recorded.0.messages()).expect("messages json")
    }

    #[tokio::test(flavor = "current_thread")]
    async fn reasoning_is_used_only_for_reasoning_models_and_non_off_levels() {
        // Ports compaction-summary-reasoning.test.ts L76-L97 and L232-L270.
        let (mut request, records) = fixture(vec![
            summary_message("## Goal\nTest summary"),
            summary_message("x"),
        ]);
        request.model.reasoning = true;
        let mut callbacks = RetryCallbacks::default();
        let (text, usage) = generate_summary_with_usage(
            &[user_message("Summarize this.")],
            &request,
            None,
            None,
            &mut callbacks,
        )
        .await
        .expect("summary");
        assert_eq!(text, "## Goal\nTest summary");
        assert_eq!(usage.input, 10);
        assert_eq!(
            records.lock().expect("records")[0].1.reasoning,
            Some(ovo_ai::types::model::ThinkingLevel::Medium)
        );

        request.thinking_level = ModelThinkingLevel::Off;
        generate_summary_with_usage(
            &[user_message("Summarize this.")],
            &request,
            None,
            None,
            &mut callbacks,
        )
        .await
        .expect("summary");
        assert_eq!(records.lock().expect("records")[1].1.reasoning, None);

        let (mut non_reasoning, non_records) = fixture(vec![summary_message("x")]);
        non_reasoning.thinking_level = ModelThinkingLevel::Medium;
        generate_summary_with_usage(
            &[user_message("Summarize this.")],
            &non_reasoning,
            None,
            None,
            &mut callbacks,
        )
        .await
        .expect("summary");
        assert_eq!(non_records.lock().expect("records")[0].1.reasoning, None);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn routing_sessions_are_fresh_and_cache_retention_is_none() {
        // Ports compaction-summary-reasoning.test.ts L105-L129.
        let (mut request, records) = fixture(vec![summary_message("one"), summary_message("two")]);
        let mut callbacks = RetryCallbacks::default();
        for _ in 0..2 {
            generate_summary_with_usage(
                &[user_message("Summarize this.")],
                &request,
                None,
                None,
                &mut callbacks,
            )
            .await
            .expect("summary");
        }
        {
            let records = records.lock().expect("records");
            assert_eq!(records.len(), 2);
            assert!(
                records
                    .iter()
                    .all(|(_, options)| options.base.cache_retention == Some(CacheRetention::None))
            );
            assert_ne!(records[0].1.base.session_id, records[1].1.base.session_id);
        }

        request.session_id = Some("current-routing-session".to_owned());
        request.options.tool_choice = Some(ovo_ai::types::tool::ToolChoice::Auto);
        let context = summarization_context("Summarize".to_owned(), 1);
        complete_summarization(&request, &context, &mut callbacks).await;
        let records = records.lock().expect("records");
        let (_, options) = &records[2];
        assert_eq!(
            options.base.session_id.as_deref(),
            Some("current-routing-session")
        );
        assert_eq!(options.base.cache_retention, Some(CacheRetention::None));
        assert_eq!(
            options.tool_choice,
            Some(ovo_ai::types::tool::ToolChoice::Auto)
        );
        drop(records);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn split_turn_preserves_previous_summary_and_uses_turn_prefix_prompt() {
        // Ports compaction-summary-reasoning.test.ts L131-L172 (#9652 and #11058).
        let (request, records) = fixture(vec![summary_message("turn prefix summary")]);
        let mut callbacks = RetryCallbacks::default();
        let result = compact(
            &preparation(true, false),
            &request,
            Some("keep migration decisions"),
            &mut callbacks,
        )
        .await
        .expect("compact");
        assert_eq!(records.lock().expect("records").len(), 1);
        assert!(result.summary.contains("previous checkpoint"));
        let prompt = prompt_text(&records.lock().expect("records")[0]);
        assert!(
            prompt.contains("# Conversation\\n[User]: Summarize this."),
            "{prompt}"
        );
        assert!(prompt.contains("# Instructions\\nThe messages above are earlier context from an ongoing conversation."), "{prompt}");
        assert!(
            prompt.contains("Additional focus: keep migration decisions"),
            "{prompt}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tool_call_and_length_responses_are_rejected_with_exact_labels() {
        // Ports compaction-summary-reasoning.test.ts L174-L230.
        let mut tool_response = summary_message("");
        tool_response.content = vec![faux_tool_call(
            "read",
            serde_json::json!({"path":"README.md"})
                .as_object()
                .cloned()
                .expect("arguments"),
            Some("tool-call-1"),
        )];
        tool_response.stop_reason = StopReason::ToolUse;
        let (request, _) = fixture(vec![tool_response]);
        let mut callbacks = RetryCallbacks::default();
        let error = generate_summary_with_usage(
            &[user_message("Summarize this.")],
            &request,
            None,
            None,
            &mut callbacks,
        )
        .await
        .expect_err("tool call rejection");
        assert_eq!(error.to_string(), "Summarization attempted to call a tool");

        let mut length_response = summary_message("partial");
        length_response.stop_reason = StopReason::Length;
        let (request, _) = fixture(vec![length_response.clone()]);
        let error = generate_summary_with_usage(
            &[user_message("Summarize this.")],
            &request,
            None,
            None,
            &mut callbacks,
        )
        .await
        .expect_err("length rejection");
        assert_eq!(
            error.to_string(),
            "Summarization failed: generation hit the token cap and the summary is incomplete"
        );

        let mut tool_turn = summary_message("");
        tool_turn.content = vec![faux_tool_call(
            "read",
            serde_json::json!({"path":"README.md"})
                .as_object()
                .cloned()
                .expect("arguments"),
            Some("tool-call-1"),
        )];
        tool_turn.stop_reason = StopReason::ToolUse;
        let (request, _) = fixture(vec![tool_turn]);
        let error = compact(&preparation(true, false), &request, None, &mut callbacks)
            .await
            .expect_err("split tool rejection");
        assert_eq!(
            error.to_string(),
            "Turn prefix summarization attempted to call a tool"
        );

        let (request, _) = fixture(vec![length_response]);
        let error = compact(&preparation(true, false), &request, None, &mut callbacks)
            .await
            .expect_err("split length rejection");
        assert_eq!(
            error.to_string(),
            "Turn prefix summarization failed: generation hit the token cap and the summary is incomplete"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn split_turn_combines_usage_and_marks_total_not_provider_supplied() {
        // Ports compaction-summary-reasoning.test.ts L299-L319.
        let (request, _) = fixture(vec![summary_message("history"), summary_message("turn")]);
        let mut callbacks = RetryCallbacks::default();
        let result = compact(&preparation(true, true), &request, None, &mut callbacks)
            .await
            .expect("compact");
        let usage = result.usage.expect("usage");
        assert_eq!(usage.input, 20);
        assert_eq!(usage.output, 20);
        assert_eq!(usage.total_tokens, 40);
        assert_eq!(usage.cost.total_from_provider, Some(false));
        assert!(result.summary.contains("history"));
        assert!(result.summary.contains("**Turn Context (split turn):**"));
        assert!(result.summary.contains("turn"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn branch_summary_reasoning_tool_choice_and_failures() {
        // Ports branch-summarization.test.ts L47-L133.
        use crate::compaction::testutil::{refs, user};
        let entries = [user("branch-user", None, "Abandoned request")];
        let response = summary_message("summary");
        let (mut request, records) = fixture(vec![response.clone(), response.clone(), response]);
        request.model.reasoning = true;
        request.thinking_level = ModelThinkingLevel::Xhigh;
        let options = BranchSummaryOptions {
            request: request.clone(),
            custom_instructions: None,
            replace_instructions: false,
            reserve_tokens: None,
        };
        let result = generate_branch_summary(&refs(&entries), &options).await;
        assert!(result.error.is_none(), "{result:?}");
        assert_eq!(
            records.lock().expect("records")[0].1.reasoning,
            Some(ovo_ai::types::model::ThinkingLevel::Xhigh)
        );
        assert_eq!(records.lock().expect("records")[0].1.tool_choice, None);

        let mut off_options = options.clone();
        off_options.request.thinking_level = ModelThinkingLevel::Off;
        let _ = generate_branch_summary(&refs(&entries), &off_options).await;
        assert_eq!(records.lock().expect("records")[1].1.reasoning, None);

        let mut plain_options = options.clone();
        plain_options.request.model.reasoning = false;
        plain_options.request.thinking_level = ModelThinkingLevel::High;
        let _ = generate_branch_summary(&refs(&entries), &plain_options).await;
        assert_eq!(records.lock().expect("records")[2].1.reasoning, None);

        let mut tool_response = summary_message("");
        tool_response.content = vec![faux_tool_call(
            "read",
            serde_json::json!({"path":"README.md"})
                .as_object()
                .cloned()
                .expect("arguments"),
            Some("tool-call-1"),
        )];
        tool_response.stop_reason = StopReason::ToolUse;
        let (request, _) = fixture(vec![tool_response]);
        let options = BranchSummaryOptions {
            request,
            custom_instructions: None,
            replace_instructions: false,
            reserve_tokens: None,
        };
        let result = generate_branch_summary(&refs(&entries), &options).await;
        assert_eq!(
            result.error.as_deref(),
            Some("Branch summarization attempted to call a tool")
        );

        let mut length_response = summary_message("partial");
        length_response.stop_reason = StopReason::Length;
        let (request, _) = fixture(vec![length_response]);
        let options = BranchSummaryOptions {
            request,
            custom_instructions: None,
            replace_instructions: false,
            reserve_tokens: None,
        };
        let result = generate_branch_summary(&refs(&entries), &options).await;
        assert_eq!(
            result.error.as_deref(),
            Some(
                "Branch summarization failed: generation hit the token cap and the summary is incomplete"
            )
        );
    }

    #[test]
    fn prepare_branch_entries_applies_context_edits() {
        // Ports branch-summarization.test.ts L135-L183.
        use crate::compaction::branch::prepare_branch_entries;
        use crate::compaction::testutil::{assistant, context_edit, refs, user};
        let entries = [
            user("u1", None, "Investigate login"),
            assistant("failed", Some("u1"), "FAILED_ATTEMPT", 10, 1, 0, 0),
            context_edit("e1", Some("failed"), "failed", Value::Null),
            assistant("ok", Some("e1"), "ORIGINAL_TEXT", 10, 1, 0, 0),
            context_edit(
                "e2",
                Some("ok"),
                "ok",
                serde_json::json!({"content":"REPLACED_TEXT"}),
            ),
        ];
        let serialized = ovo_ai::json::to_string(
            &prepare_branch_entries(&refs(&entries), 100_000)
                .messages
                .iter()
                .map(ContextMessage::as_map)
                .collect::<Vec<_>>(),
        )
        .expect("messages json");
        assert!(serialized.contains("Investigate login"));
        assert!(!serialized.contains("FAILED_ATTEMPT"));
        assert!(!serialized.contains("ORIGINAL_TEXT"));
        assert!(serialized.contains("REPLACED_TEXT"));
    }
}
