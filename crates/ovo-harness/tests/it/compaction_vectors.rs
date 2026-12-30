//! Replay of upstream pure compaction vectors.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use ovo_agent::StreamFn;
use ovo_ai::options::{CacheRetention, SimpleStreamOptions};
use ovo_ai::retry::{RetryCallbacks, RetryPolicy};
use ovo_ai::stream::{AssistantStream, DoneReason, ErrorReason};
use ovo_ai::transcript::TranscriptContext;
use ovo_ai::types::content::StopReason;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::{AssistantMessage, Message};
use ovo_ai::types::model::{Model, ModelThinkingLevel};
use ovo_harness::compaction::{
    BranchSummaryOptions, CompactionPreparation, CompactionSettings, FileOperations,
    SummarizationRequest, collect_entries_for_branch_summary, compact, complete_summarization,
    compute_file_lists, estimate_context_tokens, estimate_projected_context_tokens,
    estimate_tokens, extract_file_ops_from_message, find_cut_point, find_turn_start_index,
    format_file_operations, generate_branch_summary, last_assistant_usage, prepare_branch_entries,
    prepare_compaction, serialize_conversation, should_compact, summarization_failure,
};
use ovo_harness::convert::convert_to_llm;
use ovo_session::{
    ContextMessage, Entry, LeafSelector, NewSessionOptions, Session, Sources, SystemSources,
    build_session_projection,
};
use ovo_testkit::support::vector_cases;
use secrecy::ExposeSecret as _;
use serde_json::{Map, Value, json};

use super::support::assert_json_equal;

struct VectorSources {
    now: i64,
    ids: Mutex<VecDeque<String>>,
}

impl Sources for VectorSources {
    fn now_ms(&self) -> i64 {
        self.now
    }

    fn random_uuid(&self) -> String {
        self.uuid_v7()
    }

    fn uuid_v7(&self) -> String {
        self.ids
            .lock()
            .expect("ids")
            .pop_front()
            .expect("recorded fresh routing id")
    }
}

fn array(input: &Value, key: &str) -> Vec<Value> {
    input
        .get(key)
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
}

fn object(value: &Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

fn entries(input: &Value) -> Vec<Entry> {
    array(input, "entries")
        .iter()
        .map(|value| Entry::from_map(object(value)))
        .collect()
}

fn entry_refs(entries: &[Entry]) -> Vec<&Entry> {
    entries.iter().collect()
}

fn context_messages(values: &[Value]) -> Vec<ContextMessage> {
    values
        .iter()
        .map(|value| ContextMessage::from_map(object(value)))
        .collect()
}

fn settings(value: &Value) -> CompactionSettings {
    serde_json::from_value(value.clone()).unwrap_or_default()
}

fn file_ops_json(file_ops: &FileOperations) -> Value {
    serde_json::to_value(file_ops).expect("fileOps json")
}

fn context_json(messages: &[ContextMessage]) -> Value {
    Value::Array(
        messages
            .iter()
            .map(|message| Value::Object(message.as_map().clone()))
            .collect(),
    )
}

fn preparation_json(preparation: Option<CompactionPreparation>) -> Value {
    preparation.map_or(Value::Null, |preparation| {
        serde_json::to_value(preparation).expect("preparation json")
    })
}

fn preparation_from(value: &Value) -> CompactionPreparation {
    serde_json::from_value(value.clone()).expect("preparation")
}

fn cut_point_json(cut: ovo_harness::compaction::CutPointResult) -> Value {
    json!({
        "firstKeptEntryIndex": cut.first_kept_entry_index,
        "turnStartIndex": cut.turn_start_index.map_or(-1_i64, |index| index as i64),
        "isSplitTurn": cut.is_split_turn,
    })
}

fn usage_estimate_json(estimate: ovo_ai::estimate::ContextUsageEstimate) -> Value {
    json!({
        "tokens": estimate.tokens,
        "usageTokens": estimate.usage_tokens,
        "trailingTokens": estimate.trailing_tokens,
        "lastUsageIndex": estimate.last_usage_index,
    })
}

fn thinking_level(value: Option<&Value>) -> ModelThinkingLevel {
    value
        .and_then(Value::as_str)
        .and_then(|text| serde_json::from_str::<ModelThinkingLevel>(&format!("\"{text}\"")).ok())
        .unwrap_or(ModelThinkingLevel::Off)
}

struct RecordingStream {
    responses: Mutex<VecDeque<AssistantMessage>>,
    requests: Mutex<Vec<Value>>,
}

impl RecordingStream {
    fn new(values: &[Value]) -> Arc<Self> {
        let responses = values
            .iter()
            .map(|value| {
                serde_json::from_value::<AssistantMessage>(value.clone()).expect("response")
            })
            .collect();
        Arc::new(Self {
            responses: Mutex::new(responses),
            requests: Mutex::new(Vec::new()),
        })
    }
}

fn request_options_json(options: &SimpleStreamOptions) -> Value {
    let mut out = Map::new();
    if let Some(reasoning) = options.reasoning {
        out.insert(
            "reasoning".to_owned(),
            serde_json::to_value(reasoning).expect("reasoning"),
        );
    }
    if let Some(session_id) = &options.base.session_id {
        out.insert("sessionId".to_owned(), json!(session_id));
    }
    if let Some(cache_retention) = options.base.cache_retention {
        out.insert(
            "cacheRetention".to_owned(),
            serde_json::to_value(cache_retention).expect("cache retention"),
        );
    }
    if let Some(api_key) = &options.base.api_key {
        out.insert("apiKey".to_owned(), json!(api_key.expose_secret()));
    }
    if let Some(tool_choice) = &options.tool_choice {
        out.insert(
            "toolChoice".to_owned(),
            serde_json::to_value(tool_choice).expect("tool choice"),
        );
    }
    Value::Object(out)
}

impl StreamFn for RecordingStream {
    fn stream(
        &self,
        model: &Model,
        context: TranscriptContext,
        options: SimpleStreamOptions,
    ) -> Result<AssistantStream, ovo_agent::RunFailure> {
        self.requests.lock().expect("requests").push(json!({
            "model": model.id,
            "context": {"messages": context.messages()},
            "options": request_options_json(&options),
        }));
        let response = {
            let mut responses = self.responses.lock().expect("responses");
            if responses.len() > 1 {
                responses.pop_front()
            } else {
                responses.front().cloned()
            }
        }
        .expect("scripted response");
        let base = response.clone();
        Ok(
            AssistantStream::spawn(base, 4, move |mut sender| async move {
                let stop = response.stop_reason;
                let error_message = response.error_message.clone().unwrap_or_default();
                sender.replace(response).await.ok();
                match stop {
                    StopReason::Error => {
                        sender.error(ErrorReason::Error, error_message).await.ok();
                    }
                    StopReason::Aborted => {
                        sender.error(ErrorReason::Aborted, error_message).await.ok();
                    }
                    StopReason::Length => {
                        sender.done(DoneReason::Length).await.ok();
                    }
                    StopReason::ToolUse => {
                        sender.done(DoneReason::ToolUse).await.ok();
                    }
                    _ => {
                        sender.done(DoneReason::Stop).await.ok();
                    }
                }
            })
            .expect("spawn recording stream"),
        )
    }
}

fn callbacks(recorded: Arc<Mutex<Vec<Value>>>) -> RetryCallbacks {
    let scheduled = Arc::clone(&recorded);
    let attempt_start = Arc::clone(&recorded);
    let finished = Arc::clone(&recorded);
    RetryCallbacks {
        on_retry_scheduled: Some(Box::new(move |attempt, max_attempts, delay_ms, error| {
            scheduled.lock().expect("callbacks").push(json!({
                "type":"scheduled",
                "attempt":attempt,
                "maxAttempts":max_attempts,
                "delayMs":delay_ms,
                "errorMessage":error,
            }));
        })),
        on_retry_attempt_start: Some(Box::new(move || {
            attempt_start
                .lock()
                .expect("callbacks")
                .push(json!({"type":"attemptStart"}));
        })),
        on_retry_finished: Some(Box::new(move |success, attempt, final_error| {
            let mut object = Map::new();
            object.insert("type".to_owned(), json!("finished"));
            object.insert("success".to_owned(), json!(success));
            object.insert("attempt".to_owned(), json!(attempt));
            if let Some(final_error) = final_error {
                object.insert("finalError".to_owned(), json!(final_error));
            }
            finished
                .lock()
                .expect("callbacks")
                .push(Value::Object(object));
        })),
    }
}

fn parse_retry(value: &Value) -> Option<RetryPolicy> {
    if value.is_null() {
        None
    } else {
        serde_json::from_value(value.clone()).expect("retry policy")
    }
}

fn fresh_id_sources(input: &Value, expected: &Value) -> Arc<VectorSources> {
    let caller_session = input.get("sessionId").and_then(Value::as_str).or_else(|| {
        input
            .get("options")
            .and_then(|options| options.get("sessionId"))
            .and_then(Value::as_str)
    });
    let ids = expected
        .get("requests")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|request| {
            request
                .get("options")
                .and_then(|options| options.get("sessionId"))
                .and_then(Value::as_str)
        })
        .filter(|id| Some(*id) != caller_session)
        .map(str::to_owned)
        .collect();
    Arc::new(VectorSources {
        now: input.get("t0").and_then(Value::as_i64).unwrap_or(0),
        ids: Mutex::new(ids),
    })
}

fn summarization_request(
    input: &Value,
    expected: &Value,
    stream_fn: Arc<dyn StreamFn>,
) -> SummarizationRequest {
    let model = serde_json::from_value::<Model>(input.get("model").cloned().unwrap_or_default())
        .expect("model");
    let mut options = SimpleStreamOptions::default();
    if let Some(api_key) = input.get("apiKey").and_then(Value::as_str) {
        options.base.api_key = Some(secrecy::SecretString::from(api_key.to_owned()));
    }
    if let Some(input_options) = input.get("options").and_then(Value::as_object) {
        if let Some(session_id) = input_options.get("sessionId").and_then(Value::as_str) {
            options.base.session_id = Some(session_id.to_owned());
        }
        if let Some(cache) = input_options.get("cacheRetention").and_then(Value::as_str) {
            options.base.cache_retention =
                serde_json::from_str::<CacheRetention>(&format!("\"{cache}\"")).ok();
        }
        if let Some(tool_choice) = input_options.get("toolChoice") {
            options.tool_choice = serde_json::from_value(tool_choice.clone()).ok();
        }
    }
    let input_session = input
        .get("sessionId")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let session_id = input_session.or(options.base.session_id.clone());
    let mut request = SummarizationRequest::new(
        stream_fn,
        model,
        fresh_id_sources(input, expected),
        tokio_util::sync::CancellationToken::new(),
    );
    request.options = options;
    request.thinking_level = thinking_level(input.get("thinkingLevel"));
    request.session_id = session_id;
    request.retry = parse_retry(input.get("retry").unwrap_or(&Value::Null));
    request
}

fn branch_result_json(result: ovo_harness::compaction::BranchSummaryResult) -> Value {
    let mut out = Map::new();
    if let Some(summary) = result.summary {
        out.insert("summary".to_owned(), json!(summary));
    }
    if let Some(usage) = result.usage {
        out.insert(
            "usage".to_owned(),
            serde_json::to_value(usage).expect("usage"),
        );
    }
    if let Some(read_files) = result.read_files {
        out.insert("readFiles".to_owned(), json!(read_files));
    }
    if let Some(modified_files) = result.modified_files {
        out.insert("modifiedFiles".to_owned(), json!(modified_files));
    }
    if result.aborted {
        out.insert("aborted".to_owned(), json!(true));
    }
    if let Some(error) = result.error {
        out.insert("error".to_owned(), json!(error));
    }
    Value::Object(out)
}

fn branch_preparation_json(prepared: ovo_harness::compaction::BranchPreparation) -> Value {
    json!({
        "messages": context_json(&prepared.messages),
        "fileOps": file_ops_json(&prepared.file_ops),
        "totalTokens": prepared.total_tokens,
    })
}

fn run_pure_case(case: &Value) -> Option<Value> {
    let input = case.get("input").expect("input");
    let op = input.get("op").and_then(Value::as_str).expect("op");
    match op {
        "estimateTokens" => Some(json!(
            array(input, "messages")
                .iter()
                .map(|message| estimate_tokens(&object(message)))
                .collect::<Vec<_>>()
        )),
        "calculateContextTokens" => Some(json!(
            array(input, "usages")
                .iter()
                .map(|value| {
                    let usage = serde_json::from_value(value.clone()).expect("usage");
                    ovo_ai::estimate::calculate_context_tokens(&usage)
                })
                .collect::<Vec<_>>()
        )),
        "getLastAssistantUsage" => {
            let entries = entries(input);
            let refs = entry_refs(&entries);
            Some(last_assistant_usage(&refs).map_or(Value::Null, |usage| {
                serde_json::to_value(usage).expect("usage")
            }))
        }
        "estimateContextTokens" => {
            let messages = context_messages(&array(input, "messages"));
            Some(usage_estimate_json(estimate_context_tokens(&messages)))
        }
        "shouldCompact" => Some(json!(
            array(input, "cases")
                .iter()
                .map(|case| {
                    should_compact(
                        case.get("tokens").and_then(Value::as_u64).unwrap_or(0),
                        case.get("window").and_then(Value::as_u64).unwrap_or(0),
                        &settings(case.get("settings").unwrap_or(&Value::Null)),
                    )
                })
                .collect::<Vec<_>>()
        )),
        "findCutPoint" => {
            let entries = entries(input);
            let refs = entry_refs(&entries);
            let end = refs.len();
            Some(json!(
                array(input, "budgets")
                    .iter()
                    .filter_map(Value::as_u64)
                    .map(|budget| { cut_point_json(find_cut_point(&refs, 0, end, budget)) })
                    .collect::<Vec<_>>()
            ))
        }
        "findTurnStartIndex" => {
            let entries = entries(input);
            let refs = entry_refs(&entries);
            Some(json!(
                array(input, "queries")
                    .iter()
                    .map(|query| {
                        find_turn_start_index(
                            &refs,
                            query.get("entryIndex").and_then(Value::as_u64).unwrap_or(0) as usize,
                            query.get("startIndex").and_then(Value::as_u64).unwrap_or(0) as usize,
                        )
                        .map_or(-1_i64, |index| index as i64)
                    })
                    .collect::<Vec<_>>()
            ))
        }
        "prepareCompaction" => {
            let entries = entries(input);
            let refs = entry_refs(&entries);
            Some(preparation_json(prepare_compaction(
                &refs,
                settings(input.get("settings").unwrap_or(&Value::Null)),
            )))
        }
        "estimateProjectedContextTokens" => {
            let entries = entries(input);
            let refs = entry_refs(&entries);
            let projection = build_session_projection(&refs, LeafSelector::Last);
            Some(usage_estimate_json(estimate_projected_context_tokens(
                &projection,
                &refs,
            )))
        }
        "largeSession" => {
            let entries = entries(input);
            let refs = entry_refs(&entries);
            let end = refs.len();
            let cuts = array(input, "budgets")
                .iter()
                .filter_map(Value::as_u64)
                .map(|budget| cut_point_json(find_cut_point(&refs, 0, end, budget)))
                .collect::<Vec<_>>();
            let preparations = array(input, "settings")
                .iter()
                .map(|value| preparation_json(prepare_compaction(&refs, settings(value))))
                .collect::<Vec<_>>();
            Some(json!({"cutPoints":cuts,"preparations":preparations}))
        }
        "serializeConversation" => {
            let messages = array(input, "messages")
                .iter()
                .map(|value| {
                    serde_json::from_value::<ovo_agent::AgentMessage>(value.clone())
                        .expect("agent message")
                })
                .collect::<Vec<_>>();
            let llm = convert_to_llm(&messages);
            Some(json!({
                "llm": serde_json::to_value(&llm).expect("llm"),
                "text": serialize_conversation(&llm),
            }))
        }
        "fileOps" => {
            let mut ops = FileOperations::default();
            for message in array(input, "messages") {
                extract_file_ops_from_message(&object(&message), &mut ops);
            }
            let (read_files, modified_files) = compute_file_lists(&ops);
            Some(json!({
                "fileOps": file_ops_json(&ops),
                "lists": {"readFiles":read_files,"modifiedFiles":modified_files},
                "formatted": format_file_operations(&read_files, &modified_files),
            }))
        }
        "getSummarizationFailure" => Some(json!(
            array(input, "responses")
                .iter()
                .map(|value| {
                    let response = serde_json::from_value::<AssistantMessage>(value.clone())
                        .expect("response");
                    summarization_failure(
                        &response,
                        input.get("label").and_then(Value::as_str).unwrap_or(""),
                    )
                    .map_or(Value::Null, Value::String)
                })
                .collect::<Vec<_>>()
        )),
        "prepareBranchEntries" => {
            let entries = entries(input);
            let refs = entry_refs(&entries);
            Some(json!(
                array(input, "budgets")
                    .iter()
                    .filter_map(Value::as_u64)
                    .map(|budget| {
                        branch_preparation_json(prepare_branch_entries(&refs, budget))
                    })
                    .collect::<Vec<_>>()
            ))
        }
        "collectEntriesForBranchSummary" => {
            let records = array(input, "entries");
            let session = Session::from_records(
                "/repo",
                NewSessionOptions::default(),
                records,
                Arc::new(SystemSources),
            )
            .expect("branch session");
            Some(json!(array(input,"queries").iter().map(|query| {
                let (selected, common) = collect_entries_for_branch_summary(
                    &session,
                    query.get("oldLeafId").and_then(Value::as_str),
                    query.get("targetId").and_then(Value::as_str),
                );
                json!({
                    "entries": selected.iter().map(|entry| Value::Object(entry.as_map().clone())).collect::<Vec<_>>(),
                    "commonAncestorId": common,
                })
            }).collect::<Vec<_>>()))
        }
        _ => None,
    }
}

async fn run_async_case(case: &Value) -> Option<Value> {
    let input = case.get("input").expect("input");
    let expected = case.get("expected").expect("expected");
    let op = input.get("op").and_then(Value::as_str).expect("op");
    match op {
        "compact" => {
            let recorder = RecordingStream::new(&array(input, "responses"));
            let stream: Arc<dyn StreamFn> = recorder.clone();
            let request = summarization_request(input, expected, stream);
            let preparation = preparation_from(input.get("preparation").expect("preparation"));
            let callback_records = Arc::new(Mutex::new(Vec::new()));
            let mut retry_callbacks = callbacks(Arc::clone(&callback_records));
            let outcome = compact(
                &preparation,
                &request,
                input.get("customInstructions").and_then(Value::as_str),
                &mut retry_callbacks,
            )
            .await;
            let (result, error) = match outcome {
                Ok(result) => (serde_json::to_value(result).expect("result"), Value::Null),
                Err(error) => (Value::Null, json!(error.to_string())),
            };
            Some(json!({
                "requests": recorder.requests.lock().expect("requests").clone(),
                "callbacks": callback_records.lock().expect("callbacks").clone(),
                "result": result,
                "error": error,
            }))
        }
        "completeSummarization" => {
            let recorder = RecordingStream::new(&array(input, "responses"));
            let stream: Arc<dyn StreamFn> = recorder.clone();
            let request = summarization_request(input, expected, stream);
            let messages = array(input.get("context").unwrap_or(&Value::Null), "messages")
                .iter()
                .map(|value| {
                    serde_json::from_value::<Message>(value.clone()).expect("context message")
                })
                .collect();
            let context = ovo_ai::transcript::normalize_context(&Context {
                system_prompt: None,
                messages,
                tools: None,
            });
            let mut retry_callbacks = RetryCallbacks::default();
            let mut result = complete_summarization(&request, &context, &mut retry_callbacks)
                .await
                .expect("summarization");
            // Upstream freezes `Date` at t0, so the stream's terminal timing
            // is exactly zero; Rust's monotonic timer cannot be globally
            // frozen and intentionally does not time historical messages.
            if result.duration_ms.is_none() {
                result.duration_ms = Some(0);
            }
            Some(json!({
                "requests": recorder.requests.lock().expect("requests").clone(),
                "result": serde_json::to_value(Message::Assistant(Box::new(result))).expect("result"),
            }))
        }
        "generateBranchSummary" => {
            let recorder = RecordingStream::new(&array(input, "responses"));
            let stream: Arc<dyn StreamFn> = recorder.clone();
            let request = summarization_request(input, expected, stream);
            let mut options = BranchSummaryOptions::new(request);
            if let Some(branch_options) = input.get("options").and_then(Value::as_object) {
                options.custom_instructions = branch_options
                    .get("customInstructions")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                options.replace_instructions = branch_options
                    .get("replaceInstructions")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                options.reserve_tokens =
                    branch_options.get("reserveTokens").and_then(Value::as_u64);
                if let Some(level) = branch_options.get("thinkingLevel") {
                    options.request.thinking_level = thinking_level(Some(level));
                }
            }
            let entries = entries(input);
            let refs = entry_refs(&entries);
            let result = generate_branch_summary(&refs, options).await;
            Some(json!({
                "requests": recorder.requests.lock().expect("requests").clone(),
                "result": branch_result_json(result),
            }))
        }
        _ => None,
    }
}

/// parity: HARNESS-COMPACTION
/// parity: COMPACT-BRANCH-SUMMARY
/// parity: SESSION-CONTEXT-EDIT
#[test]
fn compaction_pure_vectors() {
    let mut counts = Map::new();
    for case in vector_cases("vectors/harness/compaction.json") {
        let op = case
            .get("input")
            .and_then(|input| input.get("op"))
            .and_then(Value::as_str)
            .expect("op")
            .to_owned();
        *counts.entry(op.clone()).or_insert(json!(0)) =
            json!(counts.get(&op).and_then(Value::as_u64).unwrap_or(0) + 1);
        if matches!(
            op.as_str(),
            "compact" | "completeSummarization" | "generateBranchSummary"
        ) {
            continue;
        }
        let actual = run_pure_case(&case).unwrap_or_else(|| panic!("unhandled op {op}"));
        assert_json_equal(
            case.get("name").and_then(Value::as_str).expect("name"),
            &actual,
            if op == "largeSession" {
                case.get("expected").expect("expected")
            } else {
                case.get("expected")
                    .and_then(|expected| expected.get("result"))
                    .expect("result")
            },
        );
    }
    assert_eq!(counts.len(), 18, "every vector op is accounted for");
}

/// parity: HARNESS-COMPACTION
/// parity: COMPACT-BRANCH-SUMMARY
/// parity: SESSION-CONTEXT-EDIT
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn compaction_model_vectors() {
    let mut aborted_cases = 0;
    for case in vector_cases("vectors/harness/compaction.json") {
        let op = case
            .get("input")
            .and_then(|input| input.get("op"))
            .and_then(Value::as_str)
            .expect("op");
        if !matches!(
            op,
            "compact" | "completeSummarization" | "generateBranchSummary"
        ) {
            continue;
        }
        let actual = run_async_case(&case)
            .await
            .unwrap_or_else(|| panic!("unhandled op {op}"));
        let name = case.get("name").and_then(Value::as_str).expect("name");
        let expected = case.get("expected").expect("expected");
        if name == "compact/aborted-response-text-kept" {
            // HARNESS-12: upstream kept partial text; returning it would let
            // the session replace complete history with an aborted checkpoint.
            aborted_cases += 1;
            let response = &case["input"]["responses"][0];
            assert_eq!(response["stopReason"], "aborted");
            let partial = response["content"][0]["text"]
                .as_str()
                .expect("partial text");
            assert_ne!(partial, "");
            assert_eq!(expected["error"], Value::Null);
            let summary = expected["result"]["summary"]
                .as_str()
                .expect("upstream summary");
            assert_eq!(summary.lines().next(), Some(partial));
            assert_json_equal(
                name,
                &actual,
                &json!({
                    "requests": expected["requests"],
                    "callbacks": expected["callbacks"],
                    "result": null,
                    "error": "Compaction cancelled",
                }),
            );
        } else {
            assert_json_equal(name, &actual, expected);
        }
    }
    assert_eq!(
        aborted_cases, 1,
        "HARNESS-12 requires one frozen abort case"
    );
}
