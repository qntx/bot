//! Replay of upstream harness session vectors.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use futures::{FutureExt, StreamExt};
use ovo_agent::QueueMode;
use ovo_ai::models::{CreateModelsOptions, create_models};
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::types::content::ImageContent;
use ovo_ai::types::model::ModelThinkingLevel;
use ovo_config::SettingsManager;
use ovo_harness::tools::{ToolsOption, parse_tools_option};
use ovo_harness::{
    AgentSession, AgentSessionOptions, BashExecutionOptions, PromptOptions, PromptOutcome,
    SessionEvent, StreamingBehavior,
};
use ovo_session::{CreateOptions, OpenOptions, SessionStore};
use ovo_testkit::support::vector_cases;
use ovo_tools::{LocalExecutor, UserBashResult};
use serde_json::{Map, Value, json};

use super::support::{
    VectorSources, Workers, align_duration_presence, assert_json_equal, bounded, faux_for,
    has_masked_field, mask_wall_clock, normalize_root, normalize_root_text, padded_root, pi_to_ovo,
    record_event, request_recorder, session_lines, sorted_session_files, strings, thinking,
    thinking_wire,
};

fn print_outcome(runtime: &AgentSession) -> Value {
    let messages = runtime
        .messages()
        .iter()
        .map(|message| serde_json::to_value(message).expect("message json"))
        .collect::<Vec<_>>();
    let Some(last) = messages.last() else {
        return json!({"stdout":"","stderr":"","exitCode":0});
    };
    if last.get("role").and_then(Value::as_str) != Some("assistant") {
        return json!({"stdout":"","stderr":"","exitCode":0});
    }
    let stop = last.get("stopReason").and_then(Value::as_str).unwrap_or("");
    if matches!(stop, "error" | "aborted") {
        // print-mode.ts L145-L155: `errorMessage || "Request <stop>"` — the
        // empty string is falsy in JavaScript and falls back exactly like an
        // absent message.
        let error = last
            .get("errorMessage")
            .and_then(Value::as_str)
            .filter(|message| !message.is_empty())
            .map_or_else(|| format!("Request {stop}"), str::to_owned);
        return json!({"stdout":"","stderr":format!("{error}\n"),"exitCode":1});
    }
    let mut stdout = String::new();
    for content in last
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if content.get("type").and_then(Value::as_str) == Some("text") {
            stdout.push_str(content.get("text").and_then(Value::as_str).unwrap_or(""));
            stdout.push('\n');
        }
    }
    if stop == "length" {
        return json!({
            "stdout": stdout,
            "stderr": "Response was truncated: the model reached its output token limit.\n",
            "exitCode": 1,
        });
    }
    json!({"stdout":stdout,"stderr":"","exitCode":0})
}

fn work_files(dir: &Path) -> Value {
    let mut files = Map::new();
    let mut names = std::fs::read_dir(dir)
        .expect("work dir")
        .filter_map(Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    names.sort();
    for name in names {
        let path = dir.join(&name);
        if path.is_file() {
            files.insert(
                name,
                json!(std::fs::read_to_string(path).expect("work file")),
            );
        }
    }
    Value::Object(files)
}

/// Drive a compaction run's private stream to completion and read its
/// outcome. The events are recorded from the session subscription in
/// production order, never from this private copy: upstream records exactly
/// one listener, so the replay must not filter or re-append.
async fn compact_outcome(mut run: ovo_harness::CompactionRun) -> Value {
    while run.next().await.is_some() {}
    match run.outcome().await {
        Ok(result) => json!({
            "result": serde_json::to_value(result).expect("compaction result"),
            "error": Value::Null,
        }),
        Err(error) => json!({"error": error.to_string()}),
    }
}

type BashTask = tokio::task::JoinHandle<Result<UserBashResult, ovo_tools::UserBashError>>;

fn vector_images(value: Option<&Value>) -> Vec<ImageContent> {
    value
        .and_then(Value::as_array)
        .map_or_else(Vec::new, |images| {
            images
                .iter()
                .map(|image| serde_json::from_value::<ImageContent>(image.clone()).expect("image"))
                .collect()
        })
}

fn vector_streaming_behavior(value: Option<&Value>) -> Option<StreamingBehavior> {
    match value.and_then(Value::as_str) {
        Some("steer") => Some(StreamingBehavior::Steer),
        Some("followUp") => Some(StreamingBehavior::FollowUp),
        _ => None,
    }
}

fn vector_queue_mode(value: Option<&Value>) -> QueueMode {
    if value.and_then(Value::as_str) == Some("all") {
        QueueMode::All
    } else {
        QueueMode::OneAtATime
    }
}

fn queue_mode_wire(mode: QueueMode) -> &'static str {
    if matches!(mode, QueueMode::All) {
        "all"
    } else {
        "one-at-a-time"
    }
}

fn bash_result_json(result: &UserBashResult) -> Value {
    let mut object = Map::new();
    object.insert("output".to_owned(), json!(result.output));
    if let Some(exit_code) = result.exit_code {
        object.insert("exitCode".to_owned(), json!(exit_code));
    }
    object.insert("cancelled".to_owned(), json!(result.cancelled));
    object.insert("truncated".to_owned(), json!(result.truncated));
    if let Some(path) = &result.full_output_path {
        object.insert("fullOutputPath".to_owned(), json!(path.to_string_lossy()));
    }
    if let Some(error) = &result.full_output_error {
        object.insert("fullOutputError".to_owned(), json!(error));
    }
    Value::Object(object)
}

/// `runAction` in generate-harness.ts. Queue and abort operations resolve
/// into `actionResults` here; shell execution starts immediately and its
/// promise is settled later from `pendingBash`, exactly like upstream.
async fn run_action(
    runtime: Arc<AgentSession>,
    action: Value,
    results: Arc<Mutex<Vec<Value>>>,
    pending_bash: Arc<Mutex<Vec<Option<BashTask>>>>,
    root: &Path,
) {
    let index = action
        .get("i")
        .and_then(Value::as_u64)
        .expect("action index") as usize;
    let empty_operation = Map::new();
    let operation_object = action
        .get("op")
        .and_then(Value::as_object)
        .unwrap_or_else(|| action.as_object().unwrap_or(&empty_operation));
    let operation = operation_object
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("");
    if operation == "executeBash" {
        let command = operation_object
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let mut options = BashExecutionOptions::default();
        options.exclude_from_context = operation_object
            .get("excludeFromContext")
            .and_then(Value::as_bool);
        let handle = tokio::spawn(async move { runtime.execute_bash(command, options).await });
        pending_bash.lock().expect("pending bash")[index] = Some(handle);
        return;
    }

    let outcome = match operation {
        "steer" | "followUp" => {
            let text = operation_object
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let images = vector_images(operation_object.get("images"));
            // ovo has no extension input handlers, so the wire disposition
            // is always "queued". The expansion error is deliberately
            // dropped here: upstream steer/followUp report it only through
            // extensionRunner.emitError, which the vector format does not
            // record; the dedicated queue_vectors assertion covers it.
            if operation == "steer" {
                runtime
                    .steer(text, images, ovo_harness::InputSource::Interactive)
                    .await
                    .expect("steer");
            } else {
                runtime
                    .follow_up(text, images, ovo_harness::InputSource::Interactive)
                    .await
                    .expect("follow_up");
            }
            json!({"disposition": "queued"})
        }
        "prompt" => {
            let mut options = PromptOptions::default();
            options.images = vector_images(operation_object.get("images"));
            options.streaming_behavior =
                vector_streaming_behavior(operation_object.get("streamingBehavior"));
            let text = operation_object
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            match runtime.prompt(text, options).await {
                Ok(_) => json!({"error": Value::Null}),
                Err(error) => json!({"error": error.to_string()}),
            }
        }
        "clearQueue" => {
            let cleared = runtime.clear_queue().await;
            json!({
                "cleared": {
                    "steering": cleared.steering,
                    "followUp": cleared.follow_up,
                },
            })
        }
        "abort" => {
            runtime.abort().await;
            json!({"error": Value::Null})
        }
        "abortBash" => {
            runtime.abort_bash();
            json!({ "aborted": true })
        }
        "setSteeringMode" => {
            runtime
                .set_steering_mode(vector_queue_mode(operation_object.get("mode")))
                .expect("save steering mode");
            json!({ "steeringMode": queue_mode_wire(runtime.steering_mode()) })
        }
        "setFollowUpMode" => {
            runtime
                .set_follow_up_mode(vector_queue_mode(operation_object.get("mode")))
                .expect("save follow-up mode");
            json!({ "followUpMode": queue_mode_wire(runtime.follow_up_mode()) })
        }
        "reload" => {
            let error = match runtime.reload().await {
                Ok(()) => Value::Null,
                Err(error) => json!(error.to_string()),
            };
            let mut state = json!({
                "steeringMode": queue_mode_wire(runtime.steering_mode()),
                "followUpMode": queue_mode_wire(runtime.follow_up_mode()),
                "activeTools": runtime.active_tool_names(),
                "systemPrompt": runtime.system_prompt(),
            });
            if operation_object
                .get("snapshotCommands")
                .and_then(Value::as_bool)
                == Some(true)
            {
                let resources = runtime.resources();
                let commands = ovo_harness::resources::slash::assemble_rpc_commands(
                    &[],
                    &resources.templates,
                    &resources.skills,
                );
                state.as_object_mut().expect("reload state object").insert(
                    String::from("commands"),
                    Value::Array(
                        commands
                            .iter()
                            .map(|command| Value::Object(command.to_json()))
                            .collect(),
                    ),
                );
            }
            json!({
                "error": error,
                "state": state,
            })
        }
        "write" => {
            let path = operation_object
                .get("path")
                .and_then(Value::as_str)
                .expect("write path");
            let root_text = root.to_string_lossy().into_owned();
            let content = operation_object
                .get("content")
                .and_then(Value::as_str)
                .expect("write content")
                .replace("$ROOT", &root_text);
            let target = root.join(pi_to_ovo(path));
            std::fs::create_dir_all(target.parent().expect("write parent")).expect("write mkdir");
            std::fs::write(target, content).expect("write file");
            json!({ "written": path })
        }
        "remove" => {
            let path = operation_object
                .get("path")
                .and_then(Value::as_str)
                .expect("remove path");
            let target = root.join(pi_to_ovo(path));
            match std::fs::remove_file(&target) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => panic!("remove {}: {error}", target.display()),
            }
            json!({ "removed": path })
        }
        _ => json!({"error": format!("unknown action op {operation}")}),
    };
    results.lock().expect("action results")[index] = outcome;
}

fn action_event_matches(on: &str, event: &SessionEvent) -> bool {
    match on {
        "text_delta" => matches!(
            event,
            SessionEvent::MessageUpdate {
                assistant_message_event: AssistantMessageEvent::TextDelta { .. },
                ..
            }
        ),
        "tool_execution_start" => matches!(event, SessionEvent::ToolExecutionStart { .. }),
        "agent_end" => matches!(event, SessionEvent::AgentEnd { .. }),
        "bash_execution_update" => matches!(event, SessionEvent::BashExecutionUpdate { .. }),
        "compaction_start" => matches!(event, SessionEvent::CompactionStart { .. }),
        _ => false,
    }
}

/// One declared action: unfired until its triggering event arrives, pending
/// while its chained body runs, done when the body settles. Exactly one slot
/// exists per declared action, so a trigger never fires twice and a pending
/// action is never mistaken for an unfired one. Actions run one at a time in
/// fire order on the runner task (upstream's `actionChain.then(...)`);
/// shell executions settle independently through `pending_bash`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActionSlot {
    Unfired,
    Pending,
    Done,
}

type SettlementHold = Arc<Mutex<Option<(usize, tokio::sync::oneshot::Sender<()>)>>>;

pub(super) struct ActionDriver {
    runtime: Arc<AgentSession>,
    actions: Vec<Value>,
    slots: Arc<Mutex<Vec<ActionSlot>>>,
    settlement: SettlementHold,
    results: Arc<Mutex<Vec<Value>>>,
    pending_bash: Arc<Mutex<Vec<Option<BashTask>>>>,
    chain: Arc<ChainState>,
    watch: tokio::sync::watch::Receiver<usize>,
    queue: tokio::sync::mpsc::UnboundedSender<usize>,
    root: PathBuf,
}

/// The chain runner's shared state: every fired index, in fire order, and
/// a watch of the count of bodies the runner has settled. The watch closes
/// the lost-wake race `Notify` would open: `borrow_and_update` marks the
/// current count seen, so a completion landing between the quiescence check
/// and the wait still wakes the waiter through `changed`.
struct ChainState {
    fired: Mutex<Vec<usize>>,
    completed: tokio::sync::watch::Sender<usize>,
}

impl ChainState {
    fn new() -> (Arc<Self>, tokio::sync::watch::Receiver<usize>) {
        let (completed, watch) = tokio::sync::watch::channel(0usize);
        (
            Arc::new(Self {
                fired: Mutex::new(Vec::new()),
                completed,
            }),
            watch,
        )
    }

    /// The queue is empty and the runner is idle.
    fn quiescent(&self) -> bool {
        *self.completed.borrow() == self.fired.lock().expect("chain").len()
    }

    fn complete(&self) {
        self.completed.send_modify(|count| *count += 1);
    }
}

impl ActionDriver {
    pub(super) fn new(runtime: Arc<AgentSession>, actions: Vec<Value>, root: PathBuf) -> Self {
        let action_count = actions.len();
        let slots = Arc::new(Mutex::new(vec![ActionSlot::Unfired; action_count]));
        let settlement: SettlementHold = Arc::new(Mutex::new(None));
        let results = Arc::new(Mutex::new(vec![Value::Null; action_count]));
        let pending_bash = Arc::new(Mutex::new(
            std::iter::repeat_with(|| None).take(action_count).collect(),
        ));
        let (chain, watch) = ChainState::new();
        let (queue, mut receiver) = tokio::sync::mpsc::unbounded_channel::<usize>();
        {
            let runtime = Arc::clone(&runtime);
            let actions = actions.clone();
            let slots = Arc::clone(&slots);
            let settlement_runner = Arc::clone(&settlement);
            let results = Arc::clone(&results);
            let pending_bash = Arc::clone(&pending_bash);
            let chain = Arc::clone(&chain);
            let root = root.clone();
            tokio::spawn(async move {
                while let Some(index) = receiver.recv().await {
                    let mut action = actions[index].clone();
                    action["i"] = json!(index);
                    run_action(
                        Arc::clone(&runtime),
                        action,
                        Arc::clone(&results),
                        Arc::clone(&pending_bash),
                        &root,
                    )
                    .await;
                    slots.lock().expect("slots")[index] = ActionSlot::Done;
                    let release = settlement_runner
                        .lock()
                        .expect("settlement")
                        .take_if(|(trigger, _)| *trigger == index)
                        .map(|(_, release)| release);
                    if let Some(release) = release {
                        release.send(()).expect("release held task");
                    }
                    chain.complete();
                }
            });
        }
        Self {
            runtime,
            actions,
            slots,
            settlement,
            results,
            pending_bash,
            chain,
            watch,
            queue,
            root,
        }
    }

    // Subscription delivery can lag settlement. Keep the post-run worker behind
    // the last agent_end action, or the first delta reload if no end action exists.
    // The returned receiver fires when the held worker is parked: regression
    // tests of the settlement ordering checkpoint on it before releasing the
    // hold through a delta.
    fn hold_settlement(&self, workers: &Workers) -> Option<tokio::sync::oneshot::Receiver<()>> {
        let trigger = self
            .actions
            .iter()
            .rposition(|action| action["on"] == "agent_end")
            .or_else(|| {
                self.actions.iter().position(|action| {
                    action["on"] == "text_delta" && action["op"]["type"] == "reload"
                })
            });
        trigger.map(|index| {
            let held = workers.hold_after(1);
            *self.settlement.lock().expect("settlement") = Some((index, held.release));
            held.entered
        })
    }

    fn has_settlement(&self) -> bool {
        self.settlement.lock().expect("settlement").is_some()
    }

    fn fire(&self, index: usize) {
        {
            let mut slots = self.slots.lock().expect("slots");
            if slots[index] != ActionSlot::Unfired {
                return;
            }
            slots[index] = ActionSlot::Pending;
        }
        self.chain.fired.lock().expect("chain").push(index);
        self.queue.send(index).expect("action runner alive");
    }

    fn handle_event(&self, event: &SessionEvent) {
        let indices = self
            .actions
            .iter()
            .enumerate()
            .filter_map(|(index, action)| {
                (self.slots.lock().expect("slots")[index] == ActionSlot::Unfired
                    && action_event_matches(
                        action.get("on").and_then(Value::as_str).unwrap_or(""),
                        event,
                    ))
                .then_some(index)
            })
            .collect::<Vec<_>>();
        for index in indices {
            self.fire(index);
        }
    }

    /// Await the chain's quiescence: every action body that will ever run has
    /// finished and transitioned its slot to `Done`. Actions declared but never
    /// fired stay `Unfired` and count into `unfiredActions`.
    async fn settle_chain(&self) {
        let mut watch = self.watch.clone();
        loop {
            let target = self.chain.fired.lock().expect("chain").len();
            if *watch.borrow_and_update() >= target {
                break;
            }
            watch.changed().await.expect("chain runner alive");
        }
    }

    async fn resolve_pending_bash(&self) {
        let indices = {
            let pending = self.pending_bash.lock().expect("pending bash");
            pending
                .iter()
                .enumerate()
                .filter_map(|(index, handle)| handle.as_ref().map(|_| index))
                .collect::<Vec<_>>()
        };
        for index in indices {
            let handle = self.pending_bash.lock().expect("pending bash")[index].take();
            let Some(handle) = handle else {
                continue;
            };
            let value = match handle.await.expect("bash task") {
                Ok(result) => json!({"result": bash_result_json(&result)}),
                Err(error) => json!({"error": error.to_string()}),
            };
            self.results.lock().expect("action results")[index] = value;
        }
    }

    async fn run_after_idle(&self, operations: &[Value]) {
        for operation in operations {
            let index = self.results.lock().expect("action results").len();
            self.results
                .lock()
                .expect("action results")
                .push(Value::Null);
            self.pending_bash.lock().expect("pending bash").push(None);
            let mut action = operation.clone();
            action["i"] = json!(index);
            run_action(
                Arc::clone(&self.runtime),
                action,
                Arc::clone(&self.results),
                Arc::clone(&self.pending_bash),
                &self.root,
            )
            .await;
            // Idle operations are sequential in the generator; without
            // settling each shell execution here their output chunks race.
            self.resolve_pending_bash().await;
        }
    }

    fn unfired_count(&self) -> usize {
        self.slots
            .lock()
            .expect("slots")
            .iter()
            .filter(|slot| **slot == ActionSlot::Unfired)
            .count()
    }

    pub(super) fn results(&self) -> Vec<Value> {
        self.results.lock().expect("action results").clone()
    }
}

/// One subscription event of the replay: record it in emission order,
/// fire matching actions into the chain, and trigger the declared abort or
/// chained compaction exactly once. Recording never filters the compaction
/// events of a manual compact chained off an abort: the subscription is the
/// single upstream listener, so its order is the expectation's order.
fn handle_prompt_event(
    runtime: &Arc<AgentSession>,
    prompt_input: &Value,
    event: &SessionEvent,
    abort_spawned: &mut bool,
    compaction_task: &mut Option<tokio::task::JoinHandle<Value>>,
    action_driver: Option<&ActionDriver>,
    events: &mut Vec<Value>,
) {
    let omit_bash_chunk = prompt_input
        .get("omitBashChunkEvents")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        && matches!(event, SessionEvent::BashExecutionUpdate { .. });
    if !omit_bash_chunk && let Some(recorded) = record_event(event) {
        events.push(recorded);
    }
    if let Some(driver) = action_driver {
        driver.handle_event(event);
    }
    if *abort_spawned {
        return;
    }
    let Some(abort) = prompt_input.get("abort") else {
        return;
    };
    let on = abort.get("on").and_then(Value::as_str);
    let text_delta = matches!(
        event,
        SessionEvent::MessageUpdate {
            assistant_message_event: AssistantMessageEvent::TextDelta { .. },
            ..
        }
    );
    if on == Some("text_delta") && text_delta {
        *abort_spawned = true;
        if abort.get("action").and_then(Value::as_str) == Some("compact") {
            let runtime = Arc::clone(runtime);
            *compaction_task = Some(tokio::spawn(async move {
                let run = runtime.compact(None).await;
                compact_outcome(run).await
            }));
        } else {
            let runtime = Arc::clone(runtime);
            tokio::spawn(async move {
                runtime.abort().await;
            });
        }
    } else if (on == Some("tool_execution_start")
        && matches!(event, SessionEvent::ToolExecutionStart { .. }))
        || (on == Some("compaction_start") && matches!(event, SessionEvent::CompactionStart { .. }))
    {
        *abort_spawned = true;
        let runtime = Arc::clone(runtime);
        let delay = abort.get("delayMs").and_then(Value::as_u64).unwrap_or(0);
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
            runtime.abort().await;
        });
    }
}

struct PromptDrainState<'a> {
    runtime: &'a Arc<AgentSession>,
    prompt_input: &'a Value,
    abort_spawned: bool,
    compaction_task: Option<tokio::task::JoinHandle<Value>>,
}

impl PromptDrainState<'_> {
    fn process(
        &mut self,
        event: &SessionEvent,
        action_driver: Option<&ActionDriver>,
        events: &mut Vec<Value>,
    ) {
        handle_prompt_event(
            self.runtime,
            self.prompt_input,
            event,
            &mut self.abort_spawned,
            &mut self.compaction_task,
            action_driver,
            events,
        );
    }

    /// Every immediately available subscription event, in order.
    fn drain_ready(
        &mut self,
        subscription: &mut ovo_harness::SessionEvents,
        action_driver: Option<&ActionDriver>,
        events: &mut Vec<Value>,
    ) {
        while let Some(Some(event)) = subscription.next().now_or_never() {
            self.process(&event, action_driver, events);
        }
    }

    /// Await `work` while the subscription keeps flowing into the event
    /// record: upstream's listener never pauses, and ovo's routes stall the
    /// producer at 256 unpolled events, so no replay await is monolithic.
    async fn concurrently<T>(
        &mut self,
        subscription: &mut ovo_harness::SessionEvents,
        action_driver: Option<&ActionDriver>,
        events: &mut Vec<Value>,
        work: impl Future<Output = T>,
    ) -> T {
        tokio::pin!(work);
        loop {
            tokio::select! {
                biased;
                event = subscription.next() => {
                    match event {
                        Some(event) => self.process(&event, action_driver, events),
                        None => return (&mut work).await,
                    }
                }
                output = &mut work => return output,
            }
        }
    }

    /// Process events until the action chain is quiescent and no further
    /// event is immediately available. The chain settles actions upstream
    /// awaited before reading `actionResults`; events the actions themselves
    /// cause are part of the record, so quiescence and channel emptiness are
    /// both required before the loop may end.
    async fn settle(
        &mut self,
        subscription: &mut ovo_harness::SessionEvents,
        action_driver: Option<&ActionDriver>,
        events: &mut Vec<Value>,
    ) {
        let Some(driver) = action_driver else {
            self.drain_ready(subscription, None, events);
            tokio::task::yield_now().await;
            self.drain_ready(subscription, None, events);
            return;
        };
        let mut watch = driver.watch.clone();
        loop {
            self.drain_ready(subscription, Some(driver), events);
            if driver.chain.quiescent() {
                break;
            }
            tokio::select! {
                biased;
                event = subscription.next() => {
                    match event {
                        Some(event) => self.process(&event, Some(driver), events),
                        None => break,
                    }
                }
                _changed = watch.changed() => {}
            }
        }
        driver.settle_chain().await;
        // The chain's last completions can emit trailing events through the
        // runtime's own tasks; yield once so they land before the final pass.
        tokio::task::yield_now().await;
        self.drain_ready(subscription, Some(driver), events);
    }

    async fn finish_idle_actions(
        &mut self,
        subscription: &mut ovo_harness::SessionEvents,
        driver: &ActionDriver,
        after_idle: &[Value],
        events: &mut Vec<Value>,
    ) {
        self.concurrently(
            subscription,
            Some(driver),
            events,
            driver.resolve_pending_bash(),
        )
        .await;
        self.concurrently(
            subscription,
            Some(driver),
            events,
            driver.run_after_idle(after_idle),
        )
        .await;
        self.settle(subscription, Some(driver), events).await;
    }
}

fn set_tmp_mode(tmp: &Path, mode: u32) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        std::fs::set_permissions(tmp, std::fs::Permissions::from_mode(mode)).expect("chmod tmp");
    }
    #[cfg(not(unix))]
    {
        let _ = (tmp, mode);
        panic!("tmpMode requires unix permissions");
    }
}

pub(super) async fn run_idle_actions(
    runtime: &Arc<AgentSession>,
    prompt_input: &Value,
    subscription: &mut ovo_harness::SessionEvents,
    driver: &ActionDriver,
    after_idle: &[Value],
    events: &mut Vec<Value>,
) {
    let mut drain = PromptDrainState {
        runtime,
        prompt_input,
        abort_spawned: false,
        compaction_task: None,
    };
    drain
        .finish_idle_actions(subscription, driver, after_idle, events)
        .await;
}

/// The scenario tmp dir's complete `pi-bash-*.log` inventory, exactly like
/// upstream's `readdirSync(tmpDir)` scan. Results report the spill paths
/// they know about, but the expectation covers every spill file the shell
/// wrote — including one no result path mentions — so the replay enumerates
/// the directory rather than trusting result bookkeeping. Multiple spill
/// files keep distinct keys so a stray second file can never be hidden by
/// overwriting the first.
pub(super) fn spill_files_json(tmp: &Path) -> Option<Value> {
    let mut names = std::fs::read_dir(tmp)
        .expect("tmp dir")
        .map(|entry| {
            entry
                .expect("tmp entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .filter(|name| name.starts_with("pi-bash-") && name.to_ascii_lowercase().ends_with(".log"))
        .collect::<Vec<_>>();
    names.sort();
    if names.is_empty() {
        return None;
    }
    let mut files = Map::new();
    for (index, name) in names.into_iter().enumerate() {
        let content = std::fs::read_to_string(tmp.join(&name)).expect("spill file");
        let key = if index == 0 {
            "pi-bash-$HEX.log".to_owned()
        } else {
            name
        };
        files.insert(key, json!(content));
    }
    Some(Value::Object(files))
}

pub(super) async fn run_case(case: &Value) -> usize {
    let name = case.get("name").and_then(Value::as_str).expect("case name");
    let input = case.get("input").expect("input");
    let expected = case.get("expected").expect("expected").clone();
    let record_retry_options = input
        .get("recordRetryOptions")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    // Upstream's scenarioRoot: realpathSync(os.tmpdir()) plus
    // mkdtemp("ovo-harness-") and a padding directory, exactly 128 characters.
    let temp_root = std::fs::canonicalize(std::env::temp_dir()).expect("canonical tempdir");
    let temp = tempfile::Builder::new()
        .prefix("ovo-harness-")
        .tempdir_in(temp_root)
        .expect("tempdir");
    let root = padded_root(temp.path());
    let root_text = root.to_string_lossy().into_owned();
    let work = root.join("work");
    let agent = root.join("agent");
    let sessions = root.join("sessions");
    let home = root.join("home");
    let tmp = root.join("tmp");
    for dir in [&work, &agent, &sessions, &home, &tmp] {
        std::fs::create_dir_all(dir).expect("case dir");
    }
    if let Some(mode) = input.get("tmpMode").and_then(Value::as_u64) {
        let mode = u32::try_from(mode).expect("tmp mode");
        set_tmp_mode(&tmp, mode);
    }
    for (file, content) in input
        .get("files")
        .and_then(Value::as_object)
        .expect("files")
    {
        let target = work.join(pi_to_ovo(file));
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).expect("input parent");
        }
        std::fs::write(target, content.as_str().expect("file text")).expect("write input");
    }
    for (file, content) in input
        .get("agentFiles")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default()
    {
        let target = agent.join(pi_to_ovo(&file));
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).expect("agent file parent");
        }
        std::fs::write(target, content.as_str().expect("agent file text"))
            .expect("write agent input");
    }
    if let Some(seed) = input.get("seed") {
        let file = seed.get("file").and_then(Value::as_str).expect("seed file");
        let mut bytes = String::new();
        for line in seed
            .get("lines")
            .and_then(Value::as_array)
            .expect("seed lines")
        {
            bytes.push_str(
                &ovo_ai::json::to_string(line)
                    .expect("seed line json")
                    .replace("$ROOT", &root_text),
            );
            bytes.push('\n');
        }
        std::fs::write(sessions.join(file), bytes).expect("write seed session");
    }

    let faux = faux_for(input);
    let models = create_models(CreateModelsOptions::default());
    models.set_provider(Arc::clone(&faux.provider));
    let models = Arc::new(models);
    let now = input.get("t0").and_then(Value::as_i64).expect("t0");
    let first_session_id = expected
        .get("phases")
        .and_then(Value::as_array)
        .and_then(|phases| phases.first())
        .and_then(|phase| phase.get("sessionLines"))
        .and_then(Value::as_array)
        .and_then(|lines| lines.first())
        .and_then(|line| line.get("id"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| {
            // `no-api-key` writes no session lines; the id is still visible in
            // the would-be session file name `<iso>_<uuid>.jsonl`.
            expected
                .get("phases")
                .and_then(Value::as_array)
                .and_then(|phases| phases.first())
                .and_then(|phase| phase.get("sessionFile"))
                .and_then(Value::as_str)
                .and_then(|name| name.rsplit('_').next())
                .and_then(|stem| stem.strip_suffix(".jsonl"))
                .map(str::to_owned)
        });
    let mut ids = std::collections::VecDeque::new();
    let opens_seeded_session = input
        .get("phases")
        .and_then(Value::as_array)
        .and_then(|phases| phases.first())
        .is_some_and(|phase| phase.get("open").and_then(Value::as_bool) == Some(true));
    if !opens_seeded_session {
        ids.push_back(first_session_id.expect("vector session id"));
    }
    let mut previous_summary_id: Option<&str> = None;
    for request in expected
        .get("phases")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(|phase| {
            phase
                .get("prompts")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
        })
        .flat_map(|prompt| {
            prompt
                .get("requests")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
        })
    {
        let is_summarization = request
            .get("context")
            .and_then(|context| context.get("messages"))
            .and_then(Value::as_array)
            .and_then(|messages| messages.first())
            .and_then(|message| message.get("content"))
            .and_then(Value::as_str)
            .is_some_and(|content| {
                content.starts_with("You are a context summarization assistant.")
            });
        let id = request
            .get("options")
            .and_then(|options| options.get("sessionId"))
            .and_then(Value::as_str);
        if is_summarization
            && let Some(id) = id
            && previous_summary_id != Some(id)
        {
            ids.push_back(id.to_owned());
        }
        if is_summarization {
            previous_summary_id = id;
        }
    }
    // Upstream mints a routing id for a summarization whose stream then fails
    // before dispatch (`sessionId ?? uuidv7()` in completeSummarization); no
    // request records that consumption. The vector input declares the count
    // and the replay feeds deterministic placeholders in their place — ahead
    // of the summarization ids of the observed requests, where the mint
    // happened. The values never reach an expectation.
    let unobserved = input
        .get("unobservedRoutingIds")
        .and_then(Value::as_u64)
        .unwrap_or_default() as usize;
    for index in (0..unobserved).rev() {
        let placeholder = format!("ffffffff-0000-7000-8000-{index:012x}");
        if ids.len() > usize::from(!opens_seeded_session) {
            ids.insert(1, placeholder);
        } else {
            ids.push_back(placeholder);
        }
    }
    let sources = Arc::new(VectorSources::new(now, ids));

    let mut actual_phases = Vec::new();
    let mut previous_file: Option<PathBuf> = input
        .get("seed")
        .and_then(|seed| seed.get("file"))
        .and_then(Value::as_str)
        .map(|file| sessions.join(file));
    let mut byte_checked = 0usize;
    for (phase_index, phase_input) in input
        .get("phases")
        .and_then(Value::as_array)
        .expect("input phases")
        .iter()
        .enumerate()
    {
        let store = SessionStore::new(&agent, sources.clone());
        let create = phase_input.get("create").expect("create");
        let session = if phase_input.get("open").and_then(Value::as_bool) == Some(true) {
            store
                .open(previous_file.as_ref().expect("previous session file"), {
                    let mut options = OpenOptions::default();
                    options.session_dir = Some(sessions.clone());
                    options
                })
                .expect("open session")
        } else {
            store
                .create(&work.to_string_lossy(), {
                    let mut options = CreateOptions::default();
                    options.session_dir = Some(sessions.clone());
                    options
                })
                .expect("create session")
        };
        let settings_manager = input.get("settingsFiles").map_or_else(
            || {
                let settings_document = input
                    .get("settings")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                SettingsManager::in_memory(settings_document)
            },
            |settings_files| {
                // File-backed settings of the reload scenarios: upstream writes
                // the project document at `.pi/settings.json`, ovo reads `.ovo`.
                if let Some(agent_document) = settings_files.get("agent") {
                    let json =
                        ovo_ai::json::to_string(agent_document).expect("agent settings json");
                    std::fs::write(agent.join("settings.json"), format!("{json}\n"))
                        .expect("write agent settings");
                }
                if let Some(project_document) = settings_files.get("project") {
                    let project_dir = work.join(".ovo");
                    std::fs::create_dir_all(&project_dir).expect("project settings dir");
                    let json =
                        ovo_ai::json::to_string(project_document).expect("project settings json");
                    std::fs::write(project_dir.join("settings.json"), format!("{json}\n"))
                        .expect("write project settings");
                }
                SettingsManager::load(&ovo_config::AgentDir::new(agent.clone()), &work, true)
            },
        );
        let workers = Arc::new(Workers::default());
        let mut options = AgentSessionOptions::new(
            work.clone(),
            Arc::clone(&models),
            settings_manager,
            Arc::new(LocalExecutor::new()),
            workers.clone(),
            sources.clone(),
            PathBuf::from(
                input
                    .get("packageDir")
                    .and_then(Value::as_str)
                    .expect("packageDir"),
            ),
        );
        options.shell_temp_dir = Some(tmp.clone());
        options.shell_bin_dir = Some(agent.join("bin"));
        options.home = home.clone();
        if input.get("resources").and_then(Value::as_bool) == Some(true) {
            // The reload scenarios load skills, prompt templates and context
            // files off the real tree; the reload then re-reads them through
            // the loader's retained options.
            let resource_options =
                ovo_harness::resources::ResourceOptions::new(&work, &agent, &home, true);
            options.resource_loader =
                ovo_harness::resources::ResourceLoader::load(resource_options, &options.settings);
        }
        if let Some(model_id) = create.get("model").and_then(Value::as_str) {
            options.model = Some(
                faux.models()
                    .iter()
                    .find(|model| model.id == model_id)
                    .expect("create model")
                    .clone(),
            );
        }
        options.thinking_level = thinking(create.get("thinkingLevel").and_then(Value::as_str))
            .map(ModelThinkingLevel::from);
        options.tools = if create.get("noTools").and_then(Value::as_str) == Some("all") {
            ToolsOption::None
        } else if create.get("tools").is_some() {
            parse_tools_option(Some(strings(create, "tools")), false, false).expect("tools")
        } else {
            ToolsOption::Default
        };
        options.exclude_tools = strings(create, "excludeTools");
        let runtime = Arc::new(AgentSession::new(options, session).await.expect("runtime"));
        let created = json!({
            "model": runtime.model().map(|model| format!("{}/{}", model.provider, model.id)),
            "thinkingLevel": thinking_wire(runtime.thinking_level()),
            "activeTools": runtime.active_tool_names(),
            "systemPrompt": runtime.system_prompt(),
            "modelFallbackMessage": runtime.model_fallback_message(),
        });
        let mut actual_prompts = Vec::new();
        for prompt_input in create_prompts(phase_input) {
            sources.set_now(now + prompt_input.get("at").and_then(Value::as_i64).unwrap_or(0));
            let calls_before = faux.state.lock().expect("faux state").call_count;
            let requests = Arc::new(Mutex::new(Vec::new()));
            faux.set_responses(request_recorder(
                prompt_input
                    .get("responses")
                    .and_then(Value::as_array)
                    .expect("responses"),
                &requests,
                record_retry_options,
            ));
            let mut error = None;
            let mut events = Vec::new();
            let mut compact = None;
            let actions = prompt_input
                .get("actions")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let after_idle = prompt_input
                .get("afterIdle")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let has_action_replay =
                prompt_input.get("actions").is_some() || prompt_input.get("afterIdle").is_some();
            let action_driver = has_action_replay
                .then(|| ActionDriver::new(Arc::clone(&runtime), actions, root.clone()));
            let compact_input = prompt_input.get("compact");
            if compact_input.is_none()
                && let Some(driver) = &action_driver
            {
                driver.hold_settlement(&workers);
            }
            let gated = action_driver
                .as_ref()
                .is_some_and(ActionDriver::has_settlement);
            if let Some(compact_input) = compact_input {
                // The upstream vector records the session subscription in
                // production order; the compaction run's private stream only
                // drives the outcome.
                let mut subscription = runtime.subscribe();
                let run = runtime
                    .compact(
                        compact_input
                            .get("customInstructions")
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                    )
                    .await;
                let mut drain = PromptDrainState {
                    runtime: &runtime,
                    prompt_input: &prompt_input,
                    abort_spawned: false,
                    compaction_task: None,
                };
                let outcome = drain
                    .concurrently(
                        &mut subscription,
                        action_driver.as_ref(),
                        &mut events,
                        compact_outcome(run),
                    )
                    .await;
                compact = Some(outcome);
                drain
                    .settle(&mut subscription, action_driver.as_ref(), &mut events)
                    .await;
                if let Some(driver) = &action_driver {
                    drain
                        .finish_idle_actions(&mut subscription, driver, &after_idle, &mut events)
                        .await;
                }
                drain.drain_ready(&mut subscription, action_driver.as_ref(), &mut events);
            } else {
                // The upstream vector records the session subscription, not a
                // prompt-private copy. That subscription is also the only channel
                // still alive for bash executions started after the run settles.
                let mut subscription = runtime.subscribe();
                let mut prompt_options = PromptOptions::default();
                prompt_options.images = vector_images(prompt_input.get("images"));
                prompt_options.streaming_behavior =
                    vector_streaming_behavior(prompt_input.get("streamingBehavior"));
                let prompt_result = runtime
                    .prompt(
                        prompt_input
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned(),
                        prompt_options,
                    )
                    .await;
                match prompt_result {
                    Ok(PromptOutcome::Started(mut run)) => {
                        let mut drain = PromptDrainState {
                            runtime: &runtime,
                            prompt_input: &prompt_input,
                            abort_spawned: false,
                            compaction_task: None,
                        };
                        loop {
                            tokio::select! {
                                biased;
                                event = async {
                                    if gated {
                                        bounded(&runtime, subscription.next()).await
                                    } else {
                                        subscription.next().await
                                    }
                                } => {
                                    if let Some(event) = event {
                                        drain.process(&event, action_driver.as_ref(), &mut events);
                                    } else {
                                        while run.next().await.is_some() {}
                                        break;
                                    }
                                }
                                next = run.next() => {
                                    if next.is_none() {
                                        break;
                                    }
                                }
                            }
                        }
                        drain
                            .settle(&mut subscription, action_driver.as_ref(), &mut events)
                            .await;
                        if let Some(driver) = &action_driver {
                            drain
                                .finish_idle_actions(
                                    &mut subscription,
                                    driver,
                                    &after_idle,
                                    &mut events,
                                )
                                .await;
                        }
                        if let Some(task) = drain.compaction_task.take() {
                            // The chained compaction's events were recorded
                            // from the subscription in production order
                            // already; the join carries only its outcome.
                            let outcome = drain
                                .concurrently(
                                    &mut subscription,
                                    action_driver.as_ref(),
                                    &mut events,
                                    async move { task.await.expect("compaction task") },
                                )
                                .await;
                            compact = Some(outcome);
                            drain
                                .settle(&mut subscription, action_driver.as_ref(), &mut events)
                                .await;
                        }
                        drain.drain_ready(&mut subscription, action_driver.as_ref(), &mut events);
                        // Upstream's `prompt` promise rejects when the post-run
                        // compaction check throws; the runner's outcome channel
                        // is that rejection.
                        if let Err(outcome_error) = run.outcome().await {
                            error = Some(outcome_error.to_string());
                        }
                    }
                    Ok(_) => {}
                    Err(prompt_error) => {
                        error = Some(prompt_error.to_string());
                        // The run never starts, so the vector expects no events;
                        // draining the subscription proves none leaked — a
                        // wrongful `agent_settled` would land here. A rejected
                        // prompt has no run events that could spawn aborts or
                        // compactions, so those drivers stay empty.
                        let mut drain = PromptDrainState {
                            runtime: &runtime,
                            prompt_input: &prompt_input,
                            abort_spawned: false,
                            compaction_task: None,
                        };
                        drain.drain_ready(&mut subscription, action_driver.as_ref(), &mut events);
                        // After-idle actions (write, reload) run regardless of
                        // the prompt outcome upstream, so a rejected prompt can
                        // still correct the settings for the next one.
                        if let Some(driver) = &action_driver {
                            drain
                                .concurrently(
                                    &mut subscription,
                                    action_driver.as_ref(),
                                    &mut events,
                                    driver.run_after_idle(&after_idle),
                                )
                                .await;
                            drain
                                .settle(&mut subscription, action_driver.as_ref(), &mut events)
                                .await;
                        }
                    }
                }
            }
            if gated {
                assert!(
                    !action_driver.as_ref().expect("driver").has_settlement(),
                    "missing settlement trigger"
                );
                bounded(&runtime, workers.join()).await;
            } else {
                workers.join().await;
            }
            let print = error.as_ref().map_or_else(
                || print_outcome(&runtime),
                |error| json!({"stdout":"","stderr":format!("{error}\n"),"exitCode":1}),
            );
            let mut actual = Map::new();
            if let Some(compact) = compact {
                actual.insert("compact".to_owned(), compact);
            }
            actual.insert(
                "requests".to_owned(),
                json!(requests.lock().expect("requests").clone()),
            );
            actual.insert(
                "callCount".to_owned(),
                json!(faux.state.lock().expect("faux state").call_count - calls_before),
            );
            actual.insert("events".to_owned(), json!(events));
            if let Some(driver) = action_driver {
                actual.insert("actionResults".to_owned(), json!(driver.results()));
                actual.insert("unfiredActions".to_owned(), json!(driver.unfired_count()));
            }
            actual.insert("error".to_owned(), error.map_or(Value::Null, Value::String));
            actual.insert("print".to_owned(), print);
            actual.insert("systemPrompt".to_owned(), json!(runtime.system_prompt()));
            actual.insert("activeTools".to_owned(), json!(runtime.active_tool_names()));
            actual.insert("pendingResponses".to_owned(), json!(faux.pending_count()));
            actual_prompts.push(Value::Object(actual));
            sources.set_now(now);
        }
        runtime.close().await;
        let file = runtime.session_file().expect("session file");
        previous_file = Some(file.clone());
        let file_name = file
            .file_name()
            .expect("session file name")
            .to_string_lossy()
            .into_owned();
        let raw_lines = if file.exists() {
            session_lines(&file)
        } else {
            Vec::new()
        };
        let expected_lines = expected
            .get("phases")
            .and_then(Value::as_array)
            .and_then(|phases| phases.get(phase_index))
            .and_then(|phase| phase.get("sessionLines"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for ((raw, _actual_line), expected_line) in raw_lines.iter().zip(expected_lines.iter()) {
            // Key order is construction-dependent upstream: agent-loop.ts L368 and
            // withToolChanges L377-L384 put timestamp before toolsAdded/toolsRemoved,
            // while ai/utils/transcript.ts L17-L22 and L89-L95 put toolsAdded first.
            // A serde struct cannot reproduce both orders; session files are specified
            // by value, so tool-carrying system messages are parity class `key-order`.
            let key_order_system = expected_line.get("message").is_some_and(|message| {
                message.get("role").and_then(Value::as_str) == Some("system")
                    && (message.get("toolsAdded").is_some()
                        || message.get("toolsRemoved").is_some())
            });
            if !has_masked_field(expected_line) && !key_order_system {
                let expected_text =
                    ovo_ai::json::to_string(&normalize_root(expected_line, &root_text))
                        .expect("expected line json");
                let actual_text = normalize_root_text(raw, &root_text);
                if actual_text != expected_text {
                    let split = actual_text
                        .bytes()
                        .zip(expected_text.bytes())
                        .position(|(actual, expected)| actual != expected)
                        .unwrap_or_else(|| actual_text.len().min(expected_text.len()));
                    panic!(
                        "{name}: session line bytes differ at byte {split}; actual len {} expected len {}\nactual context: {}\nexpected context: {}",
                        actual_text.len(),
                        expected_text.len(),
                        &actual_text
                            [split.saturating_sub(160)..(split + 240).min(actual_text.len())],
                        &expected_text
                            [split.saturating_sub(160)..(split + 240).min(expected_text.len())],
                    );
                }
                byte_checked += 1;
            }
        }
        actual_phases.push(json!({
            "created": created,
            "prompts": actual_prompts,
            "sessionFiles": sorted_session_files(&sessions),
            "sessionFile": file_name,
            "sessionLines": if file.exists() {
                json!(raw_lines.into_iter().map(|(_, line)| line).collect::<Vec<_>>())
            } else {
                Value::Null
            },
        }));
    }

    assert!(
        sources.ids_exhausted(),
        "{name}: over-derived routing ids — the derivation minted session or summarization ids upstream never consumed"
    );
    let mut actual_object = Map::new();
    actual_object.insert("phases".to_owned(), json!(actual_phases));
    actual_object.insert("workFiles".to_owned(), work_files(&work));
    if input.get("tmpMode").is_some() {
        set_tmp_mode(&tmp, 0o755);
    }
    if let Some(spill_files) = spill_files_json(&tmp) {
        actual_object.insert("spillFiles".to_owned(), spill_files);
    }
    let mut actual = normalize_root(&Value::Object(actual_object), &root_text);
    let expected = normalize_root(&expected, &root_text);
    align_duration_presence(&mut actual, &expected);
    let actual = mask_wall_clock(&actual);
    let expected = mask_wall_clock(&expected);
    assert_json_equal(name, &actual, &expected);
    println!("{name}: pass byte_lines={byte_checked}");
    byte_checked
}

fn create_prompts(phase_input: &Value) -> Vec<Value> {
    phase_input
        .get("prompts")
        .and_then(Value::as_array)
        .expect("prompts")
        .clone()
}

fn has_abort(case: &Value) -> bool {
    case.get("input")
        .and_then(|input| input.get("phases"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(|phase| {
            phase
                .get("prompts")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
        })
        .any(|prompt| prompt.get("abort").is_some())
}

fn has_action_replay(case: &Value) -> bool {
    case.get("input")
        .and_then(|input| input.get("phases"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(|phase| {
            phase
                .get("prompts")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
        })
        .any(|prompt| prompt.get("actions").is_some() || prompt.get("afterIdle").is_some())
}

/// parity: HARNESS-SESSION
/// parity: RUNTIME-RECOVERY
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn harness_session_vectors_without_realtime_aborts() {
    for case in vector_cases("vectors/harness/session.json") {
        if !has_abort(&case) && !has_action_replay(&case) {
            run_case(&case).await;
        }
    }
}

/// parity: HARNESS-SESSION
/// parity: RUNTIME-RECOVERY
#[tokio::test(flavor = "current_thread")]
async fn harness_session_vectors_realtime_aborts() {
    for case in vector_cases("vectors/harness/session.json") {
        if has_abort(&case) && !has_action_replay(&case) {
            run_case(&case).await;
        }
    }
}

/// parity: HARNESS-COMPACTION-SESSION
/// parity: RUNTIME-RECOVERY
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn harness_compaction_session_vectors_without_realtime_aborts() {
    for case in vector_cases("vectors/harness/compaction-session.json") {
        if !has_abort(&case) {
            run_case(&case).await;
        }
    }
}

/// parity: HARNESS-COMPACTION-SESSION
/// parity: RUNTIME-RECOVERY
#[tokio::test(flavor = "current_thread")]
async fn harness_compaction_session_vectors_realtime_aborts() {
    for case in vector_cases("vectors/harness/compaction-session.json") {
        if has_abort(&case) {
            run_case(&case).await;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReloadOp {
    Finish,
    Delta,
    Reload,
}

async fn reload_order(case: &Value, order: &[ReloadOp], gated: bool) {
    use ReloadOp::{Delta, Finish, Reload};

    let input = &case["input"];
    let prompt = &input["phases"][0]["prompts"][0];
    let faux = faux_for(input);
    faux.set_responses(request_recorder(
        prompt["responses"].as_array().expect("responses"),
        &Arc::default(),
        false,
    ));
    let temp = tempfile::tempdir().expect("tempdir");
    let root = temp.path();
    let sources = super::sources();
    let session = SessionStore::new(root.join("agent"), sources.clone())
        .create(&root.to_string_lossy(), CreateOptions::default())
        .expect("session");
    let workers = Arc::new(Workers::default());
    let options = AgentSessionOptions::new(
        root.to_owned(),
        super::models_with(&faux),
        SettingsManager::in_memory(Map::new()),
        Arc::new(LocalExecutor::new()),
        workers.clone(),
        sources,
        root.to_owned(),
    );
    let runtime = Arc::new(AgentSession::new(options, session).await.expect("runtime"));
    let actions = prompt["actions"].as_array().expect("actions").clone();
    let driver = ActionDriver::new(runtime.clone(), actions, root.to_owned());
    let mut subscription = runtime.subscribe();
    let field = "/phases/0/prompts/0/actionResults/0/error";
    let mut held_entered = None;
    let expected = if gated {
        held_entered = driver.hold_settlement(&workers);
        case["expected"].pointer(field).expect("pi reload error")
    } else {
        &Value::Null
    };
    let replay = async {
        let text = prompt["text"].as_str().expect("text").to_owned();
        let mut run = super::support::prompt_run(&runtime, text, vec![]).await;
        for (index, op) in order.iter().enumerate() {
            let prior = &order[..index];
            match op {
                Finish => {
                    while !matches!(
                        run.next().await.expect("agent end"),
                        SessionEvent::AgentEnd { .. }
                    ) {}
                    if let Some(entered) = &mut held_entered {
                        entered.await.expect("post-run worker");
                        assert!(run.next().now_or_never().is_none(), "{order:?}");
                        continue;
                    }
                }
                Delta => {
                    loop {
                        let event = subscription.next().await.expect("first delta");
                        driver.handle_event(&event);
                        if action_event_matches("text_delta", &event) {
                            break;
                        }
                    }
                    // The chain runner needs its own tick: the reload body
                    // completes on the runner task before its result can be
                    // read, exactly like upstream's awaited actionChain.
                    driver.settle_chain().await;
                    assert_eq!(
                        driver.results()[0].get("error"),
                        Some(expected),
                        "{order:?} {field}"
                    );
                    assert!(!driver.has_settlement(), "{order:?}");
                    // The trigger fired and released the hold: settlement is
                    // ungated from here, so a later Finish consumes the
                    // settled event instead of checkpointing the park.
                    held_entered = None;
                    if !prior.contains(&Finish) || !gated {
                        continue;
                    }
                }
                Reload => {
                    if prior.contains(&Delta) {
                        runtime.reload().await.expect("settled");
                    } else {
                        assert!(
                            matches!(
                                runtime.reload().await,
                                Err(ovo_harness::ReloadError::Streaming)
                            ),
                            "{order:?}"
                        );
                    }
                    continue;
                }
            }
            assert!(
                matches!(
                    run.next().await,
                    Some(SessionEvent::AgentSettled { aborted: false })
                ),
                "{order:?}"
            );
        }
        assert!(
            run.next().await.is_none(),
            "event after settlement in {order:?}"
        );
        run.outcome().await.expect("outcome");
        loop {
            let event = subscription.next().await.expect("subscription settlement");
            driver.handle_event(&event);
            if matches!(event, SessionEvent::AgentSettled { .. }) {
                break;
            }
        }
        assert_eq!(driver.unfired_count(), 0, "missed delta in {order:?}");
        workers.join().await;
        runtime.close().await;
    };
    bounded(&runtime, Box::pin(replay)).await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn reload_orders() {
    use ReloadOp::{Delta, Finish, Reload};

    let case = vector_cases("vectors/harness/reload.json")
        .into_iter()
        .find(|case| case["name"] == "reload-errors")
        .expect("reload-errors");
    reload_order(&case, &[Finish, Delta], false).await;
    // Reload may precede Delta or follow both, so Delta must immediately
    // precede Finish whenever it comes first.
    for len in 2..=4 {
        for delta in (0..len).rev() {
            for finish in 0..len {
                if finish == delta || finish > delta + 1 {
                    continue;
                }
                let mut order = vec![Reload; len];
                order[delta] = Delta;
                order[finish] = Finish;
                reload_order(&case, &order, true).await;
            }
        }
    }
}

/// parity: RES-RELOAD
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn harness_reload_vectors() {
    for case in vector_cases("vectors/harness/reload.json") {
        run_case(&case).await;
    }
}

/// Recording a manual compaction chained off `text_delta` keeps the session
/// subscription's real emission order without filtering compaction events or
/// re-appending a private stream at the end.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn compact_on_delta_order() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = super::provider();
    let runtime = Arc::new(super::runtime(temp.path(), &faux).await);
    let prompt_input = json!({"abort": {"on": "text_delta", "action": "compact"}});
    let mut drain = PromptDrainState {
        runtime: &runtime,
        prompt_input: &prompt_input,
        abort_spawned: false,
        compaction_task: None,
    };
    let mut events = Vec::new();
    // Feed a deliberately interleaved sequence: if `handle_prompt_event`
    // filtered compaction events out of the subscription, `compaction_start`
    // and `compaction_end` would vanish instead of being recorded in order.
    let interleaved = [
        SessionEvent::CompactionStart {
            reason: ovo_harness::agent_session::events::CompactionReason::Manual,
        },
        SessionEvent::AgentSettled { aborted: true },
        SessionEvent::CompactionEnd {
            reason: ovo_harness::agent_session::events::CompactionReason::Manual,
            result: None,
            aborted: false,
            will_retry: false,
            error_message: Some(String::from("nothing to compact")),
        },
    ];
    for event in &interleaved {
        drain.process(event, None, &mut events);
    }
    let types: Vec<&str> = events
        .iter()
        .filter_map(|event| event.get("type").and_then(Value::as_str))
        .collect();
    assert_eq!(
        types,
        vec!["compaction_start", "agent_settled", "compaction_end"],
        "compaction events on the subscription must be recorded in emission order"
    );
    runtime.close().await;

    // Also prove the real production compact-on-delta scenario replays with
    // subscription order intact.
    let case = vector_cases("vectors/harness/compaction-session.json")
        .into_iter()
        .find(|case| case["name"] == "manual-compact-during-response")
        .expect("manual-compact-during-response vector");
    run_case(&case).await;
}

/// `print_outcome` mirrors upstream's `errorMessage || "Request <stop>"`:
/// an empty `errorMessage` is falsy in JavaScript and falls back to
/// `"Request error"` / `"Request aborted"`, never printing a blank line.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn empty_terminal_error() {
    use ovo_ai::types::content::StopReason;
    use ovo_testkit::faux::{
        FauxMessageOptions, FauxResponseStep, faux_assistant_message_with, faux_text,
    };

    for (stop_reason, error_message, expected_stderr) in [
        (StopReason::Error, Some(String::new()), "Request error\n"),
        (
            StopReason::Aborted,
            Some(String::new()),
            "Request aborted\n",
        ),
        (StopReason::Error, Some(String::from("boom")), "boom\n"),
    ] {
        let temp = tempfile::tempdir().expect("tempdir");
        let faux = super::provider();
        faux.set_responses(vec![FauxResponseStep::Message(Box::new(
            faux_assistant_message_with(
                vec![faux_text("partial")],
                &FauxMessageOptions {
                    stop_reason: Some(stop_reason),
                    error_message,
                    ..FauxMessageOptions::default()
                },
            ),
        ))]);
        let sources = super::sources();
        let store = SessionStore::new(temp.path().join("agent"), Arc::clone(&sources));
        let session = store
            .create(&temp.path().to_string_lossy(), CreateOptions::default())
            .expect("session");
        let options = AgentSessionOptions::new(
            temp.path().to_path_buf(),
            super::models_with(&faux),
            SettingsManager::in_memory(
                json!({"retry": {"enabled": false}})
                    .as_object()
                    .expect("settings")
                    .clone(),
            ),
            Arc::new(LocalExecutor::new()),
            Arc::new(super::TokioSpawn),
            sources,
            temp.path().to_path_buf(),
        );
        let runtime = Arc::new(AgentSession::new(options, session).await.expect("runtime"));
        super::support::prompt_to_end(&runtime, "hi").await;
        assert_eq!(
            print_outcome(&runtime),
            json!({"stdout": "", "stderr": expected_stderr, "exitCode": 1}),
            "stop_reason={stop_reason:?}"
        );
        runtime.close().await;
    }
}

/// `ActionDriver` keeps one `Unfired | Pending | Done` slot per declared
/// action: triggers fire at most once even when a second matching event
/// arrives while the first is still `Pending`, bodies execute strictly in
/// fire order, and unfired declarations remain `Unfired`.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn ordered_actions() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = super::provider();
    let runtime = Arc::new(super::runtime(temp.path(), &faux).await);
    let actions = vec![
        json!({"on": "text_delta", "op": {"type": "steer", "text": "first"}}),
        json!({"on": "text_delta", "op": {"type": "steer", "text": "second"}}),
        json!({"on": "agent_end", "op": {"type": "steer", "text": "never"}}),
    ];
    let driver = ActionDriver::new(Arc::clone(&runtime), actions, temp.path().to_path_buf());
    let delta = SessionEvent::MessageUpdate {
        message: ovo_agent::AgentMessage::Assistant(Box::new(
            ovo_testkit::faux::faux_assistant_message_with(
                vec![ovo_testkit::faux::faux_text("x")],
                &ovo_testkit::faux::FauxMessageOptions::default(),
            ),
        )),
        assistant_message_event: AssistantMessageEvent::TextDelta {
            content_index: 0,
            delta: String::from("x"),
        },
    };
    // Deliver two matching deltas before the runner task gets a turn:
    // slots 0 and 1 move Unfired -> Pending on the first delta and must not
    // re-fire on the second.
    driver.handle_event(&delta);
    driver.handle_event(&delta);
    {
        let slots = driver.slots.lock().expect("slots");
        assert_eq!(
            *slots,
            vec![
                ActionSlot::Pending,
                ActionSlot::Pending,
                ActionSlot::Unfired
            ]
        );
    }
    assert_eq!(driver.unfired_count(), 1, "pending slots are not unfired");

    driver.settle_chain().await;
    {
        let slots = driver.slots.lock().expect("slots");
        assert_eq!(
            *slots,
            vec![ActionSlot::Done, ActionSlot::Done, ActionSlot::Unfired]
        );
    }
    assert_eq!(driver.unfired_count(), 1, "untriggered slot stays unfired");
    assert_eq!(
        runtime.steering_messages(),
        vec![String::from("first"), String::from("second")],
        "actions execute once each in strict fire order"
    );
    let results = driver.results();
    assert_eq!(results[0], json!({"disposition": "queued"}));
    assert_eq!(results[1], json!({"disposition": "queued"}));
    assert_eq!(results[2], Value::Null);
    runtime.close().await;
}

/// `run_case` asserts `sources.ids_exhausted()`: a vector declaring more
/// `unobservedRoutingIds` than production actually consumes must fail
/// instead of silently passing with unused derived ids.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn unobserved_summary_id() {
    let case = vector_cases("vectors/harness/session.json")
        .into_iter()
        .find(|case| case["name"] == "invalid-http-idle-timeout-summary")
        .expect("invalid-http-idle-timeout-summary vector");
    // Exact count (1 unobserved summarization routing id) passes.
    run_case(&case).await;

    // Over-deriving by one extra unobserved id must panic on `ids_exhausted`.
    let mut over_derived = case.clone();
    over_derived["input"]["unobservedRoutingIds"] = json!(2);
    let panic = std::panic::AssertUnwindSafe(run_case(&over_derived))
        .catch_unwind()
        .await
        .expect_err("over-derived unobserved routing id must fail ids_exhausted");
    let message = panic
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| panic.downcast_ref::<&str>().map(|text| (*text).to_owned()))
        .expect("panic message");
    assert!(
        message.contains("over-derived routing ids"),
        "expected ids_exhausted failure, got: {message}"
    );
}

/// A held post-run settlement worker must remain parked until the triggering
/// action (and any preceding action in the FIFO chain) completes its async
/// body (`ActionSlot::Done`), never when the trigger is merely enqueued
/// (`ActionSlot::Pending`).
#[tokio::test(flavor = "current_thread")]
async fn settlement_waits_for_async_action_completion() {
    async fn runtime_with_skill(
        temp: &Path,
        responses: Vec<ovo_testkit::faux::FauxResponseStep>,
    ) -> (Arc<AgentSession>, Arc<Workers>) {
        let skill_dir = temp.join("skills").join("demo");
        std::fs::create_dir_all(&skill_dir).expect("skill dir");
        let skill_file = skill_dir.join("SKILL.md");
        std::fs::write(
            &skill_file,
            "---\nname: demo\ndescription: Demo.\n---\nExpanded skill body.\n",
        )
        .expect("write skill");
        let mut resources = ovo_harness::resources::Resources::default();
        resources
            .skills
            .push(ovo_harness::resources::skills::Skill::new(
                String::from("demo"),
                String::from("Demo."),
                skill_file.clone(),
                skill_dir,
                false,
                ovo_harness::resources::source_info::SourceInfo::local(
                    &skill_file,
                    ovo_harness::resources::source_info::SourceScope::Temporary,
                    None,
                ),
            ));

        let faux = super::provider();
        faux.set_responses(responses);
        let sources = super::sources();
        let store = SessionStore::new(temp.join("agent"), Arc::clone(&sources));
        let session = store
            .create(&temp.to_string_lossy(), CreateOptions::default())
            .expect("session");
        let workers = Arc::new(Workers::default());
        let mut options = AgentSessionOptions::new(
            temp.to_path_buf(),
            super::models_with(&faux),
            SettingsManager::in_memory(Map::new()),
            Arc::new(LocalExecutor::new()),
            workers.clone(),
            sources,
            temp.to_path_buf(),
        );
        options.resource_loader = ovo_harness::resources::ResourceLoader::fixed(resources);
        let runtime = Arc::new(AgentSession::new(options, session).await.expect("runtime"));
        (runtime, workers)
    }

    // Case A: `agent_end` followUp with async skill expansion must keep
    // settlement held until the follow-up is queued so turn 2 consumes it.
    let temp = tempfile::tempdir().expect("tempdir");
    let (runtime, workers) = runtime_with_skill(
        temp.path(),
        vec![super::text_message("first"), super::text_message("second")],
    )
    .await;
    let actions = vec![json!({
        "on": "agent_end",
        "op": {"type": "followUp", "text": "/skill:demo"}
    })];
    let driver = ActionDriver::new(Arc::clone(&runtime), actions, temp.path().to_path_buf());
    let held_entered = driver.hold_settlement(&workers).expect("settlement hold");
    let mut subscription = runtime.subscribe();
    let mut run = super::support::prompt_run(&runtime, "go".to_owned(), Vec::new()).await;
    while !matches!(
        run.next().await.expect("agent end"),
        SessionEvent::AgentEnd { .. }
    ) {}
    held_entered.await.expect("post-run worker parked");
    loop {
        let event = subscription.next().await.expect("subscription agent_end");
        driver.handle_event(&event);
        if action_event_matches("agent_end", &event) {
            break;
        }
    }
    assert!(
        driver.has_settlement(),
        "settlement must stay held while agent_end followUp is still Pending"
    );
    driver.settle_chain().await;
    assert!(
        !driver.has_settlement(),
        "settlement is released once agent_end followUp reaches Done"
    );
    while run.next().await.is_some() {}
    run.outcome().await.expect("outcome");
    workers.join().await;
    assert!(
        runtime.follow_up_messages().is_empty(),
        "follow-up turn must have consumed /skill:demo"
    );
    let assistants = runtime
        .messages()
        .iter()
        .filter(|message| matches!(message, ovo_agent::AgentMessage::Assistant(_)))
        .count();
    assert_eq!(assistants, 2, "agent_end followUp triggers a second turn");
    runtime.close().await;

    // Case B: `text_delta` steer with async skill expansion chained before
    // `text_delta` reload must keep settlement held until reload finishes
    // so reload observes the streaming state.
    let temp = tempfile::tempdir().expect("tempdir");
    let (runtime, workers) = runtime_with_skill(
        temp.path(),
        vec![
            super::text_message("first"),
            super::text_message("after-steer"),
        ],
    )
    .await;
    let actions = vec![
        json!({"on": "text_delta", "op": {"type": "steer", "text": "/skill:demo"}}),
        json!({"on": "text_delta", "op": {"type": "reload"}}),
    ];
    let driver = ActionDriver::new(Arc::clone(&runtime), actions, temp.path().to_path_buf());
    let held_entered = driver.hold_settlement(&workers).expect("settlement hold");
    let mut subscription = runtime.subscribe();
    let mut run = super::support::prompt_run(&runtime, "go".to_owned(), Vec::new()).await;
    while !matches!(
        run.next().await.expect("agent end"),
        SessionEvent::AgentEnd { .. }
    ) {}
    held_entered.await.expect("post-run worker parked");
    loop {
        let event = subscription.next().await.expect("subscription text_delta");
        driver.handle_event(&event);
        if action_event_matches("text_delta", &event) {
            break;
        }
    }
    assert!(
        driver.has_settlement(),
        "settlement must stay held while text_delta steer and reload are still Pending"
    );
    driver.settle_chain().await;
    assert!(
        !driver.has_settlement(),
        "settlement is released once text_delta reload reaches Done"
    );
    assert_eq!(
        driver.results()[1].get("error"),
        Some(&json!(
            "Wait for the current response to finish before reloading."
        )),
        "reload must observe streaming before settlement is released"
    );
    while run.next().await.is_some() {}
    run.outcome().await.expect("outcome");
    workers.join().await;
    runtime.close().await;
}
