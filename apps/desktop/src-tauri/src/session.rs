//! Desktop session host, commands, and window updates.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use ovo_agent::AgentMessage;
use ovo_harness::diagnostics::DiagnosticKind;
use ovo_harness::{PromptOptions, SessionEvent, StreamingBehavior};
use ovo_session::SystemSources;
use serde::Serialize;
use tauri::ipc::Channel;
use tokio::sync::Mutex;

const UPDATE_FLUSH_INTERVAL: Duration = Duration::from_nanos(33_333_334);
const SHORT_RESULT_LIMIT: usize = 160;

/// One window-facing session update. This is a view of the harness events,
/// not the harness or RPC wire format.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, specta::Type)]
#[serde(
    tag = "type",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub(crate) enum SessionUpdate {
    /// A new assistant message started.
    #[serde(rename = "messageStarted")]
    MessageStarted,
    /// The assistant message's complete text so far.
    #[serde(rename = "text")]
    Text {
        /// Complete text of the current message so far.
        text: String,
    },
    /// A tool execution started.
    #[serde(rename = "toolStarted")]
    ToolStarted {
        /// Tool call identifier.
        id: String,
        /// Tool name.
        tool: String,
    },
    /// A tool execution finished.
    #[serde(rename = "toolFinished")]
    ToolFinished {
        /// Tool call identifier.
        id: String,
        /// Tool name.
        tool: String,
        /// Short text summary of the result.
        result: String,
        /// Whether the tool reported an error.
        is_error: bool,
    },
    /// The prompt run settled.
    #[serde(rename = "runEnded")]
    RunEnded {
        /// Whether the run was aborted.
        aborted: bool,
    },
    /// Operator-facing information that does not fail the session.
    #[serde(rename = "notice")]
    Notice {
        /// Notice text.
        message: String,
    },
    /// An operator-facing failure inside the session or stream.
    #[serde(rename = "error")]
    Error {
        /// Error text.
        message: String,
    },
}

/// A typed command failure returned to the window.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, specta::Type)]
#[serde(tag = "code", rename_all = "camelCase")]
pub(crate) enum SessionError {
    /// The command requires an open session.
    #[serde(rename = "noSession")]
    NoSession,
    /// A session is already open; the host owns at most one.
    #[serde(rename = "alreadyOpen")]
    AlreadyOpen,
    /// Steering requires an active run.
    #[serde(rename = "notRunning")]
    NotRunning,
    /// Opening the session failed.
    #[serde(rename = "open")]
    Open {
        /// Operator-facing failure text.
        message: String,
    },
    /// Sending or steering the prompt failed.
    #[serde(rename = "prompt")]
    Prompt {
        /// Operator-facing failure text.
        message: String,
    },
}

/// Serializable state of the one desktop session.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, specta::Type)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SessionState {
    /// Whether a session is open.
    pub open: bool,
    /// Opened project folder.
    pub folder: Option<String>,
    /// Whether the agent is processing.
    pub running: bool,
    /// Project-trust decision of the open folder.
    pub trusted: Option<bool>,
    /// Whether a usable model is selected.
    pub model_available: bool,
    /// Harness guidance or model-fallback text produced at startup.
    pub model_guidance: Option<String>,
}

#[derive(Default)]
struct Inner {
    runtime: Option<ovo_harness::AgentSessionRuntime>,
    forwarder: Option<tauri::async_runtime::JoinHandle<()>>,
    folder: Option<PathBuf>,
    trusted: Option<bool>,
    model_available: bool,
    model_guidance: Option<String>,
}

/// The desktop's one-session owner. The harness runtime is behind a Tokio
/// mutex because opening, prompting, stopping, and disposal are async.
pub(crate) struct SessionHost {
    inner: Mutex<Inner>,
    agent_dir: ovo_config::AgentDir,
    sources: Arc<dyn ovo_session::Sources>,
    providers: Vec<ovo_host::ProviderRegistration>,
    model_override: Option<(String, String)>,
}

impl std::fmt::Debug for SessionHost {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionHost")
            .finish_non_exhaustive()
    }
}

impl SessionHost {
    /// Construct the production host with the default user agent directory.
    pub(crate) fn production() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        #[cfg(feature = "test-faux")]
        let providers = vec![crate::test_faux::provider_registration()];
        #[cfg(not(feature = "test-faux"))]
        let providers = Vec::new();
        #[cfg(feature = "test-faux")]
        let model_override = crate::test_faux::model_selection();
        #[cfg(not(feature = "test-faux"))]
        let model_override = None;
        Self::new(
            ovo_host::resolve_agent_dir(None, &cwd),
            Arc::new(SystemSources),
            providers,
            model_override,
        )
    }

    fn new(
        agent_dir: ovo_config::AgentDir,
        sources: Arc<dyn ovo_session::Sources>,
        providers: Vec<ovo_host::ProviderRegistration>,
        model_override: Option<(String, String)>,
    ) -> Self {
        Self {
            inner: Mutex::new(Inner::default()),
            agent_dir,
            sources,
            providers,
            model_override,
        }
    }

    #[cfg(test)]
    fn for_test(agent_dir: PathBuf, providers: Vec<ovo_host::ProviderRegistration>) -> Self {
        Self::new(
            ovo_config::AgentDir::new(agent_dir),
            Arc::new(SystemSources),
            providers,
            Some(("faux".to_owned(), "faux-1".to_owned())),
        )
    }

    /// Open one session in `folder` and forward its events to `channel`.
    #[expect(
        clippy::significant_drop_tightening,
        reason = "the open operation must hold the host mutex across startup so a second open cannot interleave"
    )]
    pub(crate) async fn open(
        &self,
        folder: PathBuf,
        channel: Channel<SessionUpdate>,
    ) -> Result<SessionState, SessionError> {
        let mut inner = self.inner.lock().await;
        if inner.runtime.is_some() {
            return Err(SessionError::AlreadyOpen);
        }
        let folder = absolute_folder(folder);
        if !folder.is_dir() {
            return Err(SessionError::Open {
                message: format!("Folder does not exist: {}", folder.display()),
            });
        }
        let trusted = ovo_host::load_startup_settings(&self.agent_dir, &folder, None)
            .ok()
            .map(|startup| startup.trusted);

        let mut options = ovo_host::HostOptions::new(
            folder.clone(),
            self.agent_dir.clone(),
            Arc::clone(&self.sources),
        );
        options.providers.clone_from(&self.providers);
        if let Some((provider, pattern)) = &self.model_override {
            options.model.provider = Some(provider.clone());
            options.model.pattern = Some(pattern.clone());
        }

        let diagnostic_channel = channel.clone();
        let runtime = ovo_host::start(
            options,
            Arc::new(ovo_tools::LocalExecutor::new()),
            move |diagnostic| {
                let update = match diagnostic.kind {
                    DiagnosticKind::Warning => SessionUpdate::Notice {
                        message: diagnostic.message,
                    },
                    DiagnosticKind::Error => SessionUpdate::Error {
                        message: diagnostic.message,
                    },
                };
                drop(diagnostic_channel.send(update));
            },
        )
        .await
        .map_err(|error| SessionError::Open {
            message: error.to_string(),
        })?;

        let events = runtime.session().subscribe();
        inner.forwarder = Some(tauri::async_runtime::spawn(forward_events(events, channel)));
        inner.model_available = runtime.session().model().is_some();
        inner.model_guidance = runtime.session().model_fallback_message();
        inner.runtime = Some(runtime);
        inner.folder = Some(folder);
        inner.trusted = trusted;
        Ok(state_from(&inner))
    }

    /// Send a prompt. A prompt submitted while a run is active steers that
    /// run, matching the window's single input box.
    #[expect(
        clippy::significant_drop_tightening,
        reason = "the host mutex serializes prompt startup with close and stop"
    )]
    pub(crate) async fn send(&self, text: String) -> Result<(), SessionError> {
        let inner = self.inner.lock().await;
        let Some(runtime) = &inner.runtime else {
            return Err(SessionError::NoSession);
        };
        let mut options = PromptOptions::default();
        if runtime.session().is_streaming() {
            options.streaming_behavior = Some(StreamingBehavior::Steer);
        }
        runtime
            .session()
            .prompt(text, options)
            .await
            .map(|_| ())
            .map_err(|error| SessionError::Prompt {
                message: error.to_string(),
            })
    }

    /// Steer the active run.
    #[expect(
        clippy::significant_drop_tightening,
        reason = "the host mutex serializes steering with close and stop"
    )]
    pub(crate) async fn steer(&self, text: String) -> Result<(), SessionError> {
        let inner = self.inner.lock().await;
        let Some(runtime) = &inner.runtime else {
            return Err(SessionError::NoSession);
        };
        if !runtime.session().is_streaming() {
            return Err(SessionError::NotRunning);
        }
        let mut options = PromptOptions::default();
        options.streaming_behavior = Some(StreamingBehavior::Steer);
        runtime
            .session()
            .prompt(text, options)
            .await
            .map(|_| ())
            .map_err(|error| SessionError::Prompt {
                message: error.to_string(),
            })
    }

    /// Stop the active run. Stopping an idle open session is a no-op.
    #[expect(
        clippy::significant_drop_tightening,
        reason = "abort waits for run settlement while owning the session lifecycle lock"
    )]
    pub(crate) async fn stop(&self) -> Result<(), SessionError> {
        let inner = self.inner.lock().await;
        let Some(runtime) = &inner.runtime else {
            return Err(SessionError::NoSession);
        };
        runtime.session().abort().await;
        Ok(())
    }

    /// Close the session, aborting active work and joining its writer.
    pub(crate) async fn close(&self) -> Result<(), SessionError> {
        let mut inner = self.inner.lock().await;
        close_inner(&mut inner).await;
        Ok(())
    }

    /// Read the current window-facing state.
    pub(crate) async fn state(&self) -> SessionState {
        let inner = self.inner.lock().await;
        state_from(&inner)
    }
}

fn absolute_folder(folder: PathBuf) -> PathBuf {
    if folder.is_absolute() {
        return folder;
    }
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join(folder)
}

async fn close_inner(inner: &mut Inner) {
    if let Some(runtime) = inner.runtime.take() {
        runtime.dispose().await;
    }
    if let Some(forwarder) = inner.forwarder.take() {
        forwarder.abort();
        drop(forwarder.await);
    }
    inner.folder = None;
    inner.trusted = None;
    inner.model_available = false;
    inner.model_guidance = None;
}

fn state_from(inner: &Inner) -> SessionState {
    let running = inner
        .runtime
        .as_ref()
        .is_some_and(|runtime| runtime.session().is_streaming());
    SessionState {
        open: inner.runtime.is_some(),
        folder: inner
            .folder
            .as_ref()
            .map(|folder| folder.to_string_lossy().into_owned()),
        running,
        trusted: inner.trusted,
        model_available: inner.model_available,
        model_guidance: inner.model_guidance.clone(),
    }
}

fn assistant_text(message: &AgentMessage) -> Option<String> {
    let AgentMessage::Assistant(assistant) = message else {
        return None;
    };
    Some(
        assistant
            .content
            .iter()
            .filter_map(|block| match block {
                ovo_ai::types::content::AssistantContentBlock::Text(text) => {
                    Some(text.text.as_str())
                }
                _ => None,
            })
            .collect(),
    )
}

fn short_result(result: &ovo_agent::AgentToolResult) -> String {
    let mut text: String = result
        .content
        .iter()
        .filter_map(|block| match block {
            ovo_ai::types::content::UserContentBlock::Text(text) => Some(text.text.as_str()),
            _ => None,
        })
        .collect();
    if text.is_empty()
        && let Some(details) = &result.details
    {
        text = ovo_ai::json::to_string(details).unwrap_or_default();
    }
    if text.chars().count() <= SHORT_RESULT_LIMIT {
        return text;
    }
    let mut short: String = text.chars().take(SHORT_RESULT_LIMIT).collect();
    short.push('…');
    short
}

#[derive(Default)]
struct UpdateJoiner {
    updates: VecDeque<SessionUpdate>,
    current_text: String,
}

impl UpdateJoiner {
    /// Add one harness event. The return value is true when the event must
    /// reach the window immediately because the run ended.
    fn push(&mut self, event: &SessionEvent) -> bool {
        match event {
            SessionEvent::MessageStart { message } => {
                if let Some(text) = assistant_text(message) {
                    self.current_text = text;
                    self.push_update(SessionUpdate::MessageStarted);
                    self.push_text_snapshot();
                }
            }
            SessionEvent::MessageUpdate { message, .. } => {
                if let Some(text) = assistant_text(message) {
                    self.current_text = text;
                    self.push_text_snapshot();
                }
            }
            SessionEvent::MessageEnd { message } => {
                if let Some(text) = assistant_text(message) {
                    self.current_text = text;
                    self.push_text_snapshot();
                }
                if let AgentMessage::Assistant(assistant) = message
                    && matches!(
                        assistant.stop_reason,
                        ovo_ai::types::content::StopReason::Error
                    )
                {
                    self.push_update(SessionUpdate::Error {
                        message: assistant
                            .error_message
                            .clone()
                            .unwrap_or_else(|| "Provider error".to_owned()),
                    });
                }
            }
            SessionEvent::ToolExecutionStart {
                tool_call_id,
                tool_name,
                ..
            } => {
                self.push_update(SessionUpdate::ToolStarted {
                    id: tool_call_id.clone(),
                    tool: tool_name.clone(),
                });
            }
            SessionEvent::ToolExecutionEnd {
                tool_call_id,
                tool_name,
                result,
                is_error,
                ..
            } => {
                self.push_update(SessionUpdate::ToolFinished {
                    id: tool_call_id.clone(),
                    tool: tool_name.clone(),
                    result: short_result(result),
                    is_error: *is_error,
                });
            }
            SessionEvent::AgentSettled { aborted } => {
                self.push_update(SessionUpdate::RunEnded { aborted: *aborted });
                return true;
            }
            _ => {}
        }
        false
    }

    fn push_text_snapshot(&mut self) {
        if self.current_text.is_empty() {
            return;
        }
        self.push_update(SessionUpdate::Text {
            text: self.current_text.clone(),
        });
    }

    fn push_update(&mut self, update: SessionUpdate) {
        if let (Some(SessionUpdate::Text { text }), SessionUpdate::Text { text: next }) =
            (self.updates.back_mut(), &update)
        {
            text.clone_from(next);
            return;
        }
        self.updates.push_back(update);
    }

    fn flush(&mut self, channel: &Channel<SessionUpdate>) -> bool {
        while let Some(update) = self.updates.pop_front() {
            if channel.send(update).is_err() {
                self.updates.clear();
                return false;
            }
        }
        true
    }
}

async fn forward_events(
    mut events: tokio::sync::mpsc::Receiver<SessionEvent>,
    channel: Channel<SessionUpdate>,
) {
    let mut joiner = UpdateJoiner::default();
    let mut ticks = tokio::time::interval(UPDATE_FLUSH_INTERVAL);
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            event = events.recv() => {
                let Some(event) = event else {
                    joiner.flush(&channel);
                    break;
                };
                let mut flush_now = joiner.push(&event);
                while let Ok(next) = events.try_recv() {
                    flush_now |= joiner.push(&next);
                }
                if flush_now && !joiner.flush(&channel) {
                    break;
                }
            }
            _tick = ticks.tick() => {
                if !joiner.flush(&channel) {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::panic, reason = "test helpers fail loudly")]
    use std::sync::{Arc, Mutex};

    use ovo_testkit::faux::{
        FauxMessageOptions, FauxOptions, FauxResponseStep, faux_assistant_message,
        faux_assistant_message_with, faux_provider, faux_text, faux_tool_call,
    };
    use proptest::prelude::*;
    use serde_json::{Map, Value, json};

    use super::{SessionError, SessionHost, SessionUpdate, UpdateJoiner};

    fn scripted_registration(
        responses: Vec<FauxResponseStep>,
        tokens_per_second: Option<f64>,
    ) -> ovo_host::ProviderRegistration {
        let responses = Arc::new(Mutex::new(responses));
        Arc::new(move |models| {
            let provider = faux_provider(FauxOptions {
                tokens_per_second,
                token_size: Some(ovo_testkit::faux::FauxTokenSize {
                    min: Some(1),
                    max: Some(1),
                }),
                ..FauxOptions::default()
            })
            .map_err(|error| error.to_string())?;
            let steps = std::mem::take(
                &mut *responses
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            );
            provider.set_responses(steps);
            models.set_provider(provider.provider);
            Ok(())
        })
    }

    fn capture_channel() -> (
        tauri::ipc::Channel<SessionUpdate>,
        Arc<Mutex<Vec<SessionUpdate>>>,
    ) {
        let updates = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&updates);
        let channel = tauri::ipc::Channel::new(move |body| {
            let value = body.deserialize::<Value>().expect("update json");
            let update = decode_update(&value);
            captured
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(update);
            Ok(())
        });
        (channel, updates)
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "the waiting reader is a synchronous test thread by design"
    )]
    fn waiting_capture_channel(
        wait: std::time::Duration,
    ) -> (
        tauri::ipc::Channel<SessionUpdate>,
        Arc<Mutex<Vec<SessionUpdate>>>,
    ) {
        let updates = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&updates);
        let (sender, receiver) = std::sync::mpsc::channel::<Value>();
        std::thread::spawn(move || {
            std::thread::sleep(wait);
            while let Ok(value) = receiver.recv() {
                let update = decode_update(&value);
                captured
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(update);
            }
        });
        let channel = tauri::ipc::Channel::new(move |body| {
            let value = body.deserialize::<Value>().expect("update json");
            sender.send(value).expect("waiting reader queue");
            Ok(())
        });
        (channel, updates)
    }

    fn decode_update(value: &Value) -> SessionUpdate {
        let kind = value.get("type").and_then(Value::as_str).expect("type");
        let text = |key: &str| {
            value
                .get(key)
                .and_then(Value::as_str)
                .expect("string field")
                .to_owned()
        };
        let boolean = |key: &str| {
            value
                .get(key)
                .and_then(Value::as_bool)
                .expect("boolean field")
        };
        match kind {
            "messageStarted" => SessionUpdate::MessageStarted,
            "text" => SessionUpdate::Text { text: text("text") },
            "toolStarted" => SessionUpdate::ToolStarted {
                id: text("id"),
                tool: text("tool"),
            },
            "toolFinished" => SessionUpdate::ToolFinished {
                id: text("id"),
                tool: text("tool"),
                result: text("result"),
                is_error: boolean("isError"),
            },
            "runEnded" => SessionUpdate::RunEnded {
                aborted: boolean("aborted"),
            },
            "notice" => SessionUpdate::Notice {
                message: text("message"),
            },
            "error" => SessionUpdate::Error {
                message: text("message"),
            },
            other => panic!("unknown update type {other}"),
        }
    }

    fn captured(updates: &Arc<Mutex<Vec<SessionUpdate>>>) -> Vec<SessionUpdate> {
        updates
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn fixture() -> (tempfile::TempDir, std::path::PathBuf, std::path::PathBuf) {
        let temp = tempfile::tempdir().expect("tempdir");
        let work = temp.path().join("work");
        let agent = temp.path().join("agent");
        std::fs::create_dir_all(&work).expect("work");
        std::fs::create_dir_all(&agent).expect("agent");
        (temp, work, agent)
    }

    fn text_events(chunks: &[String]) -> Vec<ovo_harness::SessionEvent> {
        let empty =
            ovo_agent::AgentMessage::Assistant(Box::new(faux_assistant_message(vec![faux_text(
                "",
            )])));
        let mut events = vec![ovo_harness::SessionEvent::MessageStart { message: empty }];
        let mut cumulative = String::new();
        for chunk in chunks {
            cumulative.push_str(chunk);
            let message =
                ovo_agent::AgentMessage::Assistant(Box::new(faux_assistant_message(vec![
                    faux_text(&cumulative),
                ])));
            events.push(ovo_harness::SessionEvent::MessageUpdate {
                message,
                assistant_message_event: ovo_ai::stream::AssistantMessageEvent::TextDelta {
                    content_index: 0,
                    delta: chunk.clone(),
                },
            });
        }
        let final_message = ovo_agent::AgentMessage::Assistant(Box::new(faux_assistant_message(
            vec![faux_text(&cumulative)],
        )));
        events.push(ovo_harness::SessionEvent::MessageEnd {
            message: final_message,
        });
        events.push(ovo_harness::SessionEvent::AgentSettled { aborted: false });
        events
    }

    fn apply_text_updates(updates: &[SessionUpdate]) -> String {
        let mut text = String::new();
        for update in updates {
            match update {
                SessionUpdate::MessageStarted => text.clear(),
                SessionUpdate::Text { text: next } => text.clone_from(next),
                _ => {}
            }
        }
        text
    }

    async fn wait_for_idle(host: &SessionHost) {
        for _ in 0..500 {
            if !host.state().await.running {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("session stayed running");
    }

    async fn wait_for_run_end(updates: &Arc<Mutex<Vec<SessionUpdate>>>) -> bool {
        for _ in 0..200 {
            let aborted = captured(updates)
                .iter()
                .rev()
                .find_map(|event| match event {
                    SessionUpdate::RunEnded { aborted } => Some(*aborted),
                    _ => None,
                });
            if let Some(aborted) = aborted {
                return aborted;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("run end did not arrive");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn commands_complete_a_full_scripted_run() {
        let (_temp, work, agent) = fixture();
        std::fs::write(work.join("input.txt"), "alpha\n").expect("input");
        std::fs::create_dir(work.join(".ovo")).expect("project config");
        std::fs::write(work.join(".ovo/settings.json"), "{}\n").expect("project settings");
        let mut read_args = Map::<String, Value>::new();
        read_args.insert("path".to_owned(), json!("input.txt"));
        let responses = vec![
            FauxResponseStep::Message(Box::new(faux_assistant_message_with(
                vec![faux_tool_call("read", read_args, Some("read-1"))],
                &FauxMessageOptions {
                    stop_reason: Some(ovo_ai::types::content::StopReason::ToolUse),
                    ..FauxMessageOptions::default()
                },
            ))),
            FauxResponseStep::Message(Box::new(faux_assistant_message(vec![faux_text("done")]))),
        ];
        let host = SessionHost::for_test(agent, vec![scripted_registration(responses, None)]);
        let (channel, updates) = capture_channel();

        let state = host.open(work.clone(), channel).await.expect("open");
        assert_eq!(
            state.folder.as_deref(),
            Some(work.to_string_lossy().as_ref())
        );
        assert!(state.model_available);
        assert_eq!(state.trusted, Some(false));
        host.send("read input.txt".to_owned()).await.expect("send");
        wait_for_idle(&host).await;

        let events = captured(&updates);
        assert!(
            events
                .iter()
                .any(|event| matches!(event, SessionUpdate::MessageStarted))
        );
        assert!(events.iter().any(
            |event| matches!(event, SessionUpdate::ToolStarted { tool, .. } if tool == "read")
        ));
        assert!(events.iter().any(|event| matches!(
            event,
            SessionUpdate::ToolFinished { tool, is_error: false, .. } if tool == "read"
        )));
        assert!(
            events.iter().any(
                |event| matches!(event, SessionUpdate::Text { text } if text.contains("done"))
            )
        );
        assert!(matches!(
            events.last(),
            Some(SessionUpdate::RunEnded { aborted: false })
        ));
        host.close().await.expect("close");
        assert!(!host.state().await.open);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn forwarding_joins_many_small_text_updates_for_a_waiting_reader() {
        let (_temp, work, agent) = fixture();
        let final_text = "abcdefghijklmnopqrstuvwxyz".repeat(48);
        let chunk_count = final_text.len() / 4;
        let responses = vec![FauxResponseStep::Message(Box::new(faux_assistant_message(
            vec![faux_text(&final_text)],
        )))];
        let host = SessionHost::for_test(agent, vec![scripted_registration(responses, None)]);
        let (channel, updates) = waiting_capture_channel(std::time::Duration::from_millis(75));
        host.open(work, channel).await.expect("open");

        host.send("write a long answer".to_owned())
            .await
            .expect("send");
        wait_for_idle(&host).await;
        assert!(!wait_for_run_end(&updates).await);

        let events = captured(&updates);
        assert!(matches!(
            events.last(),
            Some(SessionUpdate::RunEnded { aborted: false })
        ));
        let texts = events
            .iter()
            .filter_map(|event| match event {
                SessionUpdate::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert!(texts.len() < chunk_count);
        assert!(texts.iter().all(|text| final_text.starts_with(text)));
        assert_eq!(texts.last().copied(), Some(final_text.as_str()));
        assert_eq!(apply_text_updates(&events), final_text);
        host.close().await.expect("close");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn commands_steer_a_second_prompt_during_a_run() {
        let (_temp, work, agent) = fixture();
        std::fs::write(work.join("input.txt"), "alpha\n").expect("input");
        let mut read_args = Map::<String, Value>::new();
        read_args.insert("path".to_owned(), json!("input.txt"));
        let contexts = Arc::new(Mutex::new(Vec::<String>::new()));
        let captured_contexts = Arc::clone(&contexts);
        let final_message = faux_assistant_message(vec![faux_text("finished")]);
        let final_response =
            FauxResponseStep::Factory(Box::new(move |context, _options, _state, _model| {
                let serialized =
                    ovo_ai::json::to_string(&context.messages()).expect("context json");
                captured_contexts
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(serialized);
                let response = final_message.clone();
                Box::pin(std::future::ready(Ok(response)))
            }));
        let responses = vec![
            FauxResponseStep::Message(Box::new(faux_assistant_message_with(
                vec![
                    faux_text("reading the input before answering"),
                    faux_tool_call("read", read_args.clone(), Some("read-1")),
                ],
                &FauxMessageOptions {
                    stop_reason: Some(ovo_ai::types::content::StopReason::ToolUse),
                    ..FauxMessageOptions::default()
                },
            ))),
            FauxResponseStep::Message(Box::new(faux_assistant_message_with(
                vec![
                    faux_text("using the first steering message"),
                    faux_tool_call("read", read_args, Some("read-2")),
                ],
                &FauxMessageOptions {
                    stop_reason: Some(ovo_ai::types::content::StopReason::ToolUse),
                    ..FauxMessageOptions::default()
                },
            ))),
            final_response,
        ];
        let host = SessionHost::for_test(agent, vec![scripted_registration(responses, Some(10.0))]);
        let (channel, _updates) = capture_channel();
        host.open(work, channel).await.expect("open");

        host.send("start".to_owned()).await.expect("send");
        host.steer("steer explicitly".to_owned())
            .await
            .expect("steer");
        host.send("steer as a second prompt".to_owned())
            .await
            .expect("second prompt steers");
        wait_for_idle(&host).await;

        let final_context = {
            let contexts = contexts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            contexts.last().expect("final model context").clone()
        };
        assert!(final_context.contains("steer explicitly"));
        assert!(final_context.contains("steer as a second prompt"));

        let error = host
            .steer("cannot steer an idle session".to_owned())
            .await
            .expect_err("idle steering");
        assert!(matches!(error, SessionError::NotRunning));
        host.close().await.expect("close");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn commands_stop_during_a_run() {
        let (_temp, work, agent) = fixture();
        let long_text = "abcdef".repeat(24);
        let responses = vec![FauxResponseStep::Message(Box::new(faux_assistant_message(
            vec![faux_text(&long_text)],
        )))];
        let host = SessionHost::for_test(agent, vec![scripted_registration(responses, Some(4.0))]);
        let (channel, updates) = capture_channel();
        host.open(work, channel).await.expect("open");

        host.send("write a long answer".to_owned())
            .await
            .expect("send");
        assert!(host.state().await.running);
        host.stop().await.expect("stop");
        assert!(!host.state().await.running);

        assert!(wait_for_run_end(&updates).await);
        let events = captured(&updates);
        assert!(matches!(
            events.last(),
            Some(SessionUpdate::RunEnded { aborted: true })
        ));
        host.close().await.expect("close");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn provider_error_mid_stream_reaches_the_window() {
        let (_temp, work, agent) = fixture();
        let responses = vec![FauxResponseStep::Message(Box::new(
            faux_assistant_message_with(
                vec![faux_text("partial answer")],
                &FauxMessageOptions {
                    stop_reason: Some(ovo_ai::types::content::StopReason::Error),
                    error_message: Some("provider exploded".to_owned()),
                    ..FauxMessageOptions::default()
                },
            ),
        ))];
        let host = SessionHost::for_test(agent, vec![scripted_registration(responses, None)]);
        let (channel, updates) = capture_channel();
        host.open(work, channel).await.expect("open");

        host.send("start".to_owned()).await.expect("send");
        wait_for_idle(&host).await;

        let events = captured(&updates);
        let text_index = events
            .iter()
            .rposition(
                |event| matches!(event, SessionUpdate::Text { text } if text == "partial answer"),
            )
            .expect("partial text");
        let error_index = events
            .iter()
            .position(|event| matches!(event, SessionUpdate::Error { message } if message == "provider exploded"))
            .expect("provider error");
        assert!(text_index < error_index);
        assert!(matches!(
            events.last(),
            Some(SessionUpdate::RunEnded { aborted: false })
        ));
        host.close().await.expect("close");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn open_a_deleted_folder_is_a_typed_error() {
        let (_temp, work, agent) = fixture();
        let missing = work.join("deleted");
        std::fs::create_dir(&missing).expect("folder");
        std::fs::remove_dir(&missing).expect("delete folder");
        let host = SessionHost::for_test(agent, Vec::new());
        let (channel, _updates) = capture_channel();

        let error = host
            .open(missing, channel)
            .await
            .expect_err("deleted folder");
        assert!(matches!(error, SessionError::Open { .. }));
        assert!(!host.state().await.open);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn prompt_without_a_session_is_a_typed_error() {
        let (_temp, _work, agent) = fixture();
        let host = SessionHost::for_test(agent, Vec::new());

        let error = host.send("hello".to_owned()).await.expect_err("no session");
        assert!(matches!(error, SessionError::NoSession));
    }

    #[test]
    fn tool_results_follow_their_call_ids() {
        let events = vec![
            ovo_harness::SessionEvent::ToolExecutionStart {
                tool_call_id: "one".to_owned(),
                tool_name: "read".to_owned(),
                args: Value::Null,
            },
            ovo_harness::SessionEvent::ToolExecutionStart {
                tool_call_id: "two".to_owned(),
                tool_name: "read".to_owned(),
                args: Value::Null,
            },
            ovo_harness::SessionEvent::ToolExecutionEnd {
                tool_call_id: "two".to_owned(),
                tool_name: "read".to_owned(),
                result: ovo_agent::AgentToolResult::text("second"),
                is_error: false,
                duration_ms: None,
            },
            ovo_harness::SessionEvent::ToolExecutionEnd {
                tool_call_id: "one".to_owned(),
                tool_name: "read".to_owned(),
                result: ovo_agent::AgentToolResult::text("first"),
                is_error: false,
                duration_ms: None,
            },
        ];
        let mut joiner = UpdateJoiner::default();
        for event in &events {
            joiner.push(event);
        }

        let updates = joiner.updates.drain(..).collect::<Vec<_>>();
        assert_eq!(
            updates,
            vec![
                SessionUpdate::ToolStarted {
                    id: "one".to_owned(),
                    tool: "read".to_owned(),
                },
                SessionUpdate::ToolStarted {
                    id: "two".to_owned(),
                    tool: "read".to_owned(),
                },
                SessionUpdate::ToolFinished {
                    id: "two".to_owned(),
                    tool: "read".to_owned(),
                    result: "second".to_owned(),
                    is_error: false,
                },
                SessionUpdate::ToolFinished {
                    id: "one".to_owned(),
                    tool: "read".to_owned(),
                    result: "first".to_owned(),
                    is_error: false,
                },
            ]
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        /// Arbitrary text chunking and arbitrary flush grouping always leave
        /// the cumulative window text at the assistant message's final text.
        #[test]
        fn joined_updates_equal_final_text_for_any_stream_split(
            chunks in prop::collection::vec("[a-z]{1,8}", 1..20),
            flush_mask in prop::collection::vec(any::<bool>(), 1..64)
        ) {
            let final_text = chunks.concat();
            let events = text_events(&chunks);
            let mut joiner = UpdateJoiner::default();
            let mut received = Vec::new();
            let mut flush_mask = flush_mask.iter().copied().cycle();
            for event in &events {
                let flush_now = joiner.push(event);
                if flush_now || flush_mask.next().unwrap_or(false) {
                    received.extend(joiner.updates.drain(..));
                }
            }
            received.extend(joiner.updates.drain(..));

            let mut previous_len = 0;
            for update in &received {
                if let SessionUpdate::Text { text } = update {
                    prop_assert!(final_text.starts_with(text));
                    prop_assert!(text.len() >= previous_len);
                    previous_len = text.len();
                }
            }
            prop_assert_eq!(apply_text_updates(&received), final_text);
            let run_ended = matches!(
                received.last(),
                Some(SessionUpdate::RunEnded { aborted: false })
            );
            prop_assert!(run_ended);
        }
    }
}
