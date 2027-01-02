//! In-process extension lifecycle helpers bound to [`AgentSession`].

use std::path::PathBuf;
use std::sync::Arc;

use futures::FutureExt as _;
use futures::future::{BoxFuture, Shared};
use ovo_ext::{
    ObservedEvent, ResourcesDiscoverEvent, ResourcesDiscoverReason, Runner, SessionShutdownEvent,
    SessionShutdownReason, SessionStartEvent, SessionStartReason,
};

use super::{AgentSession, SessionEvent};

/// Keep the notification receipt with its generation, even if the worker
/// driving a replacement or reload disappears before disposal takes over.
#[derive(Default)]
pub(super) enum ExtensionRoute {
    #[default]
    Detached,
    Live(ovo_ext::RunnerBinding),
    Shutdown(Shared<BoxFuture<'static, ()>>),
}

/// Keep cleanup armed until the owner actually receives the started session.
#[must_use]
pub(crate) struct UnclaimedStart {
    session: Option<Arc<AgentSession>>,
    context: Option<tokio::runtime::Handle>,
}

impl UnclaimedStart {
    pub(crate) fn claim(mut self) {
        drop(self.session.take());
    }
}

impl Drop for UnclaimedStart {
    fn drop(&mut self) {
        if let Some(session) = self.session.take() {
            // Cancellation belongs to the startup executor, not to an unrelated
            // runtime that happens to be entered when the waiter is dropped.
            let _entered = self.context.as_ref().map(tokio::runtime::Handle::enter);
            session.close_admission();
            let executor = Arc::clone(&session.spawner);
            executor.spawn(Box::pin(async move { session.quit().await }));
        }
    }
}

impl AgentSession {
    pub(crate) async fn quit(&self) {
        self.close_with_manager(Some((SessionShutdownReason::Quit, None)))
            .await;
    }

    /// The extension runner bound to this session.
    #[must_use]
    pub fn extensions(&self) -> Arc<Runner> {
        self.shared.extensions.current()
    }

    /// Emit `session_start` then `resources_discover`, merging contributed
    /// skill and prompt paths into the session's resource loader.
    pub(crate) async fn start_extensions(
        self: &Arc<Self>,
        reason: SessionStartReason,
        discover_reason: ResourcesDiscoverReason,
        previous_session_file: Option<PathBuf>,
    ) -> std::io::Result<UnclaimedStart> {
        let runner = self.extensions();
        let header = self
            .read_session(|manager| manager.session().header().clone())
            .await
            .map_err(std::io::Error::other)?;
        let start = UnclaimedStart {
            session: Some(Arc::clone(self)),
            context: tokio::runtime::Handle::try_current().ok(),
        };
        runner
            .emit_session_start(&SessionStartEvent {
                header,
                reason,
                previous_session_file,
            })
            .await;
        let discovered = runner
            .discover_resources(&ResourcesDiscoverEvent {
                cwd: self.cwd.clone(),
                reason: discover_reason,
            })
            .await;
        if !discovered.skill_paths.is_empty() || !discovered.prompt_paths.is_empty() {
            let mut loader = self
                .resource_loader
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            let cwd = self.cwd.clone();
            let home = self.home.clone();
            let loader = tokio::task::spawn_blocking(move || {
                loader.apply_extension_paths(&cwd, &home, &discovered);
                loader
            })
            .await
            .map_err(std::io::Error::other)?;
            let skills = loader.resources().skills.clone();
            *self
                .resource_loader
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = loader;
            self.system_base
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .skills = skills;
        }
        Ok(start)
    }

    /// Emit `session_shutdown` for this session.
    pub(super) async fn shutdown_extensions(
        &self,
        reason: SessionShutdownReason,
        target_session_file: Option<PathBuf>,
    ) {
        let shutdown = {
            let mut state = self.shared.lock();
            match &state.extensions {
                ExtensionRoute::Detached => return,
                ExtensionRoute::Shutdown(progress) => progress.clone(),
                ExtensionRoute::Live(binding) => {
                    let event = SessionShutdownEvent {
                        reason,
                        target_session_file,
                    };
                    let progress = binding
                        .current()
                        .emit_session_shutdown(event)
                        .boxed()
                        .shared();
                    state.extensions = ExtensionRoute::Shutdown(progress.clone());
                    progress
                }
            }
        };
        shutdown.await;
    }
}

pub(super) fn observe_session_event(runner: &Runner, event: &SessionEvent) {
    let observed = match event {
        SessionEvent::AgentStart => ObservedEvent::AgentStart,
        SessionEvent::AgentEnd { .. } => ObservedEvent::AgentEnd,
        SessionEvent::AgentSettled { aborted } => ObservedEvent::AgentSettled { aborted: *aborted },
        SessionEvent::TurnStart => ObservedEvent::TurnStart,
        SessionEvent::TurnEnd { .. } => ObservedEvent::TurnEnd,
        SessionEvent::MessageStart { .. } => ObservedEvent::MessageStart,
        SessionEvent::MessageUpdate { .. } => ObservedEvent::MessageUpdate,
        SessionEvent::MessageEnd { .. } => ObservedEvent::MessageEnd,
        SessionEvent::ToolExecutionStart {
            tool_call_id,
            tool_name,
            parent_tool_call_id,
            ..
        } => ObservedEvent::ToolExecutionStart {
            tool_call_id: tool_call_id.clone(),
            tool_name: tool_name.clone(),
            parent_tool_call_id: parent_tool_call_id.clone(),
        },
        SessionEvent::ToolExecutionUpdate { .. } => ObservedEvent::ToolExecutionUpdate,
        SessionEvent::ToolExecutionEnd {
            tool_call_id,
            tool_name,
            is_error,
            parent_tool_call_id,
            ..
        } => ObservedEvent::ToolExecutionEnd {
            tool_call_id: tool_call_id.clone(),
            tool_name: tool_name.clone(),
            is_error: *is_error,
            parent_tool_call_id: parent_tool_call_id.clone(),
        },
        SessionEvent::SessionInfoChanged { name } => {
            ObservedEvent::SessionInfoChanged { name: name.clone() }
        }
        SessionEvent::ThinkingLevelChanged { level } => ObservedEvent::ThinkingLevelSelect {
            level: level.clone(),
        },
        SessionEvent::CompactionEnd {
            reason,
            result: None,
            aborted,
            ..
        } => ObservedEvent::SessionCompactFailed {
            reason: super::compaction::compact_gate_reason(*reason),
            aborted: *aborted,
        },
        _ => return,
    };
    runner.publish_observed(&observed);
}
