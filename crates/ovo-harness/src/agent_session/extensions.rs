//! In-process extension lifecycle helpers bound to [`AgentSession`].

use std::path::PathBuf;
use std::sync::Arc;

use ovo_ext::{
    ObservedEvent, ResourcesDiscoverEvent, ResourcesDiscoverReason, Runner, SessionShutdownEvent,
    SessionShutdownReason, SessionStartEvent, SessionStartReason,
};

use super::{AgentSession, SessionEvent};

/// Until the final handoff no caller can dispose this session. Keep the
/// executor that owns startup even if the waiter is dropped on another thread.
struct UnclaimedStart<'a> {
    session: Option<&'a Arc<AgentSession>>,
    executor: tokio::runtime::Handle,
}

impl Drop for UnclaimedStart<'_> {
    fn drop(&mut self) {
        if let Some(session) = self.session.take() {
            let session = Arc::clone(session);
            self.executor.spawn(async move {
                session
                    .close_with_manager(Some((SessionShutdownReason::Quit, None)))
                    .await;
            });
        }
    }
}

impl AgentSession {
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
    ) -> std::io::Result<()> {
        let runner = self.extensions();
        let header = self
            .read_session(|manager| manager.session().header().clone())
            .await
            .map_err(std::io::Error::other)?;
        let mut start = UnclaimedStart {
            session: Some(self),
            executor: tokio::runtime::Handle::try_current().map_err(std::io::Error::other)?,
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
        start.session = None;
        Ok(())
    }

    /// Emit `session_shutdown` for this session.
    pub(super) async fn shutdown_extensions(
        &self,
        reason: SessionShutdownReason,
        target_session_file: Option<PathBuf>,
    ) {
        self.extensions()
            .emit_session_shutdown(&SessionShutdownEvent {
                reason,
                target_session_file,
            })
            .await;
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
            ..
        } => ObservedEvent::ToolExecutionStart {
            tool_call_id: tool_call_id.clone(),
            tool_name: tool_name.clone(),
        },
        SessionEvent::ToolExecutionUpdate { .. } => ObservedEvent::ToolExecutionUpdate,
        SessionEvent::ToolExecutionEnd {
            tool_call_id,
            tool_name,
            is_error,
            ..
        } => ObservedEvent::ToolExecutionEnd {
            tool_call_id: tool_call_id.clone(),
            tool_name: tool_name.clone(),
            is_error: *is_error,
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
