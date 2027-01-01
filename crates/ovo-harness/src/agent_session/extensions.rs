//! In-process extension lifecycle helpers bound to [`AgentSession`].

use std::path::PathBuf;
use std::sync::Arc;

use ovo_ext::{
    ObservedEvent, ResourcesDiscoverEvent, ResourcesDiscoverReason, Runner, SessionShutdownEvent,
    SessionShutdownReason, SessionStartEvent, SessionStartReason,
};

use super::{AgentSession, SessionEvent};

impl AgentSession {
    /// The extension runner bound to this session.
    #[must_use]
    pub fn extensions(&self) -> Arc<Runner> {
        self.shared.extensions.current()
    }

    /// Emit `session_start` then `resources_discover`, merging contributed
    /// skill and prompt paths into the session's resource loader.
    pub(crate) async fn start_extensions(
        &self,
        reason: SessionStartReason,
        discover_reason: ResourcesDiscoverReason,
        previous_session_file: Option<PathBuf>,
    ) {
        let runner = self.extensions();
        if let Ok(header) = self
            .read_session(|manager| manager.session().header().clone())
            .await
        {
            runner
                .emit_session_start(&SessionStartEvent {
                    header,
                    reason,
                    previous_session_file,
                })
                .await;
        }
        let discovered = runner
            .discover_resources(&ResourcesDiscoverEvent {
                cwd: self.cwd.clone(),
                reason: discover_reason,
            })
            .await;
        let skills = {
            let mut loader = self
                .resource_loader
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loader.apply_extension_paths(&discovered.skill_paths, &discovered.prompt_paths);
            loader.resources().skills.clone()
        };
        self.system_base
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .skills = skills;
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
