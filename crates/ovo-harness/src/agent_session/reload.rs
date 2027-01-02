// Ported from earendil-works/pi packages/coding-agent/src/core/agent-session.ts (MIT).
//! `AgentSession::reload` (agent-session.ts L3907-L3949): reload settings
//! and resources mid-session and rebuild the runtime over them.
//!
//! Shutdown runs on the outgoing generation. Registration, startup and resource
//! discovery use fresh listeners. `resetApiProviders` (pi-ai compat.ts L212-L216) clears the
//! provider registry so runtime-registered providers drop and the
//! stateless builtins re-register; ovo-ai has no such registry — api
//! implementations associate statically and custom providers compose
//! through models.json — so the counterpart is the empty operation.
//!
//! Upstream's `_pendingToolNames` dance in `reload` re-activates extension
//! tools that re-register through the rebuild; with no extension tools the
//! pending set is always empty and the machine reduces to the empty
//! operation as well.

use std::sync::Arc;

use futures::channel::oneshot;
use tokio_util::sync::CancellationToken;

use super::{
    Admission, AgentSession, MutableState, Settled, Shared, build_system_prompt_base,
    create_tool_registry, queue_mode,
};
use crate::tools::{ToolsOption, default_tool_modifiers, uses_default_tools};

/// Admission and publication failures from [`AgentSession::reload`].
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ReloadError {
    /// A retired session cannot replace the host's active registrations.
    #[error("Session is closing.")]
    Closed,
    /// A shell still owns the outgoing veto handlers.
    #[error("Wait for shell execution to finish before reloading.")]
    Shell,
    /// The committed reload could not finish. The session is no longer available.
    #[error("Session reload failed.")]
    Worker,
    /// A response is streaming.
    #[error("Wait for the current response to finish before reloading.")]
    Streaming,
    /// Compaction or branch summarization is running.
    #[error("Wait for compaction to finish before reloading.")]
    Compacting,
    /// The tool context failed to rebuild. Unreachable in practice: the
    /// session constructed one over the same absolute working directory.
    #[error("{0}")]
    ToolContext(#[from] ovo_tools::ToolContextError),
}

#[derive(Default)]
pub(super) enum Generation {
    #[default]
    Ready,
    Staging(CancellationToken),
    Publishing(Settled),
}

/// An admitted operation pins its generation without locking callbacks.
pub(crate) struct Activity(pub(super) Arc<Shared>);

impl Drop for Activity {
    fn drop(&mut self) {
        self.0.lock().activities -= 1;
    }
}

struct Staging(Arc<Shared>);

impl Drop for Staging {
    fn drop(&mut self) {
        let mut state = self.0.lock();
        if matches!(state.generation, Generation::Staging(_)) {
            state.generation = Generation::Ready;
        }
    }
}

/// Wake blocked callers only after all resources are published. An interrupted
/// worker must never make a partially started generation available.
pub(crate) struct Publication {
    shared: Arc<Shared>,
    ready: Option<oneshot::Sender<()>>,
}

impl Publication {
    pub(crate) fn finish(mut self) {
        self.shared.lock().generation = Generation::Ready;
        drop(self.ready.take());
    }
}

impl Drop for Publication {
    fn drop(&mut self) {
        if self.ready.is_some() {
            let mut state = self.shared.lock();
            state.admission = Admission::Closed;
            state.generation = Generation::Ready;
        }
    }
}

impl AgentSession {
    fn try_activity(&self) -> Result<Activity, Settled> {
        let mut state = self.shared.lock();
        if let Generation::Publishing(done) = &state.generation {
            return Err(done.clone());
        }
        state.activities += 1;
        drop(state);
        Ok(Activity(Arc::clone(&self.shared)))
    }

    pub(crate) async fn activity(&self) -> Activity {
        loop {
            match self.try_activity() {
                Ok(activity) => return activity,
                Err(done) => done.wait().await,
            }
        }
    }

    fn check_reload(&self, state: &MutableState) -> Result<(), ReloadError> {
        if state.closing() {
            return Err(ReloadError::Closed);
        }
        if state.active || state.activities != 0 {
            return Err(ReloadError::Streaming);
        }
        if state.compaction_token.is_some() || state.branch_summary_token.is_some() {
            return Err(ReloadError::Compacting);
        }
        if !self.bash_tasks.is_empty() {
            return Err(ReloadError::Shell);
        }
        Ok(())
    }

    pub(crate) fn begin_publication(&self) -> Result<Publication, ReloadError> {
        let mut state = self.shared.lock();
        self.check_reload(&state)?;
        let (sender, done) = Settled::new();
        state.generation = Generation::Publishing(done);
        drop(state);
        Ok(Publication {
            shared: Arc::clone(&self.shared),
            ready: Some(sender),
        })
    }

    /// `reload` (agent-session.ts L3907-L3949): re-read the settings files,
    /// sync the queue modes off them, reload the resources, activate newly
    /// added default tools, and rebuild the runtime.
    ///
    /// Removed default tools stay active; tools disabled during the
    /// session stay disabled unless the setting newly adds them.
    ///
    /// Dropping the wait cancels staging but not a committed reload.
    ///
    /// # Errors
    /// Returns [`ReloadError`] if the session is busy or retired, or if rebuilding fails.
    pub async fn reload(self: &Arc<Self>) -> Result<(), ReloadError> {
        let cancelled = CancellationToken::new();
        let staging = {
            let mut state = self.shared.lock();
            self.check_reload(&state)?;
            if !matches!(state.generation, Generation::Ready) {
                return Err(ReloadError::Streaming);
            }
            state.generation = Generation::Staging(cancelled.clone());
            drop(state);
            Staging(Arc::clone(&self.shared))
        };
        let next = tokio::select! {
            () = cancelled.cancelled() => return Err(ReloadError::Closed),
            next = self.shared.extensions.stage() => next,
        };
        let publication = self.begin_publication()?;
        drop(staging);
        let session = Arc::clone(self);
        let reload = async move {
            session
                .shutdown_extensions(ovo_ext::SessionShutdownReason::Reload, None)
                .await;
            let previous_defaults = session.default_tool_set();
            let settings = Arc::clone(&session);
            super::on_session_thread("ovo-session-reload", move || settings.reload_settings())
                .await
                .map_err(|_| ReloadError::Worker)?;
            session.shared.extensions.install(next);
            session.shared.lock().extensions =
                super::extensions::ExtensionRoute::Live(session.shared.extensions.clone());
            let start = session
                .start_extensions(
                    ovo_ext::SessionStartReason::Reload,
                    ovo_ext::ResourcesDiscoverReason::Reload,
                    None,
                )
                .await
                .map_err(|_| ReloadError::Worker)?;
            let added_defaults = session
                .default_tool_set()
                .into_iter()
                .filter(|name| !previous_defaults.contains(name))
                .collect::<Vec<_>>();
            session.rebuild_runtime(&added_defaults)?;
            start.claim();
            publication.finish();
            Ok(())
        };
        let (done, receipt) = oneshot::channel();
        self.spawner.spawn(Box::pin(async move {
            let _closed = done.send(reload.await);
        }));
        receipt.await.map_err(|_| ReloadError::Worker)?
    }

    fn reload_settings(&self) {
        self.edit_settings(|settings| {
            settings.reload();
            // Sync the agent without writing the just-loaded modes back.
            self.agent
                .set_steering_mode(queue_mode(settings.steering_mode()));
            self.agent
                .set_follow_up_mode(queue_mode(settings.follow_up_mode()));
            // Resource paths depend on the separate global and project scopes.
            self.resource_loader
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .reload(settings);
        });
    }

    /// `getDefaultTools` of the reload: the settings list over
    /// `DEFAULT_TOOL_NAMES` with the default-modifiers applied, or empty
    /// when the tool selection does not derive from the defaults.
    fn default_tool_set(&self) -> Vec<String> {
        if !uses_default_tools(&self.tools_option) {
            return Vec::new();
        }
        let base = {
            let settings = self.shared.settings();
            settings.default_tools().unwrap_or_else(|| {
                ovo_config::settings::DEFAULT_TOOL_NAMES
                    .iter()
                    .map(|name| (*name).to_owned())
                    .collect()
            })
        };
        ovo_config::settings::apply_tool_modifiers(
            &base,
            &default_tool_modifiers(&self.tools_option),
        )
    }

    /// `_buildRuntime` reduced to built-in tools: a fresh registry over
    /// the new settings, the current loadout plus the newly added default
    /// tools, and the system-prompt base over the reloaded resources.
    fn rebuild_runtime(&self, added_defaults: &[String]) -> Result<(), ReloadError> {
        let shell = self.shell_environment();
        let settings = self.shared.settings();
        let dynamic = self
            .dynamic_tools
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let extensions = self.extensions();
        let (registry, new_shell) = create_tool_registry(&super::RegistryInputs {
            cwd: &self.cwd,
            executor: &self.executor,
            shell_temp_dir: Some(&shell.temp_dir),
            shell_bin_dir: shell.bin_dir.as_ref(),
            settings: &settings,
            home: &self.home,
            extensions: &extensions,
            dynamic_tools: &dynamic,
            self_weak: &self.self_weak,
            context_gate: &self.context_gate,
            nested: &self.nested,
        })?;
        drop(settings);
        // `_buildRuntime` replaces the registry wholesale. Navigation and
        // later activation read the replacement, and the user shell keeps
        // the environment captured beside its tool context.
        *self
            .registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Arc::clone(&registry);
        *self
            .shell_environment
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = new_shell;

        let current = self.active_tool_names();
        let mut next = current.clone();
        for name in added_defaults {
            if registry.is_activated_on_registration(name) && !next.contains(name) {
                next.push(name.clone());
            }
        }
        // `_isAllowedTool`: excluded names never activate; an allowlist
        // selection activates every allowlisted registered tool.
        let excluded = crate::tools::create_tool_name_matcher(&self.exclude_tools);
        if let ToolsOption::Allow(entries) = &self.tools_option {
            let allowed = crate::tools::create_tool_name_matcher(entries);
            next.retain(|name| allowed(name) && !excluded(name));
            next.extend(registry.allowlist_additions(entries, &next, &excluded));
        } else {
            next.retain(|name| !excluded(name));
        }
        let loadout = registry.apply_tool_loadout(&current, &next);
        let active_names = loadout
            .iter()
            .map(|tool| tool.tool().name.clone())
            .collect::<Vec<_>>();
        let declared = registry.apply_prepare_loadout(loadout);
        let declared_names = declared
            .iter()
            .map(|tool| tool.tool().name.clone())
            .collect::<Vec<_>>();
        self.agent.set_tools(declared);
        self.active_tools
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone_from(&active_names);
        self.declared_tools
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone_from(&declared_names);

        // The loader lock releases at the end of the statement, before the
        // system base publishes under its own lock.
        let base = build_system_prompt_base(
            &self.cwd,
            &self.package_dir,
            &registry,
            declared_names,
            self.resource_loader
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .resources(),
        );
        *self
            .system_base
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = base;
        *self
            .run_prompt_override
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        Ok(())
    }
}
