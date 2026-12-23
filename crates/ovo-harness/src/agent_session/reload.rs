//! `AgentSession::reload` (agent-session.ts L3907-L3949): reload settings
//! and resources mid-session and rebuild the runtime over them.
//!
//! The extension half of upstream's sequence — `session_shutdown`, runner
//! invalidation, flag values, `session_start` — is latent: ovo has no
//! extension host yet, so there is no runner to invalidate and no listener
//! to notify. `resetApiProviders` (pi-ai compat.ts L212-L216) clears the
//! provider registry so runtime-registered providers drop and the
//! stateless builtins re-register; ovo-ai has no such registry — api
//! implementations associate statically and custom providers compose
//! through models.json — so the counterpart is the empty operation.
//!
//! Upstream's `_pendingToolNames` dance in `reload` re-activates extension
//! tools that re-register through the rebuild; with no extension tools the
//! pending set is always empty and the machine reduces to the empty
//! operation as well.

use super::{AgentSession, create_tool_registry, queue_mode};
use crate::system_prompt::SystemPromptOptions;
use crate::tools::{ToolsOption, default_tool_modifiers, uses_default_tools};

/// `reload`'s validation errors, verbatim upstream.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ReloadError {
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

impl AgentSession {
    /// `reload` (agent-session.ts L3907-L3949): re-read the settings files,
    /// sync the queue modes off them, reload the resources, activate newly
    /// added default tools, and rebuild the runtime.
    ///
    /// Removed default tools stay active; tools disabled during the
    /// session stay disabled unless the setting newly adds them.
    ///
    /// # Errors
    /// Returns [`ReloadError`] while streaming or compacting, checked in
    /// this order before anything mutates.
    #[expect(
        clippy::unused_async,
        clippy::unused_async_trait_impl,
        reason = "upstream's reload is async over its write queue and resource loader; ovo's are synchronous, and the async signature keeps the call-site interface"
    )]
    pub async fn reload(&self) -> Result<(), ReloadError> {
        if self.is_streaming() {
            return Err(ReloadError::Streaming);
        }
        if self.is_compacting() {
            return Err(ReloadError::Compacting);
        }

        let previous_defaults = self.default_tool_set();
        let (steering, follow_up) = {
            let mut settings = self
                .settings
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            settings.reload();
            let modes = (
                queue_mode(settings.steering_mode()),
                queue_mode(settings.follow_up_mode()),
            );
            self.resource_loader
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .reload(&settings);
            modes
        };
        // `syncQueueModesFromSettings`: the agent copies the modes; the
        // settings write-back of the setters does not happen here.
        self.agent.set_steering_mode(steering);
        self.agent.set_follow_up_mode(follow_up);

        let added_defaults = self
            .default_tool_set()
            .into_iter()
            .filter(|name| !previous_defaults.contains(name))
            .collect::<Vec<_>>();
        self.rebuild_runtime(&added_defaults)?;
        Ok(())
    }

    /// `getDefaultTools` of the reload: the settings list over
    /// `DEFAULT_TOOL_NAMES` with the default-modifiers applied, or empty
    /// when the tool selection does not derive from the defaults.
    fn default_tool_set(&self) -> Vec<String> {
        if !uses_default_tools(&self.tools_option) {
            return Vec::new();
        }
        let base = {
            let settings = self
                .settings
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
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
        let shell_temp_dir = self.shell_temp_dir.clone();
        let (registry, _shell) = create_tool_registry(
            &self.cwd,
            &self.executor,
            Some(&shell_temp_dir),
            self.shell_bin_dir.as_ref(),
            &self
                .settings
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            &self.home,
        )?;

        let current = self.active_tool_names();
        let mut next = current.clone();
        for name in added_defaults {
            if !next.contains(name) {
                next.push(name.clone());
            }
        }
        // `_isAllowedTool`: excluded names never activate; an allowlist
        // selection activates every allowlisted registered tool.
        let excluded = crate::tools::create_tool_name_matcher(&self.exclude_tools);
        if let ToolsOption::Allow(entries) = &self.tools_option {
            let allowed = crate::tools::create_tool_name_matcher(entries);
            next.retain(|name| allowed(name) && !excluded(name));
            let additions = registry
                .names()
                .into_iter()
                .filter(|registered| {
                    allowed(registered) && !excluded(registered) && !next.contains(registered)
                })
                .collect::<Vec<_>>();
            next.extend(additions);
        } else {
            next.retain(|name| !excluded(name));
        }
        let loadout = registry.apply_tool_loadout(&current, &next);
        let active_names = loadout
            .iter()
            .map(|tool| tool.tool().name.clone())
            .collect::<Vec<_>>();
        self.agent.set_tools(loadout);
        self.active_tools
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone_from(&active_names);

        let mut base = SystemPromptOptions::new(
            self.cwd.to_string_lossy().into_owned(),
            self.package_dir.clone(),
        );
        base.selected_tools = active_names;
        base.tool_snippets = registry.snippets().to_vec();
        base.tool_guidelines = registry.guidelines().to_vec();
        {
            let loader = self
                .resource_loader
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let resources = loader.resources();
            base.custom_prompt.clone_from(&resources.custom_prompt);
            base.append_system_prompt
                .clone_from(&resources.append_system_prompt);
            base.context_files.clone_from(&resources.context_files);
            base.skills.clone_from(&resources.skills);
        }
        *self
            .system_base
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = base;
        Ok(())
    }
}
