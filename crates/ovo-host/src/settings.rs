// Ported from earendil-works/pi packages/coding-agent/src/cli/project-trust.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/main.ts (MIT).
//! Startup settings and project trust.

/// Startup settings for one working directory.
///
/// The print path's startup-settings sequence is shared with the sessions
/// subcommands: the untrusted bootstrap load yields the trust policy, project
/// trust resolves against it, then the trusted cwd-scoped load.
#[derive(Debug)]
#[non_exhaustive]
pub struct StartupSettings {
    /// The trusted cwd-scoped settings.
    pub settings: ovo_config::SettingsManager,
    /// The resolved project trust.
    pub trusted: bool,
    /// The global default-project-trust policy.
    pub policy: ovo_config::settings::DefaultProjectTrust,
}

/// Project-trust resolution for one directory: the host trust override, then
/// the stored decision, then the global `defaultProjectTrust` policy; `ask`
/// is denial where the host has no trust prompt, and nothing is written.
pub(crate) fn project_trust(
    cwd: &std::path::Path,
    trust_override: Option<bool>,
    trust_store: &ovo_config::TrustStore,
    default_policy: ovo_config::settings::DefaultProjectTrust,
) -> Result<bool, ovo_config::trust::TrustError> {
    let mut input = ovo_config::trust::TrustInput::new(cwd.to_path_buf(), crate::home_dir());
    input.trust_override = trust_override;
    input.default_project_trust = default_policy;
    match ovo_config::trust::resolve_project_trust(&input, trust_store) {
        Ok(ovo_config::trust::TrustOutcome::Decided(trusted)) => Ok(trusted),
        Ok(_) => Ok(false),
        Err(error) => Err(error),
    }
}

/// Load the startup settings for one working directory.
///
/// # Errors
/// Returns the trust-store failure (fatal upstream, never a silent denial).
pub fn load_startup_settings(
    agent: &ovo_config::AgentDir,
    cwd: &std::path::Path,
    trust_override: Option<bool>,
) -> Result<StartupSettings, ovo_config::trust::TrustError> {
    let trust_store = ovo_config::TrustStore::new(agent);
    let bootstrap = ovo_config::SettingsManager::load(agent, cwd, false);
    let policy = bootstrap.default_project_trust();
    let trusted = project_trust(cwd, trust_override, &trust_store, policy)?;
    let settings = ovo_config::SettingsManager::load(agent, cwd, trusted);
    Ok(StartupSettings {
        settings,
        trusted,
        policy,
    })
}
