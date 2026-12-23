//! Host path rules: home, agent directory, package directory, and custom
//! session directory resolution.

use std::path::PathBuf;

/// The process home directory as upstream reads it.
#[must_use]
pub fn home_dir() -> PathBuf {
    std::env::var_os("HOME").map_or_default(PathBuf::from)
}

/// Agent directory resolution: upstream applies `--agent-dir` by setting the
/// variable to `resolve(expandTildePath(value))` — an absolute path, so the
/// resume command does not depend on the directory it runs in — and the
/// variable itself is fed through the env-value rules of
/// `OVO_CODING_AGENT_DIR`.
#[must_use]
pub fn resolve_agent_dir(flag: Option<&str>, cwd: &std::path::Path) -> ovo_config::AgentDir {
    let home = home_dir();
    if let Some(flag) = flag {
        return ovo_config::AgentDir::new(ovo_config::paths::resolve(flag, cwd, &home));
    }
    ovo_config::AgentDir::resolve(std::env::var_os("OVO_CODING_AGENT_DIR").as_deref(), &home)
}

/// The package directory used in prompts and operator guidance.
#[must_use]
pub fn package_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("OVO_PACKAGE_DIR")
        && !dir.is_empty()
    {
        return PathBuf::from(dir);
    }
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(std::path::Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

/// `--session-dir` → env (`~`-expanded) → settings `sessionDir`; `None`
/// when none of them sets one — the store default is the caller's fallback
/// where the resolution needs one.
#[must_use]
pub fn custom_session_dir(
    flag: Option<&str>,
    settings: &ovo_config::SettingsManager,
) -> Option<PathBuf> {
    if let Some(dir) = flag {
        return Some(ovo_config::paths::normalize(dir, &home_dir()));
    }
    if let Ok(dir) = std::env::var("OVO_CODING_AGENT_SESSION_DIR")
        && !dir.is_empty()
    {
        return Some(ovo_config::paths::normalize(&dir, &home_dir()));
    }
    settings.session_dir(&home_dir()).map(PathBuf::from)
}
