// Ported from earendil-works/pi packages/coding-agent/src/cli/agent-dir-arg.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/config.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/agent-dir-arg.test.ts (MIT).
//! Host path rules: home, agent directory, package directory, and custom
//! session directory resolution.

use std::path::PathBuf;

/// The process home directory as upstream reads it.
#[must_use]
pub fn home_dir() -> PathBuf {
    std::env::var_os("HOME").map_or_default(PathBuf::from)
}

/// Agent directory resolution.
///
/// Upstream applies `--agent-dir` by setting the variable to
/// `resolve(expandTildePath(value))` — an absolute path, so the resume
/// command does not depend on the directory it runs in — and the variable
/// itself is fed through the env-value rules of `OVO_CODING_AGENT_DIR`.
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

/// `--session-dir` → env → settings `sessionDir`.
///
/// `None` when none of them sets one. Every value resolves against the host
/// working directory through the same lexical rule as `--agent-dir`: the
/// result is absolute, filesystem symlink resolution is never attempted,
/// and `..` is removed as text.
#[must_use]
pub fn custom_session_dir(
    flag: Option<&str>,
    settings: &ovo_config::SettingsManager,
    working_dir: &std::path::Path,
) -> Option<PathBuf> {
    let home = home_dir();
    if let Some(dir) = flag {
        return Some(ovo_config::paths::resolve(dir, working_dir, &home));
    }
    if let Ok(dir) = std::env::var("OVO_CODING_AGENT_SESSION_DIR")
        && !dir.is_empty()
    {
        return Some(ovo_config::paths::resolve(&dir, working_dir, &home));
    }
    settings
        .session_dir(&home)
        .map(|dir| ovo_config::paths::resolve(&dir, working_dir, &home))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_dir_flag_resolves_to_an_absolute_path() {
        // Upstream agent-dir-arg.test.ts `applyAgentDirArg`: "sets an
        // absolute path, so a resume command does not depend on the
        // directory it runs in".
        let cwd = std::env::current_dir().expect("cwd");
        let relative = resolve_agent_dir(Some("relative/agent"), &cwd);
        assert_eq!(relative.path(), cwd.join("relative/agent"));
        let tilde = resolve_agent_dir(Some("~/custom-agent"), &cwd);
        assert_eq!(tilde.path(), home_dir().join("custom-agent"));
    }
}
