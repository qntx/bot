//! Path resolution, encoding, and comparison helpers.
//!
//! Unlike upstream `normalizePath` this does no `~` expansion or `file://`
//! handling: callers pass already-resolved host paths.

use std::path::{Component, Path, PathBuf};

/// The path was not absolute.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("path must be absolute: {0}")]
pub(crate) struct RelativePath(pub String);

/// `path.resolve`: absolute only, lexical normalisation — collapse repeated
/// separators, drop `.`, resolve `..` (clamped at the root), drop a trailing
/// separator except at the root.
///
/// # Errors
/// Returns [`RelativePath`] when `path` is not absolute.
pub(crate) fn resolve(path: &str) -> Result<PathBuf, RelativePath> {
    let input = Path::new(path);
    if !input.is_absolute() {
        return Err(RelativePath(path.to_owned()));
    }
    let mut out = PathBuf::new();
    for component in input.components() {
        match component {
            Component::Prefix(prefix) => out.push(prefix.as_os_str()),
            Component::RootDir => out.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if out.file_name().is_some() {
                    out.pop();
                }
            }
            Component::Normal(part) => out.push(part),
        }
    }
    Ok(out)
}

/// `--${cwd.replace(/^[/\\]/, "").replace(/[/\\:]/g, "-")}--` — only the
/// first leading `/` or `\` is stripped.
#[must_use]
pub(crate) fn encode_cwd(resolved: &str) -> String {
    let stripped = resolved.trim_prefix(['/', '\\']);
    let encoded: String = stripped
        .chars()
        .map(|c| {
            if matches!(c, '/' | '\\' | ':') {
                '-'
            } else {
                c
            }
        })
        .collect();
    format!("--{encoded}--")
}

/// `agent_dir/sessions/<encode_cwd>`; does not create the directory.
#[must_use]
pub(crate) fn default_session_dir(agent_dir: &Path, cwd: &str) -> PathBuf {
    agent_dir.join("sessions").join(encode_cwd(cwd))
}

/// `{timestamp with every ":" and "." replaced by "-"}_{id}.jsonl`.
#[must_use]
pub(crate) fn file_name(iso_timestamp: &str, id: &str) -> String {
    let encoded: String = iso_timestamp
        .chars()
        .map(|c| if matches!(c, ':' | '.') { '-' } else { c })
        .collect();
    format!("{encoded}_{id}.jsonl")
}

fn push_component(path: &mut PathBuf, component: Component<'_>) {
    match component {
        Component::Prefix(prefix) => path.push(prefix.as_os_str()),
        Component::RootDir => path.push(component.as_os_str()),
        Component::CurDir => {}
        Component::ParentDir => {
            if path.as_os_str().is_empty() || !path.pop() {
                path.push("..");
            }
        }
        Component::Normal(part) => path.push(part),
    }
}

/// Lexically normalize a host path without touching the filesystem.
pub(crate) fn lexical(path: &Path) -> PathBuf {
    let absolute = path.is_absolute();
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::ParentDir if !absolute => push_component(&mut out, component),
            Component::ParentDir => {
                let before = out.clone();
                if !out.pop() {
                    out = before;
                }
                if out.as_os_str().is_empty() && absolute {
                    out.push(Path::new("/"));
                }
            }
            _ => push_component(&mut out, component),
        }
    }
    out
}

fn expand_home(path: &Path, home: &Path) -> PathBuf {
    let mut components = path.components();
    let expands = matches!(
        components.next(),
        Some(Component::Normal(part)) if part == "~"
    );
    if !expands {
        return path.to_path_buf();
    }
    let mut out = home.to_path_buf();
    for component in components {
        push_component(&mut out, component);
    }
    out
}

/// Resolve `input` against `base`, expanding a leading `~` component with
/// `home`, then lexically removing `.` and resolving `..` as Node `resolve`.
pub(crate) fn resolve_host_path(input: &Path, base: &Path, home: &Path) -> PathBuf {
    let input = expand_home(input, home);
    let base = expand_home(base, home);
    if input.is_absolute() {
        lexical(&input)
    } else {
        lexical(&base.join(input))
    }
}

/// `pathsEqual`: compare normalised paths; on Windows both sides are
/// lowercased (`getPathComparisonKey`).
#[must_use]
pub fn paths_equal(a: &Path, b: &Path) -> bool {
    if cfg!(windows) {
        a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase()
    } else {
        a == b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_windows_and_unix() {
        assert_eq!(encode_cwd("C:\\Users\\me\\proj"), "--C--Users-me-proj--");
        assert_eq!(encode_cwd("\\\\server\\share\\x"), "---server-share-x--");
        assert_eq!(encode_cwd("/a/b"), "--a-b--");
        assert_eq!(encode_cwd("/"), "----");
        assert_eq!(encode_cwd("/a-b"), "--a-b--");
        // `/a-b` and `/a/b` collide, as upstream.
        assert_eq!(
            encode_cwd("/a/b"),
            encode_cwd("/a:b").replace(':', "-").as_str()
        );
    }

    #[test]
    fn file_name_encoding() {
        assert_eq!(
            file_name("2025-01-01T00:00:00.000Z", "abc"),
            "2025-01-01T00-00-00-000Z_abc.jsonl"
        );
    }

    #[test]
    fn resolve_normalises() {
        assert_eq!(
            resolve("/a//b/./c/../d").as_deref().ok(),
            Some(Path::new("/a/b/d"))
        );
        assert_eq!(resolve("/..").as_deref().ok(), Some(Path::new("/")));
        assert!(resolve("relative/path").is_err());
    }
}
