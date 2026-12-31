// Ported from earendil-works/pi packages/coding-agent/src/core/session-manager.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/utils/paths.ts (MIT).
//! Path resolution, encoding, and comparison helpers.
//!
//! Session identity paths are already resolved by callers. `resolve_host_path`
//! is the export destination resolver and performs the contract's leading `~`
//! expansion without upstream's `file://` handling.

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
pub(crate) fn resolve(path: impl AsRef<Path>) -> Result<PathBuf, RelativePath> {
    let input = path.as_ref();
    if !input.is_absolute() {
        return Err(RelativePath(input.to_string_lossy().into_owned()));
    }
    Ok(lexical(input))
}

/// Discovery matches the literal suffix without decoding the rest of the name.
pub(crate) fn is_jsonl(name: &std::ffi::OsStr) -> bool {
    name.as_encoded_bytes().ends_with(b".jsonl")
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

/// An ISO timestamp with every `:` and `.` replaced by `-` for use in a file name.
#[must_use]
pub(crate) fn encode_timestamp(iso_timestamp: &str) -> String {
    iso_timestamp
        .chars()
        .map(|c| if matches!(c, ':' | '.') { '-' } else { c })
        .collect()
}

/// `{timestamp with every ":" and "." replaced by "-"}_{id}.jsonl`.
#[must_use]
pub(crate) fn file_name(iso_timestamp: &str, id: &str) -> String {
    format!("{}_{id}.jsonl", encode_timestamp(iso_timestamp))
}

/// Lexically normalize a host path without touching the filesystem.
fn lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if out.file_name().is_some() {
                    out.pop();
                } else if !out.is_absolute() {
                    out.push("..");
                }
            }
            _ => out.push(component.as_os_str()),
        }
    }
    out
}

#[cfg(windows)]
fn check_windows_components(path: &Path) -> std::io::Result<()> {
    for part in path.components() {
        // A drive prefix inside a normal component would reset the base
        // when joining the leaf to the resolved parent.
        if let Component::Normal(name) = part
            && name.as_encoded_bytes().contains(&b':')
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "embedded drive or stream in export path",
            ));
        }
    }
    Ok(())
}

/// Resolve `input` against `base` or `home` using the same spelling for
/// lookup and publication. Verbatim Windows paths stay literal.
pub(crate) fn resolve_host_path(
    input: &Path,
    base: &Path,
    home: &Path,
) -> std::io::Result<PathBuf> {
    #[cfg(windows)]
    check_windows_components(input)?;
    let (base, input) = input
        .strip_prefix("~")
        .map_or((base, input), |rest| (home, rest));
    #[cfg(not(windows))]
    {
        if input.is_absolute() {
            return Ok(lexical(input));
        }
        Ok(lexical(&std::path::absolute(base)?.join(input)))
    }
    #[cfg(windows)]
    {
        use std::io::{Error, ErrorKind};
        use std::path::Prefix;

        if input.is_absolute() {
            return std::path::absolute(input);
        }
        check_windows_components(base)?;
        if !base.is_absolute() {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "export requires an absolute base directory",
            ));
        }
        let mut parts = input.components();
        let relative = if let Some(Component::Prefix(prefix)) = parts.next() {
            if let Prefix::Disk(drive) = prefix.kind()
                && let Some(Component::Prefix(root)) = base.components().next()
                && let Prefix::Disk(letter) | Prefix::VerbatimDisk(letter) = root.kind()
                && drive.eq_ignore_ascii_case(&letter)
            {
                parts.as_path()
            } else {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "drive-relative export requires a working directory on the same drive",
                ));
            }
        } else {
            input
        };
        // GetFullPathNameW normalizes ordinary trailing dots and spaces, but
        // std leaves explicitly verbatim paths in their literal namespace.
        std::path::absolute(base.join(relative))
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
