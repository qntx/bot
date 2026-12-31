// Ported from earendil-works/pi packages/coding-agent/src/core/tools/path-utils.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/utils/paths.ts (MIT).
//! Path normalization and read-path fallback resolution.

use std::path::Path;

use unicode_normalization::UnicodeNormalization;
use url::Url;

const NARROW_NO_BREAK_SPACE: char = '\u{202f}';

/// Path resolution failure.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PathError {
    /// A `file://` URL cannot be represented as a local path.
    #[error("{0}")]
    FileUrl(String),
}

const fn is_unicode_space(ch: char) -> bool {
    matches!(
        ch,
        '\u{a0}' | '\u{2000}'..='\u{200a}' | '\u{202f}' | '\u{205f}' | '\u{3000}'
    )
}

fn normalize_windows_shell_path(path: &str) -> String {
    if !path.starts_with('/') || path.starts_with("//") || path.contains('\\') {
        return path.to_owned();
    }
    let without_mount = path
        .strip_prefix("/mnt")
        .or_else(|| path.strip_prefix("/cygdrive"))
        .unwrap_or(path);
    let Some(without_slash) = without_mount.strip_prefix('/') else {
        return path.to_owned();
    };
    let mut chars = without_slash.chars();
    let Some(drive) = chars.next() else {
        return path.to_owned();
    };
    if !drive.is_ascii_alphabetic() {
        return path.to_owned();
    }
    let rest = chars.as_str();
    if !(rest.is_empty() || rest.starts_with('/')) {
        return path.to_owned();
    }
    let suffix = rest.trim_prefix('/').replace('/', "\\");
    format!("{}:\\{suffix}", drive.to_ascii_uppercase())
}

fn normalize_path(input: &str, home: Option<&str>) -> Result<String, PathError> {
    let mut normalized = input
        .chars()
        .map(|ch| if is_unicode_space(ch) { ' ' } else { ch })
        .collect::<String>();
    if let Some(stripped) = normalized.strip_prefix('@') {
        normalized = stripped.to_owned();
    }
    if cfg!(windows) {
        normalized = normalize_windows_shell_path(&normalized);
    }
    if let Some(home) = home {
        if normalized == "~" {
            return Ok(home.to_owned());
        }
        if let Some(rest) = normalized.strip_prefix("~/") {
            return Ok(format!("{home}/{rest}"));
        }
        if cfg!(windows)
            && let Some(rest) = normalized.strip_prefix("~\\")
        {
            return Ok(format!("{home}\\{rest}"));
        }
    }
    if normalized.starts_with("file://") {
        return file_url_to_path(&normalized);
    }
    Ok(normalized)
}

fn file_url_to_path(value: &str) -> Result<String, PathError> {
    let lower = value.to_ascii_lowercase();
    if lower.contains("%2f") {
        return Err(PathError::FileUrl(String::from(
            "File URL path must not include encoded / characters",
        )));
    }
    let url = Url::parse(value).map_err(|error| PathError::FileUrl(error.to_string()))?;
    let host = url.host_str().unwrap_or_default();
    if !host.is_empty() && host != "localhost" {
        let platform = if cfg!(windows) {
            "win32"
        } else if cfg!(target_os = "macos") {
            "darwin"
        } else {
            "linux"
        };
        return Err(PathError::FileUrl(format!(
            "File URL host must be \"localhost\" or empty on {platform}"
        )));
    }
    url.to_file_path()
        .map_err(|()| PathError::FileUrl(String::from("File URL path must be an absolute path")))
        .map(|path| path.to_string_lossy().into_owned())
}

fn posix_normalize(path: &str) -> String {
    let absolute = path.starts_with('/');
    let mut parts = Vec::<&str>::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                if parts.last().is_some_and(|last| *last != "..") {
                    parts.pop();
                } else if !absolute {
                    parts.push("..");
                }
            }
            part => parts.push(part),
        }
    }
    let joined = parts.join("/");
    if absolute {
        format!("/{joined}")
    } else if joined.is_empty() {
        String::from(".")
    } else {
        joined
    }
}

fn posix_resolve(base: &str, input: &str) -> String {
    let combined = if input.starts_with('/') {
        input.to_owned()
    } else {
        format!("{base}/{input}")
    };
    let normalized = posix_normalize(&combined);
    if normalized.len() > 1 {
        normalized.trim_end_matches('/').to_owned()
    } else {
        normalized
    }
}

/// Resolve a tool path against `cwd`, after pi's path normalizations.
///
/// When `home` is `None`, a leading `~` is not expanded.
///
/// # Errors
/// Returns [`PathError::FileUrl`] when a `file://` URL is invalid for the
/// local filesystem.
pub fn resolve_to_cwd(path: &str, cwd: &str, home: Option<&str>) -> Result<String, PathError> {
    let normalized = normalize_path(path, home)?;
    let normalized_base = normalize_path(cwd, home)?;
    Ok(posix_resolve(&normalized_base, &normalized))
}

async fn exists(path: &str) -> bool {
    tokio::fs::metadata(Path::new(path)).await.is_ok()
}

fn am_pm_variant(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    let mut index = 0usize;
    while index < path.len() {
        let rest = &path[index..];
        let bytes = rest.as_bytes();
        let matched = bytes.len() >= 4
            && bytes.first() == Some(&b' ')
            && bytes.get(3) == Some(&b'.')
            && (rest.get(1..3).is_some_and(|letters| {
                letters.eq_ignore_ascii_case("am") || letters.eq_ignore_ascii_case("pm")
            }));
        if matched {
            out.push(NARROW_NO_BREAK_SPACE);
            out.push_str(rest.get(1..3).unwrap_or_default());
            out.push('.');
            index += 4;
        } else {
            let ch = rest.chars().next().unwrap_or_default();
            out.push(ch);
            index += ch.len_utf8();
        }
    }
    out
}

fn curly_quote_variant(path: &str) -> String {
    path.replace('\'', "\u{2019}")
}

/// Resolve a read path, trying macOS screenshot-name and Unicode variants.
///
/// # Errors
/// Returns [`PathError::FileUrl`] when a `file://` URL is invalid for the
/// local filesystem.
pub async fn resolve_read_path(
    path: &str,
    cwd: &str,
    home: Option<&str>,
) -> Result<String, PathError> {
    let resolved = resolve_to_cwd(path, cwd, home)?;
    if exists(&resolved).await {
        return Ok(resolved);
    }
    let am_pm = am_pm_variant(&resolved);
    if am_pm != resolved && exists(&am_pm).await {
        return Ok(am_pm);
    }
    let nfd = resolved.nfd().collect::<String>();
    if nfd != resolved && exists(&nfd).await {
        return Ok(nfd);
    }
    let curly = curly_quote_variant(&resolved);
    if curly != resolved && exists(&curly).await {
        return Ok(curly);
    }
    let nfd_curly = curly_quote_variant(&nfd);
    if nfd_curly != resolved
        && nfd_curly != nfd
        && nfd_curly != curly
        && exists(&nfd_curly).await
    {
        return Ok(nfd_curly);
    }
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_posix_paths_lexically() {
        assert_eq!(posix_resolve("/a/b", "../c/./d"), "/a/c/d");
        assert_eq!(posix_resolve("/a", "//x/../y"), "/y");
        assert_eq!(posix_resolve("/", "../x"), "/x");
    }

    #[test]
    fn converts_shell_drive_paths() {
        assert_eq!(normalize_windows_shell_path("/c/users/x"), "C:\\users\\x");
        assert_eq!(normalize_windows_shell_path("/mnt/d/x"), "D:\\x");
        assert_eq!(normalize_windows_shell_path("//c/x"), "//c/x");
    }
}
