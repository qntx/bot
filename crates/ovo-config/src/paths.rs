// Ported from earendil-works/pi packages/coding-agent/src/core/source-info.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/utils/paths.ts (MIT).
//! pi-compatible lexical paths and `fs.realpathSync` canonicalization.

use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};

fn normalize_windows_shell_path(file_path: &str) -> String {
    if !file_path.starts_with('/') || file_path.starts_with("//") || file_path.contains('\\') {
        return file_path.to_owned();
    }
    let rest = &file_path[1..];
    let lower = rest.to_ascii_lowercase();
    let rest = if lower.starts_with("mnt/") {
        &rest[4..]
    } else if lower.starts_with("cygdrive/") {
        &rest[9..]
    } else {
        rest
    };
    let mut chars = rest.chars();
    let Some(drive) = chars.next() else {
        return file_path.to_owned();
    };
    if !drive.is_ascii_alphabetic() {
        return file_path.to_owned();
    }
    let suffix = chars.as_str();
    if !suffix.is_empty() && !suffix.starts_with('/') {
        return file_path.to_owned();
    }
    let suffix = suffix
        .strip_prefix('/')
        .unwrap_or(suffix)
        .replace('/', "\\");
    format!("{}:\\{suffix}", drive.to_ascii_uppercase())
}

fn percent_decode(input: &str) -> Option<Vec<u8>> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while let Some(&byte) = bytes.get(index) {
        if byte != b'%' {
            out.push(byte);
            index += 1;
            continue;
        }
        if index + 2 >= bytes.len() {
            return None;
        }
        let hex = input.get(index + 1..index + 3)?;
        let value = u8::from_str_radix(hex, 16).ok()?;
        out.push(value);
        index += 3;
    }
    Some(out)
}

fn file_url_to_path(input: &str) -> Option<String> {
    let rest = input.strip_prefix("file://")?;
    let slash = rest.find('/').unwrap_or(rest.len());
    let host = rest.get(..slash)?;
    let encoded_path = if slash == rest.len() {
        "/"
    } else {
        rest.get(slash..)?
    };
    if cfg!(windows) {
        let decoded = percent_decode(encoded_path)?;
        let mut text = String::from_utf8(decoded).ok()?;
        if text.contains('/') && host.is_empty() {
            let mut chars = text.chars();
            if chars.next() == Some('/')
                && chars.next().is_some_and(|c| c.is_ascii_alphabetic())
                && chars.next() == Some(':')
            {
                text.remove(0);
            }
        }
        let path = text.replace('/', "\\");
        if host.is_empty() || host.eq_ignore_ascii_case("localhost") {
            Some(path)
        } else {
            Some(format!("\\\\{host}{path}"))
        }
    } else {
        if !host.is_empty() && !host.eq_ignore_ascii_case("localhost") {
            return None;
        }
        let lowered = encoded_path.to_ascii_lowercase();
        if lowered.contains("%2f") {
            return None;
        }
        let decoded = percent_decode(encoded_path)?;
        String::from_utf8(decoded).ok()
    }
}

/// utils/paths.ts `normalizePath`: `~`, `~/` (and `~\` on Windows) against
/// the supplied home, `file://` URLs to paths.
#[must_use]
pub fn normalize(input: &str, home: &Path) -> PathBuf {
    let mut normalized = input.to_owned();
    if cfg!(windows) {
        normalized = normalize_windows_shell_path(&normalized);
    }
    if normalized == "~" {
        return home.to_path_buf();
    }
    if normalized.starts_with("~/") || (cfg!(windows) && normalized.starts_with("~\\")) {
        let mut path = home.to_path_buf();
        path.push(&normalized[2..]);
        return path;
    }
    if normalized.starts_with("file://")
        && let Some(path) = file_url_to_path(&normalized)
    {
        return PathBuf::from(path);
    }
    PathBuf::from(normalized)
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

fn lexical_normalize(path: &Path) -> PathBuf {
    let absolute = path.is_absolute();
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::ParentDir if !absolute => out.push(".."),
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

pub(crate) fn lexical(path: &Path) -> PathBuf {
    lexical_normalize(path)
}

fn lexical_resolve_path(path: &Path, base: &Path) -> PathBuf {
    if path.is_absolute() {
        lexical_normalize(path)
    } else {
        lexical_normalize(&base.join(path))
    }
}

/// Node `resolve` of an input path against a base directory, with `~`
/// expansion against the supplied home (utils/paths.ts `resolvePath`).
#[must_use]
pub fn resolve(input: &str, base: &Path, home: &Path) -> PathBuf {
    let normalized = normalize(input, home);
    let normalized_base = normalize(&base.to_string_lossy(), home);
    lexical_resolve_path(&normalized, &normalized_base)
}

fn split_absolute(path: &Path) -> Option<(PathBuf, Vec<OsString>)> {
    if !path.is_absolute() {
        return None;
    }
    let mut root = PathBuf::new();
    let mut parts = Vec::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => root.push(prefix.as_os_str()),
            Component::RootDir => root.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => parts.push(OsString::from("..")),
            Component::Normal(part) => parts.push(part.to_os_string()),
        }
    }
    Some((root, parts))
}

fn canonicalize_inner(input: &Path, hops: u8) -> Result<PathBuf, ()> {
    if hops >= 40 {
        return Err(());
    }
    let lexical = lexical_normalize(input);
    let Some((root, parts)) = split_absolute(&lexical) else {
        return Err(());
    };
    let mut resolved = root;
    for (index, part) in parts.iter().enumerate() {
        let candidate = resolved.join(part);
        let metadata = std::fs::symlink_metadata(&candidate).map_err(|_| ())?;
        if metadata.file_type().is_symlink() {
            let target = std::fs::read_link(&candidate).map_err(|_| ())?;
            let mut next = lexical_resolve_path(&target, &resolved);
            for rest in parts.iter().skip(index + 1) {
                next.push(rest);
            }
            return canonicalize_inner(&next, hops + 1);
        }
        resolved = candidate;
    }
    Ok(resolved)
}

/// Node `realpathSync` without the throw: symlinks resolved link by link,
/// casing preserved; dangling paths and loops return the input unchanged.
#[must_use]
pub fn canonicalize(path: &Path) -> PathBuf {
    canonicalize_inner(path, 0).unwrap_or_else(|()| path.to_path_buf())
}

/// The dedupe key of a resource path: canonicalized, then case-folded on
/// Windows only (source-info.ts `getResourcePathKey`).
#[must_use]
pub fn resource_path_key(path: &Path) -> String {
    comparison_key(&canonicalize(path))
}

pub(crate) fn comparison_key(path: &Path) -> String {
    let resolved = lexical_normalize(path).to_string_lossy().into_owned();
    if cfg!(windows) {
        resolved.to_lowercase()
    } else {
        resolved
    }
}

pub(crate) fn paths_equal(left: &Path, right: &Path) -> bool {
    comparison_key(left) == comparison_key(right)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn normalize_expands_tilde() {
        let home = Path::new("/home/user");
        assert_eq!(normalize("~", home), home);
        assert_eq!(normalize("~/x", home), home.join("x"));
        assert_eq!(normalize("~other/x", home), PathBuf::from("~other/x"));
    }

    #[test]
    fn normalize_decodes_file_urls() {
        let home = Path::new("/home/user");
        if cfg!(windows) {
            assert_eq!(
                normalize("file:///C:/a%20b", home),
                PathBuf::from("C:\\a b")
            );
        } else {
            assert_eq!(normalize("file:///a%20b", home), PathBuf::from("/a b"));
            assert_eq!(
                normalize("file://example.test/a", home),
                PathBuf::from("file://example.test/a"),
            );
        }
    }

    #[test]
    fn windows_shell_paths_convert_as_a_pure_function() {
        assert_eq!(normalize_windows_shell_path("/c/x/y"), "C:\\x\\y");
        assert_eq!(normalize_windows_shell_path("/MNT/d/x"), "D:\\x");
        assert_eq!(normalize_windows_shell_path("/cygdrive/e"), "E:\\");
        assert_eq!(normalize_windows_shell_path("/not-drive/x"), "/not-drive/x");
    }

    #[test]
    fn canonicalize_keeps_input_case_on_case_insensitive_filesystems() {
        let temp = tempfile::tempdir().unwrap();
        let upper = temp.path().join("Proj");
        fs::create_dir(&upper).unwrap();
        let lower = temp.path().join("proj");
        if fs::symlink_metadata(&lower).is_err() {
            return;
        }
        let canonical = canonicalize(&lower);
        assert_eq!(canonical.file_name().and_then(|n| n.to_str()), Some("proj"));
        assert_ne!(canonical, fs::canonicalize(&lower).unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn canonicalize_follows_absolute_and_relative_symlinks() {
        let temp = tempfile::tempdir().unwrap();
        let target = temp.path().join("target");
        fs::create_dir(&target).unwrap();
        let middle = temp.path().join("middle");
        let link = temp.path().join("link");
        std::os::unix::fs::symlink(&target, &middle).unwrap();
        std::os::unix::fs::symlink(Path::new("middle"), &link).unwrap();
        assert_eq!(canonicalize(&link), canonicalize(&target));
    }

    #[cfg(unix)]
    #[test]
    fn canonicalize_returns_input_for_dangling_paths_and_loops() {
        let temp = tempfile::tempdir().unwrap();
        let missing = temp.path().join("missing");
        assert_eq!(canonicalize(&missing), missing);
        let a = temp.path().join("a");
        let b = temp.path().join("b");
        std::os::unix::fs::symlink(&b, &a).unwrap();
        std::os::unix::fs::symlink(&a, &b).unwrap();
        assert_eq!(canonicalize(&a), a);
    }

    #[test]
    fn resolve_collapses_lexical_segments_against_the_base() {
        let home = Path::new("/home/user");
        assert_eq!(
            resolve("x/../y", Path::new("/a/./b"), home),
            PathBuf::from("/a/b/y"),
        );
        assert_eq!(
            resolve("/x/./y", Path::new("/a"), home),
            PathBuf::from("/x/y")
        );
    }

    #[test]
    fn paths_equal_is_lexical_without_case_folding_off_windows() {
        assert!(paths_equal(Path::new("/a/./b"), Path::new("/a/b")));
        if cfg!(windows) {
            assert!(paths_equal(Path::new("C:/X"), Path::new("c:/x")));
        } else {
            assert!(!paths_equal(Path::new("/a/B"), Path::new("/a/b")));
        }
    }
}

// parity: CONFIG-PATHS

#[cfg(test)]
#[allow(
    clippy::panic,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "vector replay assertions use fixed-shape case tables"
)]
mod parity_vectors {
    use std::fs;

    use ovo_testkit::support::{js_value_eq, vector_cases};
    use serde_json::Value;

    use super::*;

    fn slash(path: &Path) -> String {
        path.to_string_lossy().into_owned()
    }

    fn mask(text: &str, root: &Path, home: &Path) -> String {
        let canonical = fs::canonicalize(root)
            .unwrap_or_else(|_| root.to_path_buf())
            .to_string_lossy()
            .into_owned();
        text.replace(&home.to_string_lossy().into_owned(), "$HOME")
            .replace(&canonical, "$ROOT")
            .replace(&root.to_string_lossy().into_owned(), "$ROOT")
    }

    #[test]
    fn config_paths_posix_helper_vectors() {
        for case in vector_cases("vectors/config/paths.json") {
            if case["name"].as_str() != Some("helpers/posix") {
                continue;
            }
            let root = tempfile::tempdir().unwrap();
            let home = root.path().join("home");
            fs::create_dir_all(&home).unwrap();
            fs::create_dir_all(root.path().join("real/dir")).unwrap();
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(root.path().join("real"), root.path().join("link"))
                    .unwrap();
                std::os::unix::fs::symlink("real/dir", root.path().join("rel")).unwrap();
                std::os::unix::fs::symlink(root.path().join("loop-b"), root.path().join("loop-a"))
                    .unwrap();
                std::os::unix::fs::symlink(root.path().join("loop-a"), root.path().join("loop-b"))
                    .unwrap();
            }
            let expected = &case["expected"];
            let normalize = expected["normalize"]
                .as_array()
                .unwrap()
                .iter()
                .map(|entry| {
                    let input = entry["input"].as_str().unwrap();
                    serde_json::json!({
                        "input": input,
                        "value": mask(&slash(&normalize(input, &home)), root.path(), &home),
                    })
                })
                .collect::<Vec<_>>();
            let actual_normalize = Value::Array(normalize);
            assert!(
                js_value_eq(&actual_normalize, &expected["normalize"]),
                "normalize differs\nactual: {actual_normalize}\nexpected: {}",
                expected["normalize"]
            );

            let resolve_values = expected["resolve"]
                .as_array()
                .unwrap()
                .iter()
                .map(|entry| {
                    let input = entry["input"].as_str().unwrap();
                    let base = root.path().join("base");
                    serde_json::json!({
                        "input": input,
                        "base": "$ROOT/base",
                        "value": mask(&slash(&resolve(input, &base, &home)), root.path(), &home),
                    })
                })
                .collect::<Vec<_>>();
            assert!(js_value_eq(
                &Value::Array(resolve_values),
                &expected["resolve"]
            ));

            let canonical = expected["canonical"]
                .as_array()
                .unwrap()
                .iter()
                .map(|entry| {
                    let input = entry["input"].as_str().unwrap();
                    let path = lexical(&root.path().join(input.trim_prefix("$ROOT/")));
                    serde_json::json!({
                        "input": input,
                        "value": mask(&slash(&canonicalize(&path)), root.path(), &home),
                    })
                })
                .collect::<Vec<_>>();
            let actual_canonical = Value::Array(canonical);
            assert!(
                js_value_eq(&actual_canonical, &expected["canonical"]),
                "canonical differs\nactual: {actual_canonical}\nexpected: {}",
                expected["canonical"]
            );

            let equal = expected["equal"]
                .as_array()
                .unwrap()
                .iter()
                .map(|entry| {
                    let left = entry["left"].as_str().unwrap();
                    let right = entry["right"].as_str().unwrap();
                    serde_json::json!({
                        "left": left,
                        "right": right,
                        "value": paths_equal(Path::new(left), Path::new(right)),
                        "key": comparison_key(Path::new(left)),
                    })
                })
                .collect::<Vec<_>>();
            assert!(js_value_eq(&Value::Array(equal), &expected["equal"]));
        }
    }
}
