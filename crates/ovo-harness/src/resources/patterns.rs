// Ported from earendil-works/pi packages/coding-agent/src/core/package-manager.ts (MIT).
//! Settings `skills`/`prompts` entry patterns (package-manager.ts
//! `applyPatterns` and its helpers).
//!
//! Matching reproduces minimatch's defaults through globset: `*`/`?` never
//! cross `/`, braces expand, backslash escapes, case-sensitive. globset has
//! no extglob or dotfile gate, so `+(a|b)` forms simply fail to match and
//! `*` reaches dotfiles minimatch would skip (both undocumented edges).

use std::path::{Path, PathBuf};

/// One minimatch-style test of `pattern` against `candidate`.
fn glob_match(pattern: &str, candidate: &str) -> bool {
    let Ok(glob) = globset::GlobBuilder::new(pattern)
        .literal_separator(true)
        .backslash_escape(true)
        .build()
    else {
        return false;
    };
    glob.compile_matcher().is_match(candidate)
}

fn posix(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn relative_posix(base: &Path, path: &Path) -> String {
    posix(path.trim_prefix(base))
}

/// `matchesAnyPattern`: the relative path, the file name, or the absolute
/// posix path may match; a `SKILL.md` additionally matches through its
/// parent directory.
pub(crate) fn matches_any_pattern(file_path: &Path, patterns: &[String], base_dir: &Path) -> bool {
    let rel = relative_posix(base_dir, file_path);
    let name = file_path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let full = posix(file_path);
    let is_skill_file = name == "SKILL.md";
    let parent = is_skill_file
        .then(|| file_path.parent().map(Path::to_path_buf))
        .flatten();
    patterns.iter().any(|pattern| {
        if glob_match(pattern, &rel) || glob_match(pattern, &name) || glob_match(pattern, &full) {
            return true;
        }
        let Some(parent) = &parent else {
            return false;
        };
        let parent_rel = relative_posix(base_dir, parent);
        let parent_name = parent
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        let parent_full = posix(parent);
        glob_match(pattern, &parent_rel)
            || glob_match(pattern, &parent_name)
            || glob_match(pattern, &parent_full)
    })
}

fn normalize_exact_pattern(pattern: &str) -> &str {
    pattern
        .strip_prefix("./")
        .or_else(|| pattern.strip_prefix(".\\"))
        .unwrap_or(pattern)
}

/// `matchesAnyExactPattern`: literal comparison against the relative or
/// absolute posix path (and the parent variants for `SKILL.md`); the file
/// name alone never matches.
pub(crate) fn matches_any_exact_pattern(
    file_path: &Path,
    patterns: &[String],
    base_dir: &Path,
) -> bool {
    if patterns.is_empty() {
        return false;
    }
    let rel = relative_posix(base_dir, file_path);
    let name = file_path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let full = posix(file_path);
    let is_skill_file = name == "SKILL.md";
    let parent = is_skill_file
        .then(|| file_path.parent().map(Path::to_path_buf))
        .flatten();
    patterns.iter().any(|pattern| {
        let normalized = normalize_exact_pattern(pattern);
        if normalized == rel || normalized == full {
            return true;
        }
        let Some(parent) = &parent else {
            return false;
        };
        normalized == relative_posix(base_dir, parent) || normalized == posix(parent)
    })
}

/// `isPattern`: an override prefix or a glob metacharacter makes an entry
/// a pattern rather than a plain path.
pub(crate) fn is_pattern(entry: &str) -> bool {
    is_override_pattern(entry) || entry.contains('*') || entry.contains('?')
}

/// `isOverridePattern`: `!`, `+`, or `-` prefixed entries.
pub(crate) fn is_override_pattern(entry: &str) -> bool {
    entry.starts_with('!') || entry.starts_with('+') || entry.starts_with('-')
}

/// `splitPatterns`.
pub(crate) fn split_patterns(entries: &[String]) -> (Vec<String>, Vec<String>) {
    let mut plain = Vec::new();
    let mut patterns = Vec::new();
    for entry in entries {
        if is_pattern(entry) {
            patterns.push(entry.clone());
        } else {
            plain.push(entry.clone());
        }
    }
    (plain, patterns)
}

fn override_patterns(entries: &[String]) -> Vec<&str> {
    entries
        .iter()
        .filter(|entry| is_override_pattern(entry))
        .map(String::as_str)
        .collect()
}

/// `isEnabledByOverrides` for the auto-discovered resources: exclusions
/// win, `+` force-includes override them, `-` force-excludes win overall.
pub(crate) fn is_enabled_by_overrides(
    file_path: &Path,
    entries: &[String],
    base_dir: &Path,
) -> bool {
    let overrides = override_patterns(entries);
    let excludes: Vec<String> = overrides
        .iter()
        .filter_map(|pattern| pattern.strip_prefix('!'))
        .map(str::to_owned)
        .collect();
    let force_includes: Vec<String> = overrides
        .iter()
        .filter_map(|pattern| pattern.strip_prefix('+'))
        .map(str::to_owned)
        .collect();
    let force_excludes: Vec<String> = overrides
        .iter()
        .filter_map(|pattern| pattern.strip_prefix('-'))
        .map(str::to_owned)
        .collect();
    let excluded = !excludes.is_empty() && matches_any_pattern(file_path, &excludes, base_dir);
    let force_included = !force_includes.is_empty()
        && matches_any_exact_pattern(file_path, &force_includes, base_dir);
    let force_excluded = !force_excludes.is_empty()
        && matches_any_exact_pattern(file_path, &force_excludes, base_dir);
    (!excluded || force_included) && !force_excluded
}

/// `applyPatterns`: plain patterns include, `!` excludes, `+` re-adds from
/// the full list, `-` removes even force-included paths. Membership is all
/// the callers use, so the result is a set of posix keys.
pub(crate) fn apply_patterns(
    all_paths: &[PathBuf],
    patterns: &[String],
    base_dir: &Path,
) -> std::collections::HashSet<PathBuf> {
    let mut includes = Vec::new();
    let mut excludes = Vec::new();
    let mut force_includes = Vec::new();
    let mut force_excludes = Vec::new();
    for pattern in patterns {
        if let Some(rest) = pattern.strip_prefix('+') {
            force_includes.push(rest.to_owned());
        } else if let Some(rest) = pattern.strip_prefix('-') {
            force_excludes.push(rest.to_owned());
        } else if let Some(rest) = pattern.strip_prefix('!') {
            excludes.push(rest.to_owned());
        } else {
            includes.push(pattern.clone());
        }
    }
    let mut result: Vec<PathBuf> = if includes.is_empty() {
        all_paths.to_vec()
    } else {
        all_paths
            .iter()
            .filter(|path| matches_any_pattern(path, &includes, base_dir))
            .cloned()
            .collect()
    };
    if !excludes.is_empty() {
        result.retain(|path| !matches_any_pattern(path, &excludes, base_dir));
    }
    if !force_includes.is_empty() {
        for path in all_paths {
            if !result.contains(path) && matches_any_exact_pattern(path, &force_includes, base_dir)
            {
                result.push(path.clone());
            }
        }
    }
    if !force_excludes.is_empty() {
        result.retain(|path| !matches_any_exact_pattern(path, &force_excludes, base_dir));
    }
    result.into_iter().collect()
}
