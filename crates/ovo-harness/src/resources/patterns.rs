// Ported from earendil-works/pi packages/coding-agent/src/core/package-manager.ts (MIT).
//! Settings `skills`/`prompts` entry patterns (package-manager.ts
//! `applyPatterns` and its helpers).
//!
//! Matching reproduces minimatch's defaults through globset: `*`/`?` never
//! cross `/`, braces expand, backslash escapes, case-sensitive. globset has
//! no extglob or dotfile gate, so `+(a|b)` forms simply fail to match and
//! `*` reaches dotfiles minimatch would skip (both undocumented edges).
//!
//! Patterns compile once per batch: the include/exclude lists of one
//! `applyPatterns` call and the override lists of one auto-discovery
//! resolution are fixed while every candidate file is tested, so each
//! pattern builds its `GlobMatcher` a single time rather than per file.

use std::path::{Path, PathBuf};

/// One minimatch-style glob, compiled once for every file it tests.
/// A pattern globset cannot parse never matches.
struct CompiledGlob {
    matcher: Option<globset::GlobMatcher>,
}

impl CompiledGlob {
    fn compile(pattern: &str) -> Self {
        let matcher = globset::GlobBuilder::new(pattern)
            .literal_separator(true)
            .backslash_escape(true)
            .build()
            .ok()
            .map(|glob| glob.compile_matcher());
        Self { matcher }
    }

    fn is_match(&self, candidate: &str) -> bool {
        self.matcher
            .as_ref()
            .is_some_and(|matcher| matcher.is_match(candidate))
    }
}

fn compile_globs(patterns: &[String]) -> Vec<CompiledGlob> {
    patterns
        .iter()
        .map(|pattern| CompiledGlob::compile(pattern))
        .collect()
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
fn matches_any_pattern(file_path: &Path, patterns: &[CompiledGlob], base_dir: &Path) -> bool {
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
        if pattern.is_match(&rel) || pattern.is_match(&name) || pattern.is_match(&full) {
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
        pattern.is_match(&parent_rel)
            || pattern.is_match(&parent_name)
            || pattern.is_match(&parent_full)
    })
}

fn normalize_exact_pattern(pattern: &str) -> &str {
    pattern
        .strip_prefix("./")
        .or_else(|| pattern.strip_prefix(".\\"))
        .unwrap_or(pattern)
}

fn normalize_exact_patterns(patterns: &[String]) -> Vec<String> {
    patterns
        .iter()
        .map(|pattern| normalize_exact_pattern(pattern).to_owned())
        .collect()
}

/// `matchesAnyExactPattern`: literal comparison against the relative or
/// absolute posix path (and the parent variants for `SKILL.md`); the file
/// name alone never matches. `patterns` carry normalized entries.
fn matches_any_exact_pattern(
    file_path: &Path,
    patterns: &[String],
    base_dir: &Path,
) -> bool {
    let rel = relative_posix(base_dir, file_path);
    let name = file_path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let full = posix(file_path);
    let is_skill_file = name == "SKILL.md";
    let parent = is_skill_file
        .then(|| file_path.parent().map(Path::to_path_buf))
        .flatten();
    patterns.iter().any(|normalized| {
        if *normalized == rel || *normalized == full {
            return true;
        }
        let Some(parent) = &parent else {
            return false;
        };
        *normalized == relative_posix(base_dir, parent) || *normalized == posix(parent)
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

/// The `!`/`+`/`-` override entries of one auto-discovery resolution,
/// compiled once and tested against every collected file
/// (`isEnabledByOverrides`).
pub(crate) struct Overrides {
    excludes: Vec<CompiledGlob>,
    force_includes: Vec<String>,
    force_excludes: Vec<String>,
}

impl Overrides {
    /// Compile the override entries of a settings list; non-override
    /// entries never participate.
    pub(crate) fn compile(entries: &[String]) -> Self {
        let overrides = entries
            .iter()
            .filter(|entry| is_override_pattern(entry));
        let mut exclude_patterns = Vec::new();
        let mut force_include_patterns = Vec::new();
        let mut force_exclude_patterns = Vec::new();
        for entry in overrides {
            if let Some(rest) = entry.strip_prefix('!') {
                exclude_patterns.push(rest.to_owned());
            } else if let Some(rest) = entry.strip_prefix('+') {
                force_include_patterns.push(rest.to_owned());
            } else if let Some(rest) = entry.strip_prefix('-') {
                force_exclude_patterns.push(rest.to_owned());
            }
        }
        Self {
            excludes: compile_globs(&exclude_patterns),
            force_includes: normalize_exact_patterns(&force_include_patterns),
            force_excludes: normalize_exact_patterns(&force_exclude_patterns),
        }
    }

    /// `isEnabledByOverrides`: exclusions win, `+` force-includes override
    /// them, `-` force-excludes win overall.
    pub(crate) fn is_enabled(&self, file_path: &Path, base_dir: &Path) -> bool {
        let excluded = matches_any_pattern(file_path, &self.excludes, base_dir);
        let force_included = matches_any_exact_pattern(file_path, &self.force_includes, base_dir);
        let force_excluded = matches_any_exact_pattern(file_path, &self.force_excludes, base_dir);
        (!excluded || force_included) && !force_excluded
    }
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
    let includes = compile_globs(&includes);
    let excludes = compile_globs(&excludes);
    let force_includes = normalize_exact_patterns(&force_includes);
    let force_excludes = normalize_exact_patterns(&force_excludes);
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
