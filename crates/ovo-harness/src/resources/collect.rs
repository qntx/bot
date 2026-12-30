// Ported from earendil-works/pi packages/coding-agent/src/core/package-manager.ts (MIT).
//! Resource file collection (package-manager.ts `collectSkillEntries`,
//! `collectFiles`, `collectAutoPromptEntries`, `collectResourceFiles`).
//!
//! This is the package manager's own walk — distinct from the skill
//! loader's walk in skills.rs: collection produces the explicit paths the
//! loader then loads. Entries iterate in `readdirSync` order upstream;
//! ovo sorts by file name (the same stated deviation as the loader).

use std::path::{Path, PathBuf};

use ovo_config::paths::resource_path_key;

use crate::resources::skills::{add_ignore_rules, entry_kind, ignores, pathdiff};

/// The skill collection mode: `pi` directories take root `.md` files and
/// stop at `SKILL.md` roots; `agents` directories take `.md` files below
/// the root instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SkillMode {
    /// `.pi`/`.ovo`-style directories.
    Pi,
    /// `.agents`-style directories.
    Agents,
}

fn sorted_entries(dir: &Path) -> Vec<std::fs::DirEntry> {
    let mut entries: Vec<std::fs::DirEntry> = match std::fs::read_dir(dir) {
        Ok(entries) => entries.flatten().collect(),
        Err(_) => return Vec::new(),
    };
    entries.sort_by_key(std::fs::DirEntry::file_name);
    entries
}

/// `collectSkillEntries`: a readable `SKILL.md` file makes the directory a
/// skill root; otherwise `.md` files per the mode and recursion into
/// visible non-`node_modules` subdirectories, all ignore-file aware.
pub(crate) fn collect_skill_entries(dir: &Path, mode: SkillMode) -> Vec<PathBuf> {
    let mut patterns = Vec::new();
    let mut visited = std::collections::HashSet::new();
    collect_skill_entries_inner(dir, mode, &mut patterns, dir, &mut visited)
}

fn collect_skill_entries_inner(
    dir: &Path,
    mode: SkillMode,
    patterns: &mut Vec<String>,
    root: &Path,
    visited: &mut std::collections::HashSet<String>,
) -> Vec<PathBuf> {
    let mut entries = Vec::new();
    if !dir.try_exists().unwrap_or(false) {
        return entries;
    }
    if !visited.insert(resource_path_key(dir)) {
        return entries;
    }
    add_ignore_rules(patterns, dir, root);
    let dir_entries = sorted_entries(dir);
    for entry in &dir_entries {
        if entry.file_name() != "SKILL.md" {
            continue;
        }
        let full_path = entry.path();
        let Some((_, is_file)) = entry_kind(entry) else {
            continue;
        };
        let rel_path = pathdiff(&full_path, root);
        if is_file && !ignores(patterns, root, &rel_path) {
            entries.push(full_path);
            return entries;
        }
    }
    for entry in &dir_entries {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with('.') || name == "node_modules" {
            continue;
        }
        let full_path = entry.path();
        let Some((is_dir, is_file)) = entry_kind(entry) else {
            continue;
        };
        let rel_path = pathdiff(&full_path, root);
        let include_markdown = is_file
            && name.ends_with(".md")
            && !ignores(patterns, root, &rel_path)
            && ((mode == SkillMode::Pi && dir == root)
                || (mode == SkillMode::Agents && dir != root));
        if include_markdown {
            entries.push(full_path);
            continue;
        }
        if !is_dir {
            continue;
        }
        if ignores(patterns, root, &format!("{rel_path}/")) {
            continue;
        }
        entries.extend(collect_skill_entries_inner(
            &full_path, mode, patterns, root, visited,
        ));
    }
    entries
}

/// `collectFiles` for prompts: a recursive walk collecting `.md` files,
/// ignore-file aware, skipping dot entries and `node_modules`.
pub(crate) fn collect_markdown_files(dir: &Path) -> Vec<PathBuf> {
    let mut patterns = Vec::new();
    let mut visited = std::collections::HashSet::new();
    collect_markdown_files_inner(dir, &mut patterns, dir, &mut visited)
}

fn collect_markdown_files_inner(
    dir: &Path,
    patterns: &mut Vec<String>,
    root: &Path,
    visited: &mut std::collections::HashSet<String>,
) -> Vec<PathBuf> {
    let mut files = Vec::new();
    if !dir.try_exists().unwrap_or(false) {
        return files;
    }
    if !visited.insert(resource_path_key(dir)) {
        return files;
    }
    add_ignore_rules(patterns, dir, root);
    for entry in sorted_entries(dir) {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with('.') || name == "node_modules" {
            continue;
        }
        let full_path = entry.path();
        let Some((is_dir, is_file)) = entry_kind(&entry) else {
            continue;
        };
        let rel_path = pathdiff(&full_path, root);
        if is_dir {
            if ignores(patterns, root, &format!("{rel_path}/")) {
                continue;
            }
            files.extend(collect_markdown_files_inner(
                &full_path, patterns, root, visited,
            ));
        } else if is_file && name.ends_with(".md") && !ignores(patterns, root, &rel_path) {
            files.push(full_path);
        }
    }
    files
}

/// `collectAutoPromptEntries`: the auto-discovered prompts directory scans
/// non-recursively for `.md` files.
pub(crate) fn collect_auto_prompt_entries(dir: &Path) -> Vec<PathBuf> {
    let mut entries = Vec::new();
    if !dir.try_exists().unwrap_or(false) {
        return entries;
    }
    let mut patterns = Vec::new();
    add_ignore_rules(&mut patterns, dir, dir);
    for entry in sorted_entries(dir) {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with('.') || name == "node_modules" {
            continue;
        }
        let full_path = entry.path();
        let Some((_, is_file)) = entry_kind(&entry) else {
            continue;
        };
        let rel_path = pathdiff(&full_path, dir);
        if is_file && name.ends_with(".md") && !ignores(&patterns, dir, &rel_path) {
            entries.push(full_path);
        }
    }
    entries
}

/// `collectFilesFromPaths`: existing files pass through; directories
/// expand through the resource type's collection.
pub(crate) fn collect_files_from_paths(paths: &[PathBuf], skills: bool) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for path in paths {
        if !path.try_exists().unwrap_or(false) {
            continue;
        }
        let Ok(metadata) = std::fs::metadata(path) else {
            continue;
        };
        if metadata.is_file() {
            files.push(path.clone());
        } else if metadata.is_dir() {
            if skills {
                files.extend(collect_skill_entries(path, SkillMode::Pi));
            } else {
                files.extend(collect_markdown_files(path));
            }
        }
    }
    files
}

/// `findGitRepoRoot`: the nearest ancestor containing `.git`, or none.
pub(crate) fn find_git_repo_root(start_dir: &Path) -> Option<PathBuf> {
    let mut dir = start_dir.to_path_buf();
    loop {
        if dir.join(".git").try_exists().unwrap_or(false) {
            return Some(dir);
        }
        let parent = dir.parent()?.to_path_buf();
        if parent == dir {
            return None;
        }
        dir = parent;
    }
}

/// `collectAncestorAgentsSkillDirs`: every ancestor's `.agents/skills`
/// from the working directory up to the git root (inclusive), or to the
/// filesystem root without a git repository.
pub(crate) fn collect_ancestor_agents_skill_dirs(start_dir: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let git_root = find_git_repo_root(start_dir);
    let mut dir = start_dir.to_path_buf();
    loop {
        dirs.push(dir.join(".agents").join("skills"));
        if git_root.as_ref() == Some(&dir) {
            break;
        }
        let Some(parent) = dir.parent().map(Path::to_path_buf) else {
            break;
        };
        if parent == dir {
            break;
        }
        dir = parent;
    }
    dirs
}
