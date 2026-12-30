// Ported from earendil-works/pi packages/coding-agent/src/core/footer-data-provider.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/resource-loader.ts (MIT).
//! Project context files (resource-loader.ts `loadContextFileFromDir`,
//! `findShadowedContextFile`, `loadProjectContextFiles`; the git metadata
//! walk of footer-data-provider.ts `findGitPaths`).

use std::path::{Path, PathBuf};

use ovo_config::paths::{canonicalize, resource_path_key};

use crate::resources::frontmatter::strip_bom;
use crate::resources::read_resource;

/// A loaded context file.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ContextFile {
    /// The file path as discovered (the candidate spelling).
    pub path: PathBuf,
    /// The BOM-stripped content.
    pub content: String,
}

impl ContextFile {
    /// A context file record.
    #[must_use]
    pub const fn new(path: PathBuf, content: String) -> Self {
        Self { path, content }
    }
}

const CANDIDATES: [&str; 5] = [
    "AGENTS.override.md",
    "AGENTS.md",
    "AGENTS.MD",
    "CLAUDE.md",
    "CLAUDE.MD",
];

/// `loadContextFileFromDir`: the first existing regular file among the
/// candidates wins; a read error warns and tries the next candidate.
fn load_context_file_from_dir(dir: &Path) -> (Option<ContextFile>, Vec<String>) {
    let mut warnings = Vec::new();
    for filename in CANDIDATES {
        let file_path = dir.join(filename);
        if !file_path.try_exists().unwrap_or(false) {
            continue;
        }
        match std::fs::metadata(&file_path) {
            Ok(metadata) if metadata.is_file() => {}
            _ => continue,
        }
        match read_resource(&file_path) {
            Ok(content) => {
                return (
                    Some(ContextFile {
                        path: file_path,
                        content: strip_bom(&content).to_owned(),
                    }),
                    warnings,
                );
            }
            Err(error) => {
                warnings.push(format!("Could not read {}: {error}", file_path.display()));
            }
        }
    }
    (None, warnings)
}

/// `findGitPaths`: `.git` as a directory or as a worktree's `gitdir:`
/// file, resolving `commondir` when present.
pub(crate) fn find_git_paths(cwd: &Path) -> Option<(PathBuf, PathBuf)> {
    let mut dir = cwd.to_path_buf();
    loop {
        let git_path = dir.join(".git");
        if git_path.try_exists().unwrap_or(false) {
            return resolve_git_path(&dir, &git_path);
        }
        let parent = dir.parent()?.to_path_buf();
        if parent == dir {
            return None;
        }
        dir = parent;
    }
}

/// One directory's `.git` entry: a plain directory, or a worktree's
/// `gitdir:` file with an optional `commondir` indirection.
fn resolve_git_path(dir: &Path, git_path: &Path) -> Option<(PathBuf, PathBuf)> {
    let metadata = std::fs::metadata(git_path).ok()?;
    if metadata.is_dir() {
        if !git_path.join("HEAD").try_exists().unwrap_or(false) {
            return None;
        }
        return Some((dir.to_path_buf(), git_path.to_path_buf()));
    }
    if !metadata.is_file() {
        return None;
    }
    let content = read_resource(git_path).ok()?;
    let target = content.trim().strip_prefix("gitdir: ")?;
    let git_dir = ovo_config::paths::resolve(target.trim(), dir, Path::new("/"));
    if !git_dir.join("HEAD").try_exists().unwrap_or(false) {
        return None;
    }
    let common = git_dir.join("commondir");
    if common.try_exists().unwrap_or(false) {
        let text = read_resource(&common).ok()?;
        return Some((
            dir.to_path_buf(),
            ovo_config::paths::resolve(text.trim(), &git_dir, Path::new("/")),
        ));
    }
    Some((dir.to_path_buf(), git_dir))
}

/// `findShadowedContextFile`: the main worktree's context file a nested
/// linked worktree's own copy shadows, canonicalized.
fn find_shadowed_context_file(cwd: &Path) -> Option<PathBuf> {
    let (repo_dir, common_git_dir) = find_git_paths(cwd)?;
    let common_git_dir = canonicalize(&common_git_dir);
    let worktree_root = canonicalize(&repo_dir);
    let main_repo_root = common_git_dir.parent()?.to_path_buf();
    if !worktree_root.starts_with(&main_repo_root) || worktree_root == main_repo_root {
        return None;
    }
    if canonicalize(&main_repo_root.join(".git")) != common_git_dir {
        return None;
    }
    let (worktree_file, _) = load_context_file_from_dir(&worktree_root);
    let worktree_file = worktree_file?;
    let name = worktree_file.path.file_name()?;
    Some(main_repo_root.join(name))
}

/// `loadProjectContextFiles`: the agent directory first, then the
/// ancestors ordered root to working directory.
///
/// Deduplicated by realpath and platform casing (`getResourcePathKey`: the
/// agent directory can name an ancestor's file through a symlink or, on
/// Windows, in different casing), skipping the shadowed main-worktree file.
///
/// An untrusted project yields only the agent directory file — stricter
/// than upstream, which reads project files regardless (class
/// `untrusted-context-files`).
#[must_use]
pub fn load_project_context_files(
    cwd: &Path,
    agent_dir: &Path,
    trusted: bool,
) -> (Vec<ContextFile>, Vec<String>) {
    let mut context_files = Vec::new();
    let mut warnings = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let (global, global_warnings) = load_context_file_from_dir(agent_dir);
    warnings.extend(global_warnings);
    if let Some(file) = global {
        seen.insert(resource_path_key(&file.path));
        context_files.push(file);
    }
    if !trusted {
        return (context_files, warnings);
    }
    let shadowed = find_shadowed_context_file(cwd);
    let mut ancestors = Vec::new();
    let mut current = cwd.to_path_buf();
    loop {
        let (context_file, dir_warnings) = load_context_file_from_dir(&current);
        warnings.extend(dir_warnings);
        let is_shadowed = shadowed.as_ref().is_some_and(|shadowed| {
            context_file.as_ref().is_some_and(|file| {
                let name = file.path.file_name().unwrap_or_default();
                resource_path_key(&canonicalize(&current).join(name)) == resource_path_key(shadowed)
            })
        });
        if let Some(file) = context_file
            && !is_shadowed
            && seen.insert(resource_path_key(&file.path))
        {
            ancestors.insert(0, file);
        }
        let Some(parent) = current.parent().map(Path::to_path_buf) else {
            break;
        };
        if parent == current {
            break;
        }
        current = parent;
    }
    context_files.extend(ancestors);
    (context_files, warnings)
}

#[cfg(test)]
mod tests {
    #![expect(clippy::indexing_slicing, reason = "unit tests use fixed trees")]
    use super::*;
    use crate::resources::MAX_RESOURCE_BYTES;

    #[test]
    fn oversize_context_file_warns_and_loads_nothing() {
        let root = tempfile::tempdir().expect("tempdir");
        let agent = root.path().join("agent");
        let work = root.path().join("work");
        std::fs::create_dir_all(&agent).expect("mkdir");
        std::fs::create_dir_all(&work).expect("mkdir");
        let big = work.join("AGENTS.md");
        let file = std::fs::File::create(&big).expect("create");
        file.set_len(MAX_RESOURCE_BYTES + 1).expect("set_len");
        let (files, warnings) = load_project_context_files(&work, &agent, true);
        assert!(files.is_empty());
        // Case-insensitive filesystems match several candidate spellings
        // of the same file, each warning once.
        assert!(
            warnings
                .iter()
                .all(|warning| warning.contains("exceeds the 4 MiB resource limit")),
            "{warnings:?}"
        );
        assert!(warnings[0].contains("exceeds the 4 MiB resource limit"));
    }

    #[test]
    fn oversize_gitdir_file_is_not_a_repository() {
        let root = tempfile::tempdir().expect("tempdir");
        let work = root.path().join("work");
        std::fs::create_dir_all(&work).expect("mkdir");
        let git = work.join(".git");
        let file = std::fs::File::create(&git).expect("create");
        file.set_len(MAX_RESOURCE_BYTES + 1).expect("set_len");
        assert!(find_git_paths(&work).is_none());
    }
}
