// Ported from earendil-works/pi packages/coding-agent/src/core/skills.ts (MIT).
//! `core/skills.ts` — skill records, spec validation, and the system-prompt
//! rendering. Discovery and loading land with the filesystem step.

use std::path::PathBuf;

use ovo_ai::text::{js_len, js_trim};

use super::source_info::{SourceInfo, SourceScope};

/// Max name length per the Agent Skills spec.
pub const MAX_NAME_LENGTH: usize = 64;

/// Max description length per the Agent Skills spec.
pub const MAX_DESCRIPTION_LENGTH: usize = 1024;

/// A skill: a `SKILL.md` file's frontmatter reads plus its location.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Skill {
    /// Frontmatter `name`, validated per the spec.
    pub name: String,
    /// Frontmatter `description`; required non-empty.
    pub description: String,
    /// The markdown file the skill loads from.
    pub file_path: PathBuf,
    /// The skill root directory; relative paths resolve against it.
    pub base_dir: PathBuf,
    /// Hidden from the model: invocable only via `/skill:name` commands.
    pub disable_model_invocation: bool,
    /// Provenance of the skill file (`createSkillSourceInfo`, skills.ts
    /// L136-L165): `local`/top-level with the scope of the walk that
    /// loaded it and the skill root as the base directory.
    pub source_info: SourceInfo,
}

impl Skill {
    /// A skill record, as the loader reads it from a `SKILL.md` file.
    #[must_use]
    pub const fn new(
        name: String,
        description: String,
        file_path: PathBuf,
        base_dir: PathBuf,
        disable_model_invocation: bool,
        source_info: SourceInfo,
    ) -> Self {
        Self {
            name,
            description,
            file_path,
            base_dir,
            disable_model_invocation,
            source_info,
        }
    }
}

/// `validateName` per the Agent Skills spec: the validation error messages
/// (empty when valid). Lengths count UTF-16 code units like upstream's
/// `string.length`.
#[must_use]
pub fn validate_name(name: &str) -> Vec<String> {
    let mut errors = Vec::new();
    if js_len(name) > MAX_NAME_LENGTH {
        errors.push(format!(
            "name exceeds {MAX_NAME_LENGTH} characters ({})",
            js_len(name)
        ));
    }
    // The spec's `^[a-z0-9-]+$` as a byte scan: every pattern character is
    // ASCII, so the two are equivalent on UTF-8 input.
    let valid_characters = !name.is_empty()
        && name
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-');
    if !valid_characters {
        errors.push(String::from(
            "name contains invalid characters (must be lowercase a-z, 0-9, hyphens only)",
        ));
    }
    if name.starts_with('-') || name.ends_with('-') {
        errors.push(String::from("name must not start or end with a hyphen"));
    }
    if name.contains("--") {
        errors.push(String::from("name must not contain consecutive hyphens"));
    }
    errors
}

/// `validateDescription` per the Agent Skills spec.
#[must_use]
pub fn validate_description(description: &str) -> Vec<String> {
    if js_trim(description).is_empty() {
        return vec![String::from("description is required")];
    }
    if js_len(description) > MAX_DESCRIPTION_LENGTH {
        return vec![format!(
            "description exceeds {MAX_DESCRIPTION_LENGTH} characters ({})",
            js_len(description)
        )];
    }
    Vec::new()
}

/// The tool that loads skill files; `Indirect` names none, for a reader
/// reachable only through another tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkillReadTool {
    /// The `read` tool.
    Read,
    /// The `bash` tool.
    Bash,
    /// No direct reader; the hint names no tool.
    Indirect,
}

fn escape_xml(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

/// `formatSkillsForPrompt`: the XML rendering per the Agent Skills standard.
///
/// Byte-for-byte including the leading blank lines upstream's caller trims
/// away. Skills with `disable_model_invocation` are excluded; none visible
/// renders as an empty string.
#[must_use]
pub fn format_skills_for_prompt(skills: &[Skill], read_tool: SkillReadTool) -> String {
    let visible: Vec<&Skill> = skills
        .iter()
        .filter(|skill| !skill.disable_model_invocation)
        .collect();
    if visible.is_empty() {
        return String::new();
    }
    let hint = match read_tool {
        SkillReadTool::Read => {
            "Use the read tool to load a skill's file when the task matches its description."
        }
        SkillReadTool::Bash => {
            "Use bash to load a skill's file when the task matches its description."
        }
        SkillReadTool::Indirect => "Load a skill's file when the task matches its description.",
    };
    let mut lines = vec![
        "\n\nThe following skills provide specialized instructions for specific tasks.".to_owned(),
        hint.to_owned(),
        "Resolve relative paths against the skill's directory (parent of SKILL.md). Use absolute paths in tool calls.".to_owned(),
        String::new(),
        "<available_skills>".to_owned(),
    ];
    for skill in visible {
        lines.push("  <skill>".to_owned());
        lines.push(format!("    <name>{}</name>", escape_xml(&skill.name)));
        lines.push(format!(
            "    <description>{}</description>",
            escape_xml(&skill.description)
        ));
        lines.push(format!(
            "    <location>{}</location>",
            escape_xml(&skill.file_path.to_string_lossy())
        ));
        lines.push("  </skill>".to_owned());
    }
    lines.push("</available_skills>".to_owned());
    lines.join("\n")
}

use std::collections::{HashMap, HashSet};
use std::path::Path;

use ovo_config::paths::{resolve, resource_path_key};

use crate::resources::{Collision, ResourceDiagnostic, ResourceDiagnosticKind, read_resource};

/// Inputs to skill loading.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LoadSkillsOptions<'a> {
    /// Working directory; project skills live under its `.ovo/skills`.
    pub cwd: &'a Path,
    /// Agent directory; user skills live under its `skills`.
    pub agent_dir: &'a Path,
    /// Explicit skill paths, trimmed and resolved against `cwd`.
    pub skill_paths: &'a [String],
    /// Whether the user and project default locations load.
    pub include_defaults: bool,
    /// Home directory for `~` expansion of the explicit paths.
    pub home: &'a Path,
}

impl<'a> LoadSkillsOptions<'a> {
    /// Loading options; explicit paths resolve against `cwd` with `home`
    /// for `~` expansion.
    #[must_use]
    pub const fn new(
        cwd: &'a Path,
        agent_dir: &'a Path,
        skill_paths: &'a [String],
        include_defaults: bool,
        home: &'a Path,
    ) -> Self {
        Self {
            cwd,
            agent_dir,
            skill_paths,
            include_defaults,
            home,
        }
    }
}

/// The loaded skills and the diagnostics, collisions last like upstream.
#[derive(Debug, Default)]
#[non_exhaustive]
pub struct SkillsLoad {
    /// Skills in insertion order, collisions and realpath duplicates dropped.
    pub skills: Vec<Skill>,
    /// Warnings in encounter order, then collision diagnostics.
    pub diagnostics: Vec<ResourceDiagnostic>,
}

const IGNORE_FILE_NAMES: [&str; 3] = [".gitignore", ".ignore", ".fdignore"];

/// upstream `prefixIgnorePattern`: comment and empty lines dropped, `!`
/// negation and leading `/` handled, everything prefixed by the ignore
/// file's directory relative to the walk root.
pub(crate) fn prefix_ignore_pattern(line: &str, prefix: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with('#') && !trimmed.starts_with("\\#") {
        return None;
    }
    let mut negated = false;
    let mut pattern = line;
    if let Some(rest) = pattern.strip_prefix('!') {
        negated = true;
        pattern = rest;
    } else if let Some(rest) = pattern.strip_prefix("\\!") {
        pattern = rest;
    }
    if let Some(rest) = pattern.strip_prefix('/') {
        pattern = rest;
    }
    let prefixed = if prefix.is_empty() {
        pattern.to_owned()
    } else {
        format!("{prefix}{pattern}")
    };
    Some(if negated {
        format!("!{prefixed}")
    } else {
        prefixed
    })
}

/// `relative` as a posix path, `""` for the root itself. The walks never
/// escape the root, so no `..` handling is needed.
pub(crate) fn pathdiff(path: &Path, root: &Path) -> String {
    path.strip_prefix(root).map_or_else(
        |_| String::new(),
        |rest| {
            rest.to_string_lossy()
                .replace('\\', "/")
                .trim_start_matches('/')
                .to_owned()
        },
    )
}

/// The accumulating ignore patterns of one walk, upstream's mutable
/// `ignore()` matcher: every ignore file encountered anywhere in the walk
/// appends its prefixed patterns, and later queries test them all.
///
/// A fresh stack per walk root is what keeps one source's rules out of
/// another source's walk (upstream constructs the matcher inside each
/// `loadSkillsFromDir` call). The compiled `Gitignore` is cached between
/// queries and rebuilt only when the pattern list has grown since the last
/// query — appending is the only mutation, so the length identifies the
/// exact pattern list — instead of compiling once per file entry.
/// `compiled` is always the matcher for the first `compiled_len` patterns,
/// `None` when that list is empty or failed to build.
pub(crate) struct IgnoreStack {
    root: PathBuf,
    patterns: Vec<String>,
    compiled_len: usize,
    compiled: Option<ignore::gitignore::Gitignore>,
}

impl IgnoreStack {
    /// An empty stack over one walk root.
    pub(crate) fn new(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            patterns: Vec::new(),
            compiled_len: 0,
            compiled: None,
        }
    }

    /// One directory's ignore files appended, capped at
    /// [`MAX_RESOURCE_BYTES`] like every resource read.
    pub(crate) fn add_dir(&mut self, dir: &Path) {
        let relative_dir = pathdiff(dir, &self.root);
        let prefix = if relative_dir.is_empty() {
            String::new()
        } else {
            format!("{relative_dir}/")
        };
        for filename in IGNORE_FILE_NAMES {
            let ignore_path = dir.join(filename);
            let Ok(content) = read_resource(&ignore_path) else {
                continue;
            };
            let prefixed = content
                .split('\n')
                .filter_map(|line| prefix_ignore_pattern(line.trim_suffix('\r'), &prefix));
            self.patterns.extend(prefixed);
        }
    }

    /// Whether `rel_path` (root-relative, `/`-suffixed for directories) is
    /// ignored by the accumulated patterns. A failed build or an empty
    /// list ignores nothing.
    pub(crate) fn ignores(&mut self, rel_path: &str) -> bool {
        if self.compiled_len != self.patterns.len() {
            let mut builder = ignore::gitignore::GitignoreBuilder::new(&self.root);
            for pattern in &self.patterns {
                builder.add_line(None, pattern).ok();
            }
            self.compiled = builder.build().ok();
            self.compiled_len = self.patterns.len();
        }
        let Some(matcher) = &self.compiled else {
            return false;
        };
        let is_dir = rel_path.ends_with('/');
        let path = Path::new(rel_path.trim_end_matches('/'));
        matcher
            .matched_path_or_any_parents(path, is_dir)
            .is_ignore()
    }
}

struct SkillFile {
    skill: Option<Skill>,
    diagnostics: Vec<ResourceDiagnostic>,
}

/// `loadSkillFromFile`: frontmatter reads, validation warnings in upstream
/// order, the parent-directory name fallback, and the drop rules for
/// missing descriptions and non-declared markdown.
fn load_skill_file(file_path: &Path, scope: SourceScope) -> SkillFile {
    let mut diagnostics = Vec::new();
    let is_declared = file_path.file_name().is_some_and(|name| name == "SKILL.md");
    let raw = match read_resource(file_path) {
        Ok(raw) => raw,
        Err(message) => {
            diagnostics.push(ResourceDiagnostic::warning(
                message,
                file_path.to_path_buf(),
            ));
            return SkillFile {
                skill: None,
                diagnostics,
            };
        }
    };
    let parsed = match crate::resources::frontmatter::parse_frontmatter(&raw) {
        Ok(parsed) => parsed,
        Err(error) => {
            if is_declared {
                diagnostics.push(ResourceDiagnostic::warning(
                    error.to_string(),
                    file_path.to_path_buf(),
                ));
            }
            return SkillFile {
                skill: None,
                diagnostics,
            };
        }
    };
    let description = parsed.string("description").unwrap_or_default();
    let has_description = parsed
        .string("description")
        .is_some_and(|text| !js_trim(text).is_empty());
    if !is_declared && !has_description {
        return SkillFile {
            skill: None,
            diagnostics,
        };
    }
    for error in validate_description(description) {
        diagnostics.push(ResourceDiagnostic::warning(error, file_path.to_path_buf()));
    }
    let name = parsed
        .string("name")
        .filter(|name| !name.is_empty())
        .map_or_else(
            || {
                file_path
                    .parent()
                    .and_then(|dir| dir.file_name())
                    .map_or_else(String::new, |name| name.to_string_lossy().into_owned())
            },
            str::to_owned,
        );
    for error in validate_name(&name) {
        diagnostics.push(ResourceDiagnostic::warning(error, file_path.to_path_buf()));
    }
    if !has_description {
        return SkillFile {
            skill: None,
            diagnostics,
        };
    }
    let base_dir = file_path
        .parent()
        .map_or_else(|| file_path.to_path_buf(), Path::to_path_buf);
    let source_info = SourceInfo::local(file_path, scope, Some(&base_dir));
    SkillFile {
        skill: Some(Skill::new(
            name,
            description.to_owned(),
            file_path.to_path_buf(),
            base_dir,
            parsed.is_true("disable-model-invocation"),
            source_info,
        )),
        diagnostics,
    }
}

struct WalkState {
    ignores: IgnoreStack,
    visited: HashSet<String>,
}

impl WalkState {
    fn new(root: &Path) -> Self {
        Self {
            ignores: IgnoreStack::new(root),
            visited: HashSet::new(),
        }
    }
}

/// The directory's entries sorted by file name, empty when the directory
/// cannot be read (the stated deviation from upstream's `readdirSync`
/// order, shared by every resource walk).
pub(crate) fn sorted_entries(dir: &Path) -> Vec<std::fs::DirEntry> {
    let mut entries: Vec<std::fs::DirEntry> = match std::fs::read_dir(dir) {
        Ok(entries) => entries.flatten().collect(),
        Err(_) => return Vec::new(),
    };
    entries.sort_by_key(std::fs::DirEntry::file_name);
    entries
}

pub(crate) fn entry_kind(entry: &std::fs::DirEntry) -> Option<(bool, bool)> {
    let file_type = entry.file_type().ok()?;
    if file_type.is_symlink() {
        let metadata = std::fs::metadata(entry.path()).ok()?;
        Some((metadata.is_dir(), metadata.is_file()))
    } else {
        Some((file_type.is_dir(), file_type.is_file()))
    }
}

/// `loadSkillsFromDirInternal`: a `SKILL.md` in the directory makes it a
/// skill root and stops the walk; otherwise direct `.md` files load only
/// at the top level and subdirectories recurse. Entries iterate sorted by
/// file name (stated deviation: upstream uses `readdirSync` order); each
/// canonical directory is entered once per walk, so a symlink cycle
/// terminates (stricter than upstream, which recurses until the OS errors).
fn load_skills_from_dir_internal(
    dir: &Path,
    include_root_files: bool,
    root: &Path,
    state: &mut WalkState,
    scope: SourceScope,
) -> SkillsLoad {
    let mut result = SkillsLoad::default();
    if !dir.try_exists().unwrap_or(false) {
        return result;
    }
    let canonical = resource_path_key(dir);
    if !state.visited.insert(canonical) {
        return result;
    }
    state.ignores.add_dir(dir);
    let entries = sorted_entries(dir);
    for entry in &entries {
        if entry.file_name() != "SKILL.md" {
            continue;
        }
        let full_path = entry.path();
        let Some((_, is_file)) = entry_kind(entry) else {
            continue;
        };
        let rel_path = pathdiff(&full_path, root);
        if !is_file || state.ignores.ignores(&rel_path) {
            continue;
        }
        let loaded = load_skill_file(&full_path, scope);
        if let Some(skill) = loaded.skill {
            result.skills.push(skill);
        }
        result.diagnostics.extend(loaded.diagnostics);
        return result;
    }
    for entry in &entries {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with('.') || name == "node_modules" {
            continue;
        }
        let full_path = entry.path();
        let Some((is_directory, is_file)) = entry_kind(entry) else {
            continue;
        };
        let mut rel_path = pathdiff(&full_path, root);
        if is_directory {
            rel_path.push('/');
        }
        if state.ignores.ignores(&rel_path) {
            continue;
        }
        if is_directory {
            let nested = load_skills_from_dir_internal(&full_path, false, root, state, scope);
            result.skills.extend(nested.skills);
            result.diagnostics.extend(nested.diagnostics);
            continue;
        }
        if !is_file || !include_root_files || !name.ends_with(".md") {
            continue;
        }
        let loaded = load_skill_file(&full_path, scope);
        if let Some(skill) = loaded.skill {
            result.skills.push(skill);
        }
        result.diagnostics.extend(loaded.diagnostics);
    }
    result
}

/// The merge state of `loadSkills`: insertion-ordered skills, realpath
/// dedupe keys, warnings in encounter order, collisions aside.
#[derive(Default)]
struct SkillCollection {
    skills: Vec<Skill>,
    winners: HashMap<String, PathBuf>,
    real_paths: HashSet<String>,
    warnings: Vec<ResourceDiagnostic>,
    collisions: Vec<ResourceDiagnostic>,
}

impl SkillCollection {
    fn add(&mut self, result: SkillsLoad) {
        self.warnings.extend(result.diagnostics);
        for skill in result.skills {
            let key = resource_path_key(&skill.file_path);
            if self.real_paths.contains(&key) {
                continue;
            }
            match self.winners.entry(skill.name.clone()) {
                std::collections::hash_map::Entry::Occupied(slot) => {
                    self.collisions.push(ResourceDiagnostic {
                        kind: ResourceDiagnosticKind::Collision,
                        message: format!("name \"{}\" collision", skill.name),
                        path: skill.file_path.clone(),
                        collision: Some(Collision {
                            resource_type: crate::resources::ResourceType::Skill,
                            name: skill.name.clone(),
                            winner_path: slot.get().clone(),
                            loser_path: skill.file_path,
                        }),
                    });
                }
                std::collections::hash_map::Entry::Vacant(slot) => {
                    slot.insert(skill.file_path.clone());
                    self.real_paths.insert(key);
                    self.skills.push(skill);
                }
            }
        }
    }
}

/// `loadSkills`: default locations first, then explicit paths; collisions
/// lose to the earlier source and report after every warning.
#[must_use]
pub fn load_skills(options: &LoadSkillsOptions<'_>) -> SkillsLoad {
    let resolved_cwd = resolve(&options.cwd.to_string_lossy(), options.cwd, options.home);
    let resolved_agent = resolve(
        &options.agent_dir.to_string_lossy(),
        options.cwd,
        options.home,
    );
    let mut collected = SkillCollection::default();
    if options.include_defaults {
        // Each default location walks with its own ignore state (upstream
        // constructs the matcher inside `loadSkillsFromDir`): user ignore
        // rules must not filter the project tree. Cross-root file
        // deduplication stays with `SkillCollection.real_paths`.
        let user_dir = resolved_agent.join("skills");
        let mut user_state = WalkState::new(&user_dir);
        let user = load_skills_from_dir_internal(
            &user_dir,
            true,
            &user_dir,
            &mut user_state,
            SourceScope::User,
        );
        collected.add(user);
        let project_dir = resolved_cwd
            .join(ovo_config::CONFIG_DIR_NAME)
            .join("skills");
        let mut project_state = WalkState::new(&project_dir);
        let project = load_skills_from_dir_internal(
            &project_dir,
            true,
            &project_dir,
            &mut project_state,
            SourceScope::Project,
        );
        collected.add(project);
    }
    for raw_path in options.skill_paths {
        let resolved = resolve(raw_path.trim(), &resolved_cwd, options.home);
        if !resolved.try_exists().unwrap_or(false) {
            collected.warnings.push(ResourceDiagnostic::warning(
                "skill path does not exist".to_owned(),
                resolved,
            ));
            continue;
        }
        let Ok(metadata) = std::fs::metadata(&resolved) else {
            collected.warnings.push(ResourceDiagnostic::warning(
                "failed to read skill path".to_owned(),
                resolved,
            ));
            continue;
        };
        if metadata.is_dir() {
            let mut state = WalkState::new(&resolved);
            let result = load_skills_from_dir_internal(
                &resolved,
                true,
                &resolved,
                &mut state,
                SourceScope::Temporary,
            );
            collected.add(result);
        } else if metadata.is_file() && resolved.to_string_lossy().ends_with(".md") {
            let loaded = load_skill_file(&resolved, SourceScope::Temporary);
            if let Some(skill) = loaded.skill {
                collected.add(SkillsLoad {
                    skills: vec![skill],
                    diagnostics: loaded.diagnostics,
                });
            } else {
                collected.warnings.extend(loaded.diagnostics);
            }
        } else {
            collected.warnings.push(ResourceDiagnostic::warning(
                "skill path is not a markdown file".to_owned(),
                resolved,
            ));
        }
    }
    collected.warnings.append(&mut collected.collisions);
    SkillsLoad {
        skills: collected.skills,
        diagnostics: collected.warnings,
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::indexing_slicing, reason = "unit tests use fixed trees")]
    use std::os::unix::fs::PermissionsExt;

    use proptest::prelude::*;

    use super::*;
    use crate::resources::MAX_RESOURCE_BYTES;

    fn write_tree(root: &Path, files: &[(&str, &[u8])]) {
        for (path, content) in files {
            let target = root.join(path);
            std::fs::create_dir_all(target.parent().expect("parent")).expect("mkdir");
            std::fs::write(&target, content).expect("write");
        }
        for dir in ["agent", "work"] {
            std::fs::create_dir_all(root.join(dir)).ok();
        }
    }

    fn load(root: &Path) -> SkillsLoad {
        let cwd = root.join("work");
        let agent = root.join("agent");
        load_skills(&LoadSkillsOptions::new(&cwd, &agent, &[], true, root))
    }

    #[test]
    fn oversize_skill_file_is_a_warning_and_not_loaded() {
        let root = tempfile::tempdir().expect("tempdir");
        let big = vec![b'x'; usize::try_from(MAX_RESOURCE_BYTES + 1).expect("small")];
        write_tree(
            root.path(),
            &[("agent/skills/big/SKILL.md", big.as_slice())],
        );
        let loaded = load(root.path());
        assert!(loaded.skills.is_empty());
        assert_eq!(loaded.diagnostics.len(), 1);
        assert!(
            loaded.diagnostics[0]
                .message
                .contains("exceeds the 4 MiB resource limit"),
            "{}",
            loaded.diagnostics[0].message
        );
    }

    #[test]
    fn oversize_ignore_file_is_skipped_without_hiding_files() {
        let root = tempfile::tempdir().expect("tempdir");
        write_tree(
            root.path(),
            &[(
                "agent/skills/plain/SKILL.md",
                b"---\nname: plain\ndescription: P.\n---\nB\n",
            )],
        );
        let ignore = root.path().join("agent/skills/.gitignore");
        let file = std::fs::File::create(&ignore).expect("create");
        file.set_len(MAX_RESOURCE_BYTES + 1).expect("set_len");
        let loaded = load(root.path());
        assert_eq!(loaded.skills.len(), 1);
        assert_eq!(loaded.skills[0].name, "plain");
    }

    #[test]
    fn user_gitignore_does_not_filter_project_skills() {
        // Each default location is its own walk rooted at its own skills
        // directory (upstream calls `loadSkillsFromDir` once per source,
        // each with a fresh ignore matcher): a pattern in the user root
        // applies inside the user walk and nowhere else.
        let root = tempfile::tempdir().expect("tempdir");
        write_tree(
            root.path(),
            &[
                ("agent/skills/.gitignore", b"shared/\n"),
                (
                    "agent/skills/shared/SKILL.md",
                    b"---\nname: hiddenuser\ndescription: H.\n---\nB\n",
                ),
                (
                    "agent/skills/kept/SKILL.md",
                    b"---\nname: userkept\ndescription: K.\n---\nB\n",
                ),
                (
                    "work/.ovo/skills/shared/SKILL.md",
                    b"---\nname: projectskill\ndescription: P.\n---\nB\n",
                ),
            ],
        );
        let loaded = load(root.path());
        let names: Vec<&str> = loaded
            .skills
            .iter()
            .map(|skill| skill.name.as_str())
            .collect();
        assert_eq!(names, ["userkept", "projectskill"]);
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 32,
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        #[test]
        fn user_root_ignore_never_filters_project_skill_of_same_name(
            ignore_file in prop_oneof![Just(".gitignore"), Just(".ignore"), Just(".fdignore")],
            dir_name in "[a-z][a-z0-9]{0,12}",
        ) {
            let root = tempfile::tempdir().expect("tempdir");
            let ignore_path = format!("agent/skills/{ignore_file}");
            let ignore_line = format!("{dir_name}/\n");
            let user_skill = format!("agent/skills/{dir_name}/SKILL.md");
            let project_skill = format!("work/.ovo/skills/{dir_name}/SKILL.md");
            let user_body = format!("---\nname: u-{dir_name}\ndescription: U.\n---\nB\n");
            let project_body = format!("---\nname: p-{dir_name}\ndescription: P.\n---\nB\n");
            write_tree(
                root.path(),
                &[
                    (&ignore_path, ignore_line.as_bytes()),
                    (&user_skill, user_body.as_bytes()),
                    (&project_skill, project_body.as_bytes()),
                ],
            );
            let loaded = load(root.path());
            let names: Vec<&str> = loaded.skills.iter().map(|skill| skill.name.as_str()).collect();
            prop_assert_eq!(
                names,
                vec![format!("p-{dir_name}")],
                "user {} must not filter project skill {}",
                ignore_file,
                dir_name
            );
        }
    }

    #[test]
    fn nested_ignore_rules_apply_after_the_walk_descends() {
        // The matcher accumulates as the walk descends (upstream's shared
        // mutable `ignore()`): a nested directory's rules must reach the
        // entries queried after its ignore file was read, two levels deep,
        // and never the entries of sibling trees.
        let root = tempfile::tempdir().expect("tempdir");
        write_tree(
            root.path(),
            &[
                ("agent/skills/parent/.ignore", b"hidden/\n"),
                (
                    "agent/skills/parent/hidden/SKILL.md",
                    b"---\nname: hidden\ndescription: H.\n---\nB\n",
                ),
                ("agent/skills/parent/deep/.gitignore", b"deepsecret/\n"),
                (
                    "agent/skills/parent/deep/deepsecret/SKILL.md",
                    b"---\nname: deepsecret\ndescription: D.\n---\nB\n",
                ),
                (
                    "agent/skills/parent/visible/SKILL.md",
                    b"---\nname: visible\ndescription: V.\n---\nB\n",
                ),
                (
                    "agent/skills/zsibling/hidden/SKILL.md",
                    b"---\nname: sibling\ndescription: S.\n---\nB\n",
                ),
            ],
        );
        let loaded = load(root.path());
        let names: Vec<&str> = loaded
            .skills
            .iter()
            .map(|skill| skill.name.as_str())
            .collect();
        assert_eq!(names, ["visible", "sibling"]);
    }

    #[test]
    fn unreadable_skill_file_is_a_warning_and_does_not_hang() {
        let root = tempfile::tempdir().expect("tempdir");
        write_tree(
            root.path(),
            &[(
                "agent/skills/locked/SKILL.md",
                b"---\nname: locked\ndescription: L.\n---\nB\n",
            )],
        );
        let file = root.path().join("agent/skills/locked/SKILL.md");
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o000)).expect("chmod");
        let loaded = load(root.path());
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644)).expect("chmod");
        assert!(loaded.skills.is_empty());
        assert_eq!(loaded.diagnostics.len(), 1);
        assert_eq!(loaded.diagnostics[0].kind, ResourceDiagnosticKind::Warning);
    }
}
