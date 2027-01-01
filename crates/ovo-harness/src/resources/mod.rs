// Ported from earendil-works/pi packages/coding-agent/src/core/package-manager.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/resource-loader.ts (MIT).
//! Resource loading: frontmatter, prompt templates, skills, and context
//! files.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use ovo_config::paths::{resolve, resource_path_key};
use ovo_config::settings::string_array_entries;

pub(crate) mod collect;
pub mod context;
pub mod expand;
pub mod frontmatter;
pub(crate) mod patterns;
pub mod skills;
pub mod slash;
pub mod source_info;
pub mod templates;

use context::ContextFile;
use skills::Skill;
use templates::PromptTemplate;

/// Every resource file read is capped at 4 MiB.
///
/// A larger file is a read error handled like upstream's read error for
/// that kind (stricter than upstream, which has no bound — design.md
/// "Security and robustness").
pub const MAX_RESOURCE_BYTES: u64 = 4 * 1024 * 1024;

/// A resource file read as lossy UTF-8 (Node replaces invalid sequences),
/// capped at [`MAX_RESOURCE_BYTES`].
///
/// Symlinks are followed (`std::fs::metadata`); a non-regular file — a
/// directory, FIFO, or device, however reached — is the error `not a
/// regular file`, stricter than upstream, which would block on a FIFO or
/// exhaust memory on a growing file or character device. The size cap is
/// enforced while reading, not from the metadata length, so a file that
/// grows past the limit mid-read still errors with `file exceeds the
/// 4 MiB resource limit`.
pub(crate) fn read_resource(path: &Path) -> Result<String, String> {
    use std::io::Read as _;
    let metadata = std::fs::metadata(path).map_err(|error| error.to_string())?;
    if !metadata.is_file() {
        return Err(String::from("not a regular file"));
    }
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .map_err(|error| error.to_string())?
        .take(MAX_RESOURCE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_RESOURCE_BYTES {
        return Err(format!(
            "file exceeds the {} MiB resource limit",
            MAX_RESOURCE_BYTES / (1024 * 1024)
        ));
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// The colliding resource kind, upstream's `resourceType` string values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResourceType {
    /// `"skill"`.
    Skill,
    /// `"prompt"`.
    Prompt,
}

impl ResourceType {
    /// Upstream's `resourceType` string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Skill => "skill",
            Self::Prompt => "prompt",
        }
    }
}

/// The collision record of a name already taken by an earlier source.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Collision {
    /// Which resource kind collided.
    pub resource_type: ResourceType,
    /// The colliding name.
    pub name: String,
    /// The path that keeps the name.
    pub winner_path: PathBuf,
    /// The path that loses it.
    pub loser_path: PathBuf,
}

/// A resource loading diagnostic.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ResourceDiagnostic {
    /// `warning` or `collision`, upstream's `type` field.
    pub kind: ResourceDiagnosticKind,
    /// The message text.
    pub message: String,
    /// The path the diagnostic belongs to.
    pub path: PathBuf,
    /// Collision details when `kind` is `Collision`.
    pub collision: Option<Collision>,
}

/// Upstream's diagnostic `type` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceDiagnosticKind {
    /// A non-fatal problem.
    Warning,
    /// A name collision; the earlier source wins.
    Collision,
}

impl ResourceDiagnostic {
    /// A warning diagnostic.
    #[must_use]
    pub const fn warning(message: String, path: PathBuf) -> Self {
        Self {
            kind: ResourceDiagnosticKind::Warning,
            message,
            path,
            collision: None,
        }
    }
}

impl ResourceDiagnosticKind {
    /// Upstream's `type` string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Warning => "warning",
            Self::Collision => "collision",
        }
    }
}

/// Everything the resource orchestration needs (resource-loader.ts's
/// reload inputs plus the settings entries the package manager reads).
///
/// Project-scope inputs are dropped when `trusted` is false, stricter
/// than upstream for context files and equal to it everywhere else (the
/// upstream settings manager hides project settings untrusted).
#[expect(
    clippy::struct_excessive_bools,
    reason = "the shape mirrors upstream's CLI flags one to one"
)]
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ResourceOptions {
    /// The working directory.
    pub cwd: PathBuf,
    /// The agent directory.
    pub agent_dir: PathBuf,
    /// The home directory for `~` expansion.
    pub home: PathBuf,
    /// Whether the project is trusted.
    pub trusted: bool,
    /// Global settings `skills` entries.
    pub global_skills: Vec<String>,
    /// Project settings `skills` entries.
    pub project_skills: Vec<String>,
    /// Global settings `prompts` entries.
    pub global_prompts: Vec<String>,
    /// Project settings `prompts` entries.
    pub project_prompts: Vec<String>,
    /// `--no-context-files`.
    pub no_context_files: bool,
    /// `--system-prompt`; `None` discovers, `Some("")` disables.
    pub system_prompt: Option<String>,
    /// `--append-system-prompt` values; empty discovers.
    pub append_system_prompt: Vec<String>,
    /// `--skill` paths.
    pub skill_paths: Vec<String>,
    /// `--no-skills` keeps only the explicit paths.
    pub no_skills: bool,
    /// `--prompt-template` paths.
    pub prompt_template_paths: Vec<String>,
    /// `--no-prompt-templates` keeps only the explicit paths.
    pub no_prompt_templates: bool,
}

impl ResourceOptions {
    /// Options with discovery enabled and no settings entries or CLI input.
    #[must_use]
    pub fn new(cwd: &Path, agent_dir: &Path, home: &Path, trusted: bool) -> Self {
        Self {
            cwd: cwd.to_path_buf(),
            agent_dir: agent_dir.to_path_buf(),
            home: home.to_path_buf(),
            trusted,
            global_skills: Vec::new(),
            project_skills: Vec::new(),
            global_prompts: Vec::new(),
            project_prompts: Vec::new(),
            no_context_files: false,
            system_prompt: None,
            append_system_prompt: Vec::new(),
            skill_paths: Vec::new(),
            no_skills: false,
            prompt_template_paths: Vec::new(),
            no_prompt_templates: false,
        }
    }

    fn apply_settings(&mut self, settings: &ovo_config::SettingsManager) {
        self.global_skills = string_array_entries(settings.global_settings(), "skills");
        self.project_skills = string_array_entries(settings.project_settings(), "skills");
        self.global_prompts = string_array_entries(settings.global_settings(), "prompts");
        self.project_prompts = string_array_entries(settings.project_settings(), "prompts");
    }
}

/// The orchestration result.
#[derive(Debug, Default, Clone)]
#[non_exhaustive]
pub struct Resources {
    /// Context files, agent directory first then ancestors root to cwd.
    pub context_files: Vec<ContextFile>,
    /// The custom system prompt when one replaces the preamble.
    pub custom_prompt: Option<String>,
    /// The append-system-prompt pieces joined with `\n\n`.
    pub append_system_prompt: String,
    /// Loaded skills in precedence order.
    pub skills: Vec<Skill>,
    /// Skill loading diagnostics.
    pub skill_diagnostics: Vec<ResourceDiagnostic>,
    /// Immutable catalog in precedence order, shared across in-flight
    /// expansions. A reload publishes a new catalog.
    pub templates: Arc<[PromptTemplate]>,
    /// Prompt template loading diagnostics.
    pub prompt_diagnostics: Vec<ResourceDiagnostic>,
    /// Warning texts (the CLI prints them as `Warning: …`).
    pub warnings: Vec<String>,
}

/// The single owner of a session's loadable resources.
///
/// `load` mirrors upstream's `createAgentSession({ resourceLoader })`
/// shape: the loader retains the construction inputs, refreshes their
/// settings-derived entries on every reload, and keeps the loaded resource
/// set behind one authority. `fixed` is the embedded/test form whose
/// resource set never changes.
#[derive(Debug)]
pub struct ResourceLoader {
    options: Option<ResourceOptions>,
    extension_skill_paths: Vec<String>,
    extension_prompt_paths: Vec<String>,
    base_resources: Option<Resources>,
    resources: Resources,
}

impl ResourceLoader {
    /// Load resources from filesystem-backed options and the current
    /// settings entries.
    #[must_use]
    pub fn load(mut options: ResourceOptions, settings: &ovo_config::SettingsManager) -> Self {
        options.apply_settings(settings);
        let resources = load_resources(&options);
        Self {
            options: Some(options),
            extension_skill_paths: Vec::new(),
            extension_prompt_paths: Vec::new(),
            base_resources: None,
            resources,
        }
    }

    /// Use an already assembled resource set without a reloadable origin.
    #[must_use]
    pub const fn fixed(resources: Resources) -> Self {
        Self {
            options: None,
            extension_skill_paths: Vec::new(),
            extension_prompt_paths: Vec::new(),
            base_resources: None,
            resources,
        }
    }

    /// Re-apply the settings entries and load again when this loader has
    /// filesystem-backed options; clears extension-contributed paths so the
    /// next `resources_discover` pass repopulates them cleanly.
    pub fn reload(&mut self, settings: &ovo_config::SettingsManager) {
        self.extension_skill_paths.clear();
        self.extension_prompt_paths.clear();
        if let Some(options) = &mut self.options {
            options.apply_settings(settings);
            self.resources = load_resources(options);
        } else if let Some(base) = &self.base_resources {
            self.resources = base.clone();
        }
    }

    /// Replace extension-discovered skill and prompt paths without mutating
    /// base CLI [`ResourceOptions`] or duplicating entries on fixed loaders.
    pub fn apply_extension_paths(&mut self, skill_paths: &[String], prompt_paths: &[String]) {
        self.extension_skill_paths = dedupe_paths(skill_paths);
        self.extension_prompt_paths = dedupe_paths(prompt_paths);
        if let Some(options) = &self.options {
            let mut merged = options.clone();
            extend_unique(&mut merged.skill_paths, &self.extension_skill_paths);
            extend_unique(
                &mut merged.prompt_template_paths,
                &self.extension_prompt_paths,
            );
            self.resources = load_resources(&merged);
            return;
        }
        let mut resources = self
            .base_resources
            .get_or_insert_with(|| self.resources.clone())
            .clone();
        if !self.extension_skill_paths.is_empty() || !self.extension_prompt_paths.is_empty() {
            let mut options =
                ResourceOptions::new(Path::new("."), Path::new("."), Path::new("."), true);
            options.no_context_files = true;
            options.no_skills = true;
            options.no_prompt_templates = true;
            options.skill_paths.clone_from(&self.extension_skill_paths);
            options
                .prompt_template_paths
                .clone_from(&self.extension_prompt_paths);
            let extra = load_resources(&options);
            resources.skills.extend(extra.skills);
            resources.skill_diagnostics.extend(extra.skill_diagnostics);
            let mut templates = resources.templates.to_vec();
            templates.extend(extra.templates.iter().cloned());
            resources.templates = templates.into();
            resources
                .prompt_diagnostics
                .extend(extra.prompt_diagnostics);
            resources.warnings.extend(extra.warnings);
        }
        self.resources = resources;
    }

    /// The currently loaded resources.
    #[must_use]
    pub const fn resources(&self) -> &Resources {
        &self.resources
    }
}

fn dedupe_paths(paths: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    extend_unique(&mut out, paths);
    out
}

fn extend_unique(target: &mut Vec<String>, extra: &[String]) {
    for path in extra {
        if !target.contains(path) {
            target.push(path.clone());
        }
    }
}

impl Default for ResourceLoader {
    fn default() -> Self {
        Self::fixed(Resources::default())
    }
}

struct Weighted {
    path: PathBuf,
    enabled: bool,
    rank: u8,
    meta: ResourceMeta,
}

struct WeightedPaths {
    entries: Vec<Weighted>,
    seen: std::collections::HashSet<PathBuf>,
}

impl WeightedPaths {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            seen: std::collections::HashSet::new(),
        }
    }

    /// `addResource`: first insertion of a path string wins.
    fn add(&mut self, path: PathBuf, enabled: bool, rank: u8, meta: ResourceMeta) {
        if self.seen.insert(path.clone()) {
            self.entries.push(Weighted {
                path,
                enabled,
                rank,
                meta,
            });
        }
    }

    /// `toResolvedPaths`: stable precedence sort and realpath dedupe.
    /// Disabled entries stay in the result: the resource loader records
    /// their metadata before filtering the enabled paths, so an explicit
    /// addition of the same file inherits the settings-entry provenance.
    fn finish(self) -> Vec<Weighted> {
        let mut entries = self.entries;
        entries.sort_by_key(|entry| entry.rank);
        let mut seen_keys = std::collections::HashSet::new();
        let mut out = Vec::new();
        for entry in entries {
            if seen_keys.insert(resource_path_key(&entry.path)) {
                out.push(entry);
            }
        }
        out
    }
}

/// The provenance metadata the resolution attaches to one resource file,
/// before the loader-level fallback applies (the `PathMetadata` record
/// of package-manager.ts, reduced to the file-backed shapes ovo loads).
#[derive(Clone)]
pub(crate) struct ResourceMeta {
    pub(crate) source: &'static str,
    pub(crate) scope: source_info::SourceScope,
    pub(crate) base_dir: Option<PathBuf>,
}

const RANK_PROJECT_LOCAL: u8 = 0;
const RANK_PROJECT_AUTO: u8 = 1;
const RANK_USER_LOCAL: u8 = 2;
const RANK_USER_AUTO: u8 = 3;

/// `resolveLocalEntries`: plain entries resolve and collect; pattern
/// entries only enable or disable what the plain ones found.
fn resolve_local_entries(
    entries: &[String],
    base_dir: &Path,
    home: &Path,
    skills: bool,
    rank: u8,
    scope: source_info::SourceScope,
    target: &mut WeightedPaths,
) {
    if entries.is_empty() {
        return;
    }
    let (plain, patterns) = patterns::split_patterns(entries);
    let resolved_plain: Vec<PathBuf> = plain
        .iter()
        .map(|entry| resolve(entry.trim(), base_dir, home))
        .collect();
    let all_files = collect::collect_files_from_paths(&resolved_plain, skills);
    let enabled = patterns::apply_patterns(&all_files, &patterns, base_dir);
    for file in all_files {
        target.add(
            file.clone(),
            enabled.contains(&file),
            rank,
            ResourceMeta {
                source: "local",
                scope,
                base_dir: None,
            },
        );
    }
}

/// The ancestor `.agents/skills` directories of a trusted project,
/// excluding the user's own `~/.agents/skills` (upstream compares with
/// `pathsEqual` against the same canonical form).
fn project_agents_skill_dirs(cwd: &Path, home: &Path) -> Vec<PathBuf> {
    let user_agents = home.join(".agents").join("skills");
    let user_key = resource_path_key(&user_agents);
    collect::collect_ancestor_agents_skill_dirs(cwd)
        .into_iter()
        .filter(|dir| resource_path_key(dir) != user_key)
        .collect()
}

/// The settings-and-discovery resolution of one resource kind: project
/// entries, then user entries, then auto-discovered directories, merged
/// into precedence order with realpath dedupe (package-manager.ts
/// `resolve`/`addAutoDiscoveredResources` limited to skills or prompts).
fn resolve_kind(
    options: &ResourceOptions,
    skills: bool,
    project_entries: &[String],
    global_entries: &[String],
) -> Vec<Weighted> {
    let cwd = &options.cwd;
    let project_base = cwd.join(ovo_config::CONFIG_DIR_NAME);
    let global_base = options.agent_dir.clone();
    let mut target = WeightedPaths::new();
    if options.trusted {
        resolve_local_entries(
            project_entries,
            &project_base,
            &options.home,
            skills,
            RANK_PROJECT_LOCAL,
            source_info::SourceScope::Project,
            &mut target,
        );
    }
    resolve_local_entries(
        global_entries,
        &global_base,
        &options.home,
        skills,
        RANK_USER_LOCAL,
        source_info::SourceScope::User,
        &mut target,
    );
    // Auto-discovery. The override matching uses the whole settings entry
    // list of the owning scope, not only the pattern entries; the override
    // globs compile once per batch rather than once per collected file.
    let mut add_auto = |collected: Vec<PathBuf>,
                        rank: u8,
                        scope: source_info::SourceScope,
                        overrides: &[String],
                        base: &Path| {
        if collected.is_empty() {
            return;
        }
        let overrides = patterns::Overrides::compile(overrides);
        for path in collected {
            let enabled = overrides.is_enabled(&path, base);
            target.add(
                path,
                enabled,
                rank,
                ResourceMeta {
                    source: "auto",
                    scope,
                    base_dir: Some(base.to_path_buf()),
                },
            );
        }
    };
    if skills {
        if options.trusted {
            add_auto(
                collect::collect_skill_entries(
                    &project_base.join("skills"),
                    collect::SkillMode::Pi,
                ),
                RANK_PROJECT_AUTO,
                source_info::SourceScope::Project,
                project_entries,
                &project_base,
            );
            for agents_dir in project_agents_skill_dirs(cwd, &options.home) {
                let base = agents_dir
                    .parent()
                    .map_or_else(|| agents_dir.clone(), Path::to_path_buf);
                add_auto(
                    collect::collect_skill_entries(&agents_dir, collect::SkillMode::Agents),
                    RANK_PROJECT_AUTO,
                    source_info::SourceScope::Project,
                    project_entries,
                    &base,
                );
            }
        }
        add_auto(
            collect::collect_skill_entries(&global_base.join("skills"), collect::SkillMode::Pi),
            RANK_USER_AUTO,
            source_info::SourceScope::User,
            global_entries,
            &global_base,
        );
        let user_agents = options.home.join(".agents").join("skills");
        let user_agents_base = options.home.join(".agents");
        add_auto(
            collect::collect_skill_entries(&user_agents, collect::SkillMode::Agents),
            RANK_USER_AUTO,
            source_info::SourceScope::User,
            global_entries,
            &user_agents_base,
        );
    } else {
        if options.trusted {
            add_auto(
                collect::collect_auto_prompt_entries(&project_base.join("prompts")),
                RANK_PROJECT_AUTO,
                source_info::SourceScope::Project,
                project_entries,
                &project_base,
            );
        }
        add_auto(
            collect::collect_auto_prompt_entries(&global_base.join("prompts")),
            RANK_USER_AUTO,
            source_info::SourceScope::User,
            global_entries,
            &global_base,
        );
    }
    target.finish()
}

/// `mapSkillPath`: an auto-discovered directory holding a `SKILL.md`
/// resolves to that file. Everything else passes through unchanged.
fn map_skill_path(path: PathBuf) -> PathBuf {
    let is_dir = std::fs::metadata(&path).is_ok_and(|meta| meta.is_dir());
    if !is_dir {
        return path;
    }
    let skill_file = path.join("SKILL.md");
    if skill_file.try_exists().unwrap_or(false) {
        skill_file
    } else {
        path
    }
}

/// `mergePaths`: first occurrence by realpath key wins; CLI inputs trim
/// and resolve against the working directory.
fn merge_resources(
    primary: Vec<PathBuf>,
    additional: &[String],
    cwd: &Path,
    home: &Path,
) -> Vec<PathBuf> {
    let mut merged = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let additional = additional
        .iter()
        .map(|entry| resolve(entry.trim(), cwd, home));
    for path in primary.into_iter().chain(additional) {
        if seen.insert(resource_path_key(&path)) {
            merged.push(path);
        }
    }
    merged
}

/// `updateSkillsFromPaths`/`updatePromptsFromPaths` metadata precedence,
/// reduced: the resolution metadata of an exact file path overrides the
/// loader-level provenance (package-manager.ts `metadataByPath` wins over
/// the loader's own record; the `getDefaultSourceInfoForPath` fallback is
/// the loader-level record ovo already assigns).
fn override_source_info(info: &mut source_info::SourceInfo, meta: &ResourceMeta) {
    info.source = String::from(meta.source);
    info.scope = meta.scope;
    info.base_dir = meta
        .base_dir
        .as_ref()
        .map(|dir| dir.to_string_lossy().into_owned());
}

/// `metadataByPath`: one shared list across both resource kinds — every
/// resolved skill, then every resolved prompt, disabled entries included,
/// then the `SKILL.md` target an enabled skill directory maps to when that
/// exact path has no metadata yet. The first entry of a path string wins;
/// upstream keys its map by the path itself, so entries compare as paths
/// here, never by realpath key.
fn shared_resolution_metadata(
    skills: &[Weighted],
    prompts: &[Weighted],
) -> Vec<(PathBuf, ResourceMeta)> {
    let mut metadata = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for entry in skills.iter().chain(prompts) {
        if seen.insert(entry.path.clone()) {
            metadata.push((entry.path.clone(), entry.meta.clone()));
        }
    }
    for entry in skills.iter().filter(|entry| entry.enabled) {
        let mapped = map_skill_path(entry.path.clone());
        if mapped != entry.path && seen.insert(mapped.clone()) {
            metadata.push((mapped, entry.meta.clone()));
        }
    }
    metadata
}

/// `findSourceInfoForPath`'s metadata half: exact path first, then the
/// first resolved resource path containing the loaded file.
fn find_metadata<'a>(
    path: &Path,
    metadata: &'a [(PathBuf, ResourceMeta)],
) -> Option<&'a ResourceMeta> {
    if let Some((_, meta)) = metadata.iter().find(|(known, _)| known == path) {
        return Some(meta);
    }
    metadata
        .iter()
        .find(|(known, _)| path.starts_with(known))
        .map(|(_, meta)| meta)
}

/// `resolvePromptInput`: an existing path yields its BOM-stripped
/// content; a read error warns and keeps the literal; anything else is
/// the literal itself. Empty input means none.
fn resolve_prompt_input(
    input: &str,
    description: &str,
    warnings: &mut Vec<String>,
) -> Option<String> {
    if input.is_empty() {
        return None;
    }
    // Upstream probes and reads the raw input: a relative path resolves
    // against the process cwd, not the session cwd.
    let path = Path::new(input);
    if path.try_exists().unwrap_or(false) {
        return match read_resource(path) {
            Ok(content) => Some(frontmatter::strip_bom(&content).to_owned()),
            Err(error) => {
                warnings.push(format!(
                    "Could not read {description} file {input}: {error}"
                ));
                Some(input.to_owned())
            }
        };
    }
    Some(input.to_owned())
}

fn discover_prompt_file(options: &ResourceOptions, name: &str) -> Option<PathBuf> {
    let project = options.cwd.join(ovo_config::CONFIG_DIR_NAME).join(name);
    if options.trusted && project.try_exists().unwrap_or(false) {
        return Some(project);
    }
    let global = options.agent_dir.join(name);
    if global.try_exists().unwrap_or(false) {
        return Some(global);
    }
    None
}

/// `dedupePrompts`: the first occurrence of a name survives; later
/// duplicates report a collision after every load diagnostic. The winner
/// is always the first pushed template of the name, so a name map of the
/// winners' paths answers the collision instead of rescanning the output.
fn dedupe_prompts(
    load: templates::TemplatesLoad,
) -> (Vec<PromptTemplate>, Vec<ResourceDiagnostic>) {
    let mut winners = std::collections::HashMap::new();
    let mut templates_out: Vec<PromptTemplate> = Vec::new();
    let mut diagnostics = load.diagnostics;
    for template in load.templates {
        match winners.entry(template.name.clone()) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(template.file_path.clone());
                templates_out.push(template);
            }
            std::collections::hash_map::Entry::Occupied(slot) => {
                // The losing template is dropped here; its file path moves
                // into the collision record after the clone the diagnostic
                // itself needs.
                diagnostics.push(ResourceDiagnostic {
                    kind: ResourceDiagnosticKind::Collision,
                    message: format!("name \"/{}\" collision", template.name),
                    path: template.file_path.clone(),
                    collision: Some(Collision {
                        resource_type: ResourceType::Prompt,
                        name: template.name.clone(),
                        winner_path: slot.get().clone(),
                        loser_path: template.file_path,
                    }),
                });
            }
        }
    }
    (templates_out, diagnostics)
}

/// The skills half of the orchestration: resolution, `--skill` merge,
/// loading, and the resolution-metadata override of the provenance
/// records.
fn load_skills_resolved(
    options: &ResourceOptions,
    enabled: Vec<PathBuf>,
    metadata: &[(PathBuf, ResourceMeta)],
) -> skills::SkillsLoad {
    let entries = merge_resources(enabled, &options.skill_paths, &options.cwd, &options.home);
    let mut load = if options.no_skills && entries.is_empty() {
        skills::SkillsLoad::default()
    } else {
        skills::load_skills(&skills::LoadSkillsOptions::new(
            &options.cwd,
            &options.agent_dir,
            &entries
                .iter()
                .map(|path| path.to_string_lossy().into_owned())
                .collect::<Vec<_>>(),
            false,
            &options.home,
        ))
    };
    for skill in &mut load.skills {
        if let Some(meta) = find_metadata(&skill.file_path, metadata) {
            override_source_info(&mut skill.source_info, meta);
        }
    }
    load
}

/// The prompt-template half of the orchestration, mirroring
/// [`load_skills_resolved`].
fn load_prompts_resolved(
    options: &ResourceOptions,
    enabled: Vec<PathBuf>,
    metadata: &[(PathBuf, ResourceMeta)],
) -> templates::TemplatesLoad {
    let entries = merge_resources(
        enabled,
        &options.prompt_template_paths,
        &options.cwd,
        &options.home,
    );
    let mut load = if options.no_prompt_templates && entries.is_empty() {
        templates::TemplatesLoad::default()
    } else {
        templates::load_prompt_templates(&templates::LoadTemplatesOptions::new(
            &options.cwd,
            &options.agent_dir,
            &entries
                .iter()
                .map(|path| path.to_string_lossy().into_owned())
                .collect::<Vec<_>>(),
            false,
            &options.home,
        ))
    };
    for template in &mut load.templates {
        if let Some(meta) = find_metadata(&template.file_path, metadata) {
            override_source_info(&mut template.source_info, meta);
        }
    }
    load
}

/// `DefaultResourceLoader.reload` limited to context files, system
/// prompts, skills, and prompt templates.
#[must_use]
pub fn load_resources(options: &ResourceOptions) -> Resources {
    let mut warnings = Vec::new();
    let context_files = if options.no_context_files {
        Vec::new()
    } else {
        let (files, context_warnings) =
            context::load_project_context_files(&options.cwd, &options.agent_dir, options.trusted);
        warnings.extend(context_warnings);
        files
    };
    let system_source = options.system_prompt.clone().map_or_else(
        || {
            discover_prompt_file(options, "SYSTEM.md")
                .map(|path| path.to_string_lossy().into_owned())
        },
        Some,
    );
    let custom_prompt = system_source
        .and_then(|source| resolve_prompt_input(&source, "system prompt", &mut warnings));
    let append_sources: Vec<String> = if options.append_system_prompt.is_empty() {
        discover_prompt_file(options, "APPEND_SYSTEM.md")
            .map_or_else(Vec::new, |path| vec![path.to_string_lossy().into_owned()])
    } else {
        options.append_system_prompt.clone()
    };
    let append_parts: Vec<String> = append_sources
        .iter()
        .filter_map(|source| resolve_prompt_input(source, "append system prompt", &mut warnings))
        .collect();
    let append_system_prompt = append_parts.join("\n\n");

    // `DefaultResourceLoader.reload`: resolution always runs, whatever the
    // discovery flags say — they only empty the enabled list of their kind.
    let skills_resolved = resolve_kind(
        options,
        true,
        &options.project_skills,
        &options.global_skills,
    );
    let prompts_resolved = resolve_kind(
        options,
        false,
        &options.project_prompts,
        &options.global_prompts,
    );
    let metadata = shared_resolution_metadata(&skills_resolved, &prompts_resolved);
    let enabled_skills = if options.no_skills {
        Vec::new()
    } else {
        skills_resolved
            .into_iter()
            .filter(|entry| entry.enabled)
            .map(|entry| map_skill_path(entry.path))
            .collect()
    };
    let enabled_prompts = if options.no_prompt_templates {
        Vec::new()
    } else {
        prompts_resolved
            .into_iter()
            .filter(|entry| entry.enabled)
            .map(|entry| entry.path)
            .collect()
    };

    let skills_load = load_skills_resolved(options, enabled_skills, &metadata);

    let prompts_load = load_prompts_resolved(options, enabled_prompts, &metadata);
    let (templates_out, prompt_diagnostics) = dedupe_prompts(prompts_load);

    Resources {
        context_files,
        custom_prompt,
        append_system_prompt,
        skills: skills_load.skills,
        skill_diagnostics: skills_load.diagnostics,
        templates: templates_out.into(),
        prompt_diagnostics,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sparse file of `size` zero bytes.
    fn sparse(path: &Path, size: u64) {
        let file = std::fs::File::create(path).expect("create");
        file.set_len(size).expect("set_len");
    }

    #[test]
    fn read_resource_errors_on_oversize_and_non_regular_files() {
        let root = tempfile::tempdir().expect("tempdir");
        let big = root.path().join("big.md");
        sparse(&big, MAX_RESOURCE_BYTES + 1);
        assert_eq!(
            read_resource(&big),
            Err(String::from("file exceeds the 4 MiB resource limit"))
        );
        let at_limit = root.path().join("limit.md");
        sparse(&at_limit, MAX_RESOURCE_BYTES);
        assert!(read_resource(&at_limit).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn read_resource_errors_on_a_fifo_symlink_without_blocking() {
        let root = tempfile::tempdir().expect("tempdir");
        let fifo = root.path().join("fifo");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("mkfifo");
        assert!(status.success());
        let link = root.path().join("link.md");
        std::os::unix::fs::symlink(&fifo, &link).expect("symlink");
        // A blocking open of the fifo would hang the test binary; the
        // non-regular check must error first.
        assert_eq!(
            read_resource(&link),
            Err(String::from("not a regular file"))
        );
    }

    #[test]
    fn prompt_name_collision_keeps_the_first_template() {
        // `dedupePrompts` at the orchestration boundary: the first loaded
        // template of a name survives, the later one reports a collision
        // naming both paths, and unrelated templates load either side.
        let root = tempfile::tempdir().expect("tempdir");
        for (path, body) in [
            ("agent/prompts/aaa.md", "A body"),
            ("agent/prompts/dup.md", "User body"),
            ("work/.ovo/prompts/dup.md", "Project body"),
            ("work/.ovo/prompts/zzz.md", "Z body"),
        ] {
            let target = root.path().join(path);
            std::fs::create_dir_all(target.parent().expect("parent")).expect("mkdir");
            std::fs::write(&target, body).expect("write");
        }
        let options = ResourceOptions::new(
            &root.path().join("work"),
            &root.path().join("agent"),
            root.path(),
            true,
        );
        let resources = load_resources(&options);
        let names: Vec<&str> = resources
            .templates
            .iter()
            .map(|template| template.name.as_str())
            .collect();
        assert_eq!(names, ["dup", "zzz", "aaa"]);
        assert_eq!(
            resources
                .templates
                .first()
                .map(|template| template.content.as_str()),
            Some("Project body")
        );
        assert_eq!(resources.prompt_diagnostics.len(), 1);
        let collision = resources
            .prompt_diagnostics
            .first()
            .and_then(|diagnostic| diagnostic.collision.as_ref())
            .expect("collision record");
        assert_eq!(collision.name, "dup");
        assert!(
            collision.winner_path.ends_with("work/.ovo/prompts/dup.md"),
            "{}",
            collision.winner_path.display()
        );
        assert!(
            collision.loser_path.ends_with("agent/prompts/dup.md"),
            "{}",
            collision.loser_path.display()
        );
    }

    #[test]
    fn prompt_input_resolves_relative_paths_against_the_process_cwd() {
        // Upstream `resolvePromptInput` probes the raw input; a relative
        // path resolves against the process cwd (the crate root under
        // `cargo test`), never the loader's session cwd.
        let mut warnings = Vec::new();
        let read = resolve_prompt_input("Cargo.toml", "system prompt", &mut warnings);
        let manifest = std::fs::read_to_string("Cargo.toml").expect("manifest");
        assert_eq!(read.as_deref(), Some(manifest.as_str()));
        assert_eq!(warnings, Vec::<String>::new());
    }

    #[test]
    fn prompt_input_reads_absolute_paths_and_keeps_missing_literals() {
        let root = tempfile::tempdir().expect("tempdir");
        let file = root.path().join("SYSTEM.md");
        std::fs::write(&file, "custom prompt").expect("write");
        let mut warnings = Vec::new();
        let input = file.to_string_lossy().into_owned();
        let read = resolve_prompt_input(&input, "system prompt", &mut warnings);
        assert_eq!(read.as_deref(), Some("custom prompt"));

        let missing = "definitely-not-a-resource-path-9f3b.md";
        assert!(!Path::new(missing).exists());
        let missing_read = resolve_prompt_input(missing, "system prompt", &mut warnings);
        assert_eq!(missing_read.as_deref(), Some(missing));
        assert_eq!(warnings, Vec::<String>::new());
    }
}
