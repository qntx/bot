// Ported from earendil-works/pi packages/coding-agent/src/core/prompt-templates.ts (MIT).
//! `core/prompt-templates.ts` — prompt-template argument parsing,
//! substitution, and `/name` expansion.

use std::path::PathBuf;
use std::sync::LazyLock;

use ovo_ai::text::is_js_whitespace;
use regex::Regex;

use super::source_info::{SourceInfo, SourceScope, is_under_path};

/// A prompt template: a markdown file's body plus its frontmatter reads.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PromptTemplate {
    /// Basename without the final `.md`.
    pub name: String,
    /// Frontmatter `description`, else the first non-empty line sliced to
    /// 60 UTF-16 units plus `...` when longer.
    pub description: String,
    /// Frontmatter `argument-hint` when a non-empty string.
    pub argument_hint: Option<String>,
    /// The template body; placeholders substitute at expansion.
    pub content: String,
    /// The file the template loaded from.
    pub file_path: PathBuf,
    /// Provenance of the template file (the `getSourceInfo` path analysis
    /// of loadPromptTemplates): `local`/top-level, scope by the prompts
    /// root the path sits under, base directory the owning root or the
    /// file's parent for paths outside both.
    pub source_info: SourceInfo,
}

impl PromptTemplate {
    /// A template record, as the loader reads it from a markdown file.
    #[must_use]
    pub const fn new(
        name: String,
        description: String,
        argument_hint: Option<String>,
        content: String,
        file_path: PathBuf,
        source_info: SourceInfo,
    ) -> Self {
        Self {
            name,
            description,
            argument_hint,
            content,
            file_path,
            source_info,
        }
    }
}

/// `parseCommandArgs`: bash-style quoted argument splitting.
///
/// The upstream loop walks UTF-16 units but every special character is BMP,
/// so a `Vec<char>` walk with the same index arithmetic is equal, quote
/// rewind included.
#[must_use]
pub fn parse_command_args(args_string: &str) -> Vec<String> {
    let chars: Vec<char> = args_string.chars().collect();
    let mut args = Vec::new();
    let mut current = String::new();
    // Tracks whether a token has started, so quoted empty strings are kept.
    let mut has_token = false;
    let mut in_quote: Option<char> = None;
    let mut quote_start = 0usize;
    let mut i = 0usize;
    while let Some(&char) = chars.get(i) {
        if let Some(quote) = in_quote {
            if char == '\\' && chars.get(i + 1) == Some(&quote) {
                current.push(quote);
                i += 1;
            } else if char == quote {
                in_quote = None;
            } else {
                current.push(char);
            }
        } else if (char == '"' || char == '\'') && !has_token {
            // Quotes only open at the start of an argument, so apostrophes
            // inside words stay literal.
            in_quote = Some(char);
            quote_start = i;
            has_token = true;
        } else if is_js_whitespace(char) {
            if has_token {
                args.push(std::mem::take(&mut current));
                has_token = false;
            }
        } else {
            current.push(char);
            has_token = true;
        }
        if in_quote.is_some() && i == chars.len() - 1 {
            // Unclosed quote: keep the quote character as text and parse
            // the rest normally. The quote at `quote_start` is the open
            // quote itself.
            current = in_quote.take().unwrap_or_default().to_string();
            i = quote_start;
        }
        i += 1;
    }
    if has_token {
        args.push(current);
    }
    args
}

/// `parseInt` of a digit string, saturating: a digit string that overflows
/// `usize` is `usize::MAX`, so the JS `undefined`/empty-slice outcome is
/// kept.
fn parse_index(digits: &str) -> usize {
    digits.parse::<usize>().unwrap_or(usize::MAX)
}

static PLACEHOLDERS: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(r"\$\{([0-9]+|ARGUMENTS|@):-([^}]*)\}|\$\{@:([0-9]+)(?::([0-9]+))?\}|\$(ARGUMENTS|@|[0-9]+)")
        .ok()
});

/// `substituteArgs`: `$1`/`$@`/`$ARGUMENTS`, `${N:-default}`,
/// `${@:N[:L]}`; single pass, no recursive substitution.
#[must_use]
pub fn substitute_args(content: &str, args: &[String]) -> String {
    let all_args = args.join(" ");
    let Some(placeholders) = PLACEHOLDERS.as_ref() else {
        return content.to_owned();
    };
    placeholders
        .replace_all(content, |captures: &regex::Captures<'_>| {
            if let Some(target) = captures.get(1) {
                let default_value = captures.get(2).map_or("", |m| m.as_str());
                let value = if target.as_str() == "@" || target.as_str() == "ARGUMENTS" {
                    Some(all_args.as_str())
                } else {
                    // `$0` reads index −1 — absent, like JS `args[-1]`.
                    parse_index(target.as_str())
                        .checked_sub(1)
                        .and_then(|index| args.get(index))
                        .map(String::as_str)
                };
                // Empty is falsy in JS: the default applies to missing AND
                // empty values.
                return value
                    .filter(|value| !value.is_empty())
                    .unwrap_or(default_value)
                    .to_owned();
            }
            if let Some(start_digits) = captures.get(3) {
                // Bash convention: args start at 1, and 0 reads as 1.
                let start = parse_index(start_digits.as_str()).saturating_sub(1);
                if let Some(length_digits) = captures.get(4) {
                    let length = parse_index(length_digits.as_str());
                    let end = start.saturating_add(length).min(args.len());
                    return args
                        .get(start..end)
                        .map_or_else(String::new, |slice| slice.join(" "));
                }
                return args
                    .get(start.min(args.len())..)
                    .map_or_else(String::new, |slice| slice.join(" "));
            }
            let simple = captures.get(5).map_or("", |m| m.as_str());
            if simple == "ARGUMENTS" || simple == "@" {
                return all_args.clone();
            }
            parse_index(simple)
                .checked_sub(1)
                .and_then(|index| args.get(index))
                .cloned()
                .unwrap_or_default()
        })
        .into_owned()
}

/// `expandPromptTemplate`: `/name args` expands through the first template
/// named `name`; anything else passes through unchanged. The upstream
/// regex `/^\/([^\s]+)(?:\s+([\s\S]*))?$/` uses the JS whitespace set.
#[must_use]
pub fn expand_prompt_template(text: &str, templates: &[PromptTemplate]) -> String {
    let Some(rest) = text.strip_prefix('/') else {
        return text.to_owned();
    };
    let name_len = rest.chars().take_while(|c| !is_js_whitespace(*c)).count();
    if name_len == 0 {
        return text.to_owned();
    }
    let name: String = rest.chars().take(name_len).collect();
    let Some(after_name) = rest.get(name.len()..) else {
        return text.to_owned();
    };
    let args_string = after_name.trim_start_matches(is_js_whitespace);
    let Some(template) = templates.iter().find(|template| template.name == name) else {
        return text.to_owned();
    };
    let args = parse_command_args(args_string);
    substitute_args(&template.content, &args)
}

use std::path::Path;

use ovo_ai::text::{js_len, js_slice, js_trim};
use ovo_config::paths::resolve;

use crate::resources::frontmatter::parse_frontmatter;
use crate::resources::{ResourceDiagnostic, read_resource};

/// Inputs to prompt-template loading.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LoadTemplatesOptions<'a> {
    /// Working directory; project templates live under its `.ovo/prompts`.
    pub cwd: &'a Path,
    /// Agent directory; user templates live under its `prompts`.
    pub agent_dir: &'a Path,
    /// Explicit template paths, trimmed and resolved against `cwd`.
    pub prompt_paths: &'a [String],
    /// Whether the user and project default locations load.
    pub include_defaults: bool,
    /// Home directory for `~` expansion of the explicit paths.
    pub home: &'a Path,
}

impl<'a> LoadTemplatesOptions<'a> {
    /// Loading options; explicit paths resolve against `cwd` with `home`
    /// for `~` expansion.
    #[must_use]
    pub const fn new(
        cwd: &'a Path,
        agent_dir: &'a Path,
        prompt_paths: &'a [String],
        include_defaults: bool,
        home: &'a Path,
    ) -> Self {
        Self {
            cwd,
            agent_dir,
            prompt_paths,
            include_defaults,
            home,
        }
    }
}

/// The loaded templates and the diagnostics.
#[derive(Debug, Default)]
#[non_exhaustive]
pub struct TemplatesLoad {
    /// Templates in load order; duplicate names are kept like upstream.
    pub templates: Vec<PromptTemplate>,
    /// Warnings in encounter order.
    pub diagnostics: Vec<ResourceDiagnostic>,
}

struct TemplateFile {
    template: Option<PromptTemplate>,
    diagnostics: Vec<ResourceDiagnostic>,
}

/// `loadTemplateFromFile`: the name is the basename minus the final `.md`;
/// the description is the frontmatter string when non-empty, else the
/// first non-empty body line sliced to 60 UTF-16 units plus `...`.
fn load_template_file(file_path: &Path, roots: &TemplateRoots<'_>) -> TemplateFile {
    let mut diagnostics = Vec::new();
    let raw = match read_resource(file_path) {
        Ok(raw) => raw,
        Err(message) => {
            diagnostics.push(ResourceDiagnostic::warning(
                message,
                file_path.to_path_buf(),
            ));
            return TemplateFile {
                template: None,
                diagnostics,
            };
        }
    };
    let parsed = match parse_frontmatter(&raw) {
        Ok(parsed) => parsed,
        Err(error) => {
            diagnostics.push(ResourceDiagnostic::warning(
                error.to_string(),
                file_path.to_path_buf(),
            ));
            return TemplateFile {
                template: None,
                diagnostics,
            };
        }
    };
    let file_name = file_path
        .file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
    let name = file_name.trim_suffix(".md").to_owned();
    let frontmatter_description = parsed.string("description").unwrap_or_default();
    let mut description = frontmatter_description.to_owned();
    if description.is_empty()
        && let Some(first_line) = parsed
            .body
            .split('\n')
            .find(|line| !js_trim(line).is_empty())
    {
        js_slice(first_line, 0, 60).clone_into(&mut description);
        if js_len(first_line) > 60 {
            description.push_str("...");
        }
    }
    let argument_hint = parsed
        .string("argument-hint")
        .filter(|hint| !hint.is_empty())
        .map(str::to_owned);
    TemplateFile {
        template: Some(PromptTemplate::new(
            name,
            description,
            argument_hint,
            parsed.body,
            file_path.to_path_buf(),
            template_source_info(file_path, roots),
        )),
        diagnostics,
    }
}

/// The user and project prompts roots the `getSourceInfo` path analysis
/// resolves against (prompt-templates.ts L262-L289).
struct TemplateRoots<'a> {
    global_prompts: &'a Path,
    project_prompts: &'a Path,
}

/// `getSourceInfo` (prompt-templates.ts L268-L289): the prompts-root
/// path analysis — under the user root scope `user` with the root as the
/// base directory, under the project root scope `project` likewise, and
/// everything else scope `temporary` with the file's parent. Upstream's
/// stat-backed `isDirectory()` alternative never fires: only regular
/// files load as templates, so probing the filesystem again would stat
/// what the walk already knows.
fn template_source_info(file_path: &Path, roots: &TemplateRoots<'_>) -> SourceInfo {
    if is_under_path(file_path, roots.global_prompts) {
        return SourceInfo::local(file_path, SourceScope::User, Some(roots.global_prompts));
    }
    if is_under_path(file_path, roots.project_prompts) {
        return SourceInfo::local(file_path, SourceScope::Project, Some(roots.project_prompts));
    }
    let base_dir = file_path
        .parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    SourceInfo::local(file_path, SourceScope::Temporary, Some(&base_dir))
}

/// `loadTemplatesFromDir`: direct `.md` children only, symlinks followed,
/// broken symlinks skipped, entries sorted by file name (stated deviation
/// from upstream's `readdirSync` order).
fn load_templates_from_dir(dir: &Path, roots: &TemplateRoots<'_>) -> TemplatesLoad {
    let mut result = TemplatesLoad::default();
    if !dir.try_exists().unwrap_or(false) {
        return result;
    }
    let mut entries: Vec<std::fs::DirEntry> = match std::fs::read_dir(dir) {
        Ok(entries) => entries.flatten().collect(),
        Err(_) => return result,
    };
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in entries {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        let is_file = if file_type.is_symlink() {
            std::fs::metadata(entry.path()).is_ok_and(|metadata| metadata.is_file())
        } else {
            file_type.is_file()
        };
        let name = entry.file_name();
        if !is_file || !name.to_string_lossy().ends_with(".md") {
            continue;
        }
        let loaded = load_template_file(&entry.path(), roots);
        if let Some(template) = loaded.template {
            result.templates.push(template);
        }
        result.diagnostics.extend(loaded.diagnostics);
    }
    result
}

/// `loadPromptTemplates`: the user and project default directories first,
/// then the explicit paths in order; missing explicit paths skip silently.
#[must_use]
pub fn load_prompt_templates(options: &LoadTemplatesOptions<'_>) -> TemplatesLoad {
    let resolved_cwd = resolve(&options.cwd.to_string_lossy(), options.cwd, options.home);
    let roots = TemplateRoots {
        global_prompts: &options.agent_dir.join("prompts"),
        project_prompts: &resolved_cwd
            .join(ovo_config::CONFIG_DIR_NAME)
            .join("prompts"),
    };
    let mut result = TemplatesLoad::default();
    if options.include_defaults {
        let global = load_templates_from_dir(&options.agent_dir.join("prompts"), &roots);
        result.templates.extend(global.templates);
        result.diagnostics.extend(global.diagnostics);
        let project = load_templates_from_dir(
            &resolved_cwd
                .join(ovo_config::CONFIG_DIR_NAME)
                .join("prompts"),
            &roots,
        );
        result.templates.extend(project.templates);
        result.diagnostics.extend(project.diagnostics);
    }
    for raw_path in options.prompt_paths {
        let resolved = resolve(raw_path.trim(), &resolved_cwd, options.home);
        if !resolved.try_exists().unwrap_or(false) {
            continue;
        }
        let Ok(metadata) = std::fs::metadata(&resolved) else {
            continue;
        };
        if metadata.is_dir() {
            let loaded = load_templates_from_dir(&resolved, &roots);
            result.templates.extend(loaded.templates);
            result.diagnostics.extend(loaded.diagnostics);
        } else if metadata.is_file() && resolved.to_string_lossy().ends_with(".md") {
            let loaded = load_template_file(&resolved, &roots);
            if let Some(template) = loaded.template {
                result.templates.push(template);
            }
            result.diagnostics.extend(loaded.diagnostics);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    #![expect(clippy::indexing_slicing, reason = "unit tests use fixed trees")]
    use super::*;
    use crate::resources::MAX_RESOURCE_BYTES;

    #[test]
    fn oversize_template_file_is_a_warning_and_not_loaded() {
        let root = tempfile::tempdir().expect("tempdir");
        let dir = root.path().join("prompts");
        std::fs::create_dir_all(&dir).expect("mkdir");
        let big = dir.join("big.md");
        let file = std::fs::File::create(&big).expect("create");
        file.set_len(MAX_RESOURCE_BYTES + 1).expect("set_len");
        let cwd = root.path().join("work");
        std::fs::create_dir_all(&cwd).expect("mkdir");
        let loaded = load_prompt_templates(&LoadTemplatesOptions::new(
            &cwd,
            root.path(),
            &[dir.to_string_lossy().into_owned()],
            false,
            root.path(),
        ));
        assert!(loaded.templates.is_empty());
        assert_eq!(loaded.diagnostics.len(), 1);
        assert!(
            loaded.diagnostics[0]
                .message
                .contains("exceeds the 4 MiB resource limit"),
            "{}",
            loaded.diagnostics[0].message
        );
    }
}
