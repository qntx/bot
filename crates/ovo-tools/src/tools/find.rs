// Ported from earendil-works/pi packages/coding-agent/src/core/tools/find.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/6104-find-root-relativization.test.ts (MIT).
//! The `find` file-search tool.

use std::path::PathBuf;

use ovo_agent::{AgentTool, AgentToolResult, ToolCallRequest, ToolRun};
use ovo_ai::types::tool::Tool;
use serde_json::{Value, json};

use super::search::{self, PathFlavor};
use crate::context::ToolContext;
use crate::truncate::{DEFAULT_MAX_BYTES, format_size, truncate_head};

const DEFAULT_LIMIT: usize = 1000;
const DESCRIPTION: &str = "Search for files by glob pattern. Returns matching file paths relative to the search directory. Respects .gitignore. Output is truncated to 1000 results or 50KB (whichever is hit first).";
const SCHEMA: &str = r#"{"type":"object","required":["pattern"],"properties":{"pattern":{"type":"string","description":"Glob pattern relative to the search directory, e.g. 'src/**/*.ts'. Without '/', e.g. '*.ts', it matches file names at any depth"},"path":{"type":"string","description":"Directory to search in (default: current directory)"},"limit":{"type":"number","description":"Maximum number of results (default: 1000)"}}}"#;
const SNIPPET: &str = "Find files by glob pattern (respects .gitignore)";

fn flavor_absolute(path: &str, flavor: PathFlavor) -> bool {
    match flavor {
        PathFlavor::Posix => path.starts_with('/'),
        PathFlavor::Win32 => {
            path.starts_with(['\\', '/'])
                || matches!(
                    (
                        path.as_bytes().first(),
                        path.as_bytes().get(1),
                        path.as_bytes().get(2),
                    ),
                    (Some(drive), Some(b':'), Some(b'\\' | b'/')) if drive.is_ascii_alphabetic()
                )
        }
    }
}

/// Relativize one find result exactly as upstream's `relativizeFindResultPath`.
pub(crate) fn relativize_find_result_path_for(
    result_path: &str,
    search_path: &str,
    flavor: PathFlavor,
) -> String {
    let separator = if flavor == PathFlavor::Win32 {
        '\\'
    } else {
        '/'
    };
    let had_trailing = result_path.ends_with(separator)
        || (flavor == PathFlavor::Win32 && result_path.ends_with('/'));
    let relative = if flavor_absolute(result_path, flavor) {
        search::relative_path(search_path, result_path, flavor)
    } else {
        result_path.replace(
            '\\',
            if flavor == PathFlavor::Win32 {
                "/"
            } else {
                "\\"
            },
        )
    };
    if had_trailing && !relative.ends_with('/') {
        format!("{relative}/")
    } else {
        relative
    }
}

pub(crate) fn relativize_find_result_path(result_path: &str, search_path: &str) -> String {
    relativize_find_result_path_for(
        result_path,
        search_path,
        if cfg!(windows) {
            PathFlavor::Win32
        } else {
            PathFlavor::Posix
        },
    )
}

/// Built-in file-finding tool backed by fd.
pub struct FindTool {
    context: ToolContext,
    declaration: Tool,
}

impl std::fmt::Debug for FindTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("FindTool").finish_non_exhaustive()
    }
}

impl FindTool {
    /// Construct the tool for a context.
    #[must_use]
    pub fn new(context: &ToolContext) -> Self {
        Self {
            context: context.clone(),
            declaration: super::tool_declaration_plain("find", DESCRIPTION, SCHEMA),
        }
    }

    /// System-prompt snippet.
    #[must_use]
    #[expect(clippy::unused_self, reason = "constant upstream tool metadata")]
    pub const fn prompt_snippet(&self) -> &str {
        SNIPPET
    }

    /// System-prompt guidelines.
    #[must_use]
    #[expect(clippy::unused_self, reason = "find has no upstream guidelines")]
    pub const fn prompt_guidelines(&self) -> &[String] {
        &[]
    }
}

struct FindState {
    search_path: String,
    effective_limit: usize,
    stored_results: Vec<String>,
    output_bytes: usize,
    result_count: usize,
    result_limit_reached: bool,
}

impl FindState {
    fn line(&mut self, raw_line: &[u8]) {
        let text = String::from_utf8_lossy(raw_line);
        let text = text.trim_suffix('\r');
        let line = search::js_trim(text);
        if line.is_empty() {
            return;
        }
        let result = relativize_find_result_path(line, &self.search_path);
        if self.result_count == self.effective_limit {
            self.result_limit_reached = true;
            return;
        }
        self.result_count += 1;
        let byte_len = result.len() + 1;
        if self.output_bytes <= DEFAULT_MAX_BYTES + 1 {
            self.stored_results.push(result);
        }
        self.output_bytes += byte_len;
    }
}

async fn inside_git_repo(search_path: &str) -> bool {
    let mut current = PathBuf::from(search_path);
    loop {
        if tokio::fs::try_exists(current.join(".git"))
            .await
            .unwrap_or(false)
        {
            return true;
        }
        if !current.pop() {
            return false;
        }
    }
}

fn build_fd_args(
    pattern: String,
    search_path: &str,
    effective_limit: usize,
    in_git_repo: bool,
) -> Vec<String> {
    let mut args = vec![String::from("--color=never"), String::from("--hidden")];
    if !in_git_repo {
        args.push(String::from("--no-require-git"));
    }
    let mut effective_pattern = if cfg!(windows) {
        pattern.replace('\\', "/")
    } else {
        pattern
    };
    while let Some(rest) = effective_pattern.strip_prefix("./") {
        effective_pattern = rest.to_owned();
    }
    let is_path_pattern = effective_pattern.contains('/');
    let ignore_case = effective_pattern == effective_pattern.to_lowercase();
    let is_relative_path_pattern = is_path_pattern && !search::path_is_absolute(&effective_pattern);
    args.push(String::from("--glob"));
    args.push(String::from("--max-results"));
    args.push(effective_limit.saturating_add(1).to_string());
    if is_path_pattern {
        args.push(String::from("--full-path"));
    }
    if is_relative_path_pattern {
        effective_pattern = format!(
            "{}/{}",
            search::escape_fd_root(search_path),
            effective_pattern
        );
        if ignore_case {
            args.push(String::from("--ignore-case"));
        }
    }
    args.push(String::from("--"));
    args.push(effective_pattern);
    args.push(search_path.to_owned());
    args
}

fn format_find_result(state: &FindState, effective_limit: usize) -> AgentToolResult {
    if state.result_count == 0 {
        let mut result = AgentToolResult::text(String::from("No files found matching pattern"));
        result.details = None;
        return result;
    }
    let mut truncation = truncate_head(
        &state.stored_results.join("\n"),
        crate::TruncationOptions {
            max_lines: Some(9_007_199_254_740_991),
            max_bytes: None,
        },
    );
    truncation.total_lines = state.result_count;
    truncation.total_bytes = state.output_bytes.saturating_sub(1);
    let mut notices = Vec::new();
    let mut details = Vec::new();
    if state.result_limit_reached {
        notices.push(format!(
            "{effective_limit} results limit reached. Use limit={} for more, or refine pattern",
            effective_limit.saturating_mul(2)
        ));
        details.push(("resultLimitReached", json!(effective_limit)));
    }
    if truncation.truncated {
        notices.push(format!(
            "{} limit reached",
            format_size(DEFAULT_MAX_BYTES as u64)
        ));
        details.push((
            "truncation",
            serde_json::to_value(&truncation).unwrap_or(Value::Null),
        ));
    }
    let mut output = truncation.content;
    if !notices.is_empty() {
        output.push_str("\n\n[");
        output.push_str(&notices.join(". "));
        output.push(']');
    }
    let mut result = AgentToolResult::text(output);
    result.details = search::details_with(details);
    result
}

impl AgentTool for FindTool {
    fn tool(&self) -> &Tool {
        &self.declaration
    }

    fn label(&self) -> &'static str {
        "find"
    }

    fn execute(&self, call: ToolCallRequest) -> ToolRun {
        let context = self.context.clone();
        super::single_run(async move {
            if call.signal.is_cancelled() {
                return Err(String::from("Operation aborted"));
            }
            let pattern = search::value_string(&call.params, "pattern").unwrap_or_default();
            let search_path = search::resolve_tool_path(
                &context,
                search::value_string(&call.params, "path").as_deref(),
            )?;
            let effective_limit =
                search::effective_limit(search::value_number(&call.params, "limit"), DEFAULT_LIMIT);
            let Some(fd) = search::find_tool(&context, "fd") else {
                return Err(String::from(
                    "fd is not available and could not be downloaded",
                ));
            };
            if call.signal.is_cancelled() {
                return Err(String::from("Operation aborted"));
            }
            let in_git_repo = inside_git_repo(&search_path).await;
            if call.signal.is_cancelled() {
                return Err(String::from("Operation aborted"));
            }
            let args = build_fd_args(pattern, &search_path, effective_limit, in_git_repo);
            let mut state = FindState {
                search_path,
                effective_limit,
                stored_results: Vec::new(),
                output_bytes: 0,
                result_count: 0,
                result_limit_reached: false,
            };
            let (code, stderr) = search::run_program_killable(
                &context,
                fd,
                args,
                context.cwd.clone(),
                call.signal,
                |line| {
                    state.line(line);
                    false
                },
            )
            .await
            .map_err(|error| {
                if error.starts_with("spawn ") {
                    format!("Failed to run fd: {error}")
                } else {
                    error
                }
            })?;
            if code != 0 && state.result_count == 0 {
                let trimmed = stderr.trim();
                return Err(if trimmed.is_empty() {
                    format!("fd exited with code {code}")
                } else {
                    trimmed.to_owned()
                });
            }
            Ok(format_find_result(&state, effective_limit))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::search::PathFlavor;
    use super::{FindState, relativize_find_result_path_for as rel};

    #[test]
    fn find_trim_uses_js_whitespace() {
        let mut state = FindState {
            search_path: String::from("/workspace"),
            effective_limit: 100,
            stored_results: Vec::new(),
            output_bytes: 0,
            result_count: 0,
            result_limit_reached: false,
        };
        state.line("\u{feff}src/a.rs\u{feff}".as_bytes());
        state.line("\u{0085}src/b.rs\u{0085}".as_bytes());
        state.line("\u{feff} \t\r".as_bytes());
        state.line("\u{0085}".as_bytes());
        assert_eq!(
            state.stored_results,
            vec!["src/a.rs", "\u{0085}src/b.rs\u{0085}", "\u{0085}"]
        );
        assert_eq!(state.result_count, 3);
    }

    #[test]
    fn win32_root_relativization() {
        let w = PathFlavor::Win32;
        assert_eq!(
            rel("I:\\AI\\Models\\TextGen\\gemma4\\", "I:\\", w),
            "AI/Models/TextGen/gemma4/"
        );
        assert_eq!(
            rel("I:/AI/Models/TextGen/gemma4/", "I:\\", w),
            "AI/Models/TextGen/gemma4/"
        );
        assert_eq!(rel("I:\\AI\\Models\\", "I:\\AI", w), "Models/");
        assert_eq!(
            rel("I:\\AI\\Models2\\file.txt", "I:\\AI\\Models", w),
            "../Models2/file.txt"
        );
        assert_eq!(
            rel("AI\\Models\\TextGen\\gemma4\\", "I:\\", w),
            "AI/Models/TextGen/gemma4/"
        );
    }

    #[test]
    fn posix_root_and_outside_relativization() {
        let p = PathFlavor::Posix;
        assert_eq!(rel("/home/user/file.txt", "/", p), "home/user/file.txt");
        assert_eq!(rel("/home/user/project/", "/", p), "home/user/project/");
        assert_eq!(rel("/home/user/file\\", "/home/user", p), "file\\");
        assert_eq!(
            rel("/tmp/results/file.txt", "/workspace/project", p),
            "../../tmp/results/file.txt"
        );
        assert_eq!(
            rel("/tmp/results/dir/", "/workspace/project", p),
            "../../tmp/results/dir/"
        );
    }
}
