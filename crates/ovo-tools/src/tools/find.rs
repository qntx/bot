// Ported from earendil-works/pi packages/coding-agent/src/core/tools/find.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/test/suite/regressions/6104-find-root-relativization.test.ts (MIT).
//! The `find` file-search tool.

#![expect(
    clippy::unnecessary_first_then_check,
    reason = "the relative-path loop mirrors Node path.relative segment consumption"
)]
#![expect(
    clippy::needless_lifetimes,
    reason = "the platform-path splitter explicitly ties returned slices to its input for readability"
)]
#![expect(
    clippy::semicolon_if_nothing_returned,
    reason = "the fd line callback mirrors upstream statement-oriented line processing"
)]
#![expect(
    clippy::significant_drop_tightening,
    reason = "the result-state mutex is deliberately held while upstream's close/error/result branches are mirrored"
)]
#![expect(
    clippy::cast_possible_wrap,
    reason = "search outputs are capped near 50KiB before the signed byte-cap arithmetic"
)]
#![expect(
    clippy::indexing_slicing,
    reason = "Windows drive parsing indexes only after explicit length guards"
)]

use std::path::PathBuf;

use ovo_agent::{AgentTool, AgentToolResult, ToolCallRequest, ToolRun};
use ovo_ai::types::tool::Tool;
use serde_json::{Value, json};

use super::search;
use crate::context::ToolContext;
use crate::truncate::{DEFAULT_MAX_BYTES, format_size, truncate_head};

const DEFAULT_LIMIT: usize = 1000;
const DESCRIPTION: &str = "Search for files by glob pattern. Returns matching file paths relative to the search directory. Respects .gitignore. Output is truncated to 1000 results or 50KB (whichever is hit first).";
const SCHEMA: &str = r#"{"type":"object","required":["pattern"],"properties":{"pattern":{"type":"string","description":"Glob pattern relative to the search directory, e.g. 'src/**/*.ts'. Without '/', e.g. '*.ts', it matches file names at any depth"},"path":{"type":"string","description":"Directory to search in (default: current directory)"},"limit":{"type":"number","description":"Maximum number of results (default: 1000)"}}}"#;
const SNIPPET: &str = "Find files by glob pattern (respects .gitignore)";

/// Path-module flavor used by find result relativization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FindPathFlavor {
    Posix,
    Win32,
}

fn split_flavor<'a>(path: &'a str, flavor: FindPathFlavor) -> Vec<&'a str> {
    match flavor {
        FindPathFlavor::Posix => path.split('/').filter(|part| !part.is_empty()).collect(),
        FindPathFlavor::Win32 => path
            .split(['\\', '/'])
            .filter(|part| !part.is_empty())
            .collect(),
    }
}

fn flavor_absolute(path: &str, flavor: FindPathFlavor) -> bool {
    match flavor {
        FindPathFlavor::Posix => path.starts_with('/'),
        FindPathFlavor::Win32 => {
            path.starts_with(['\\', '/'])
                || (path.len() >= 3
                    && path.as_bytes()[0].is_ascii_alphabetic()
                    && path.as_bytes()[1] == b':'
                    && matches!(path.as_bytes()[2], b'\\' | b'/'))
        }
    }
}

fn flavor_relative(from: &str, to: &str, flavor: FindPathFlavor) -> String {
    if flavor == FindPathFlavor::Win32 {
        let drive = |path: &str| {
            let bytes = path.as_bytes();
            if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
                bytes[0].to_ascii_lowercase()
            } else {
                0
            }
        };
        if drive(from) != drive(to) {
            return to.replace('\\', "/");
        }
    }
    let mut a = split_flavor(from, flavor);
    let mut b = split_flavor(to, flavor);
    if flavor == FindPathFlavor::Win32 {
        while a.first().is_some()
            && a.first().map(|x| x.to_ascii_lowercase())
                == b.first().map(|x| x.to_ascii_lowercase())
        {
            a.remove(0);
            b.remove(0);
        }
    } else {
        while a.first().is_some() && a.first() == b.first() {
            a.remove(0);
            b.remove(0);
        }
    }
    let mut parts = vec![".."; a.len()];
    parts.extend(b);
    parts.join("/")
}

/// Relativize one find result exactly as upstream's `relativizeFindResultPath`.
pub(crate) fn relativize_find_result_path_for(
    result_path: &str,
    search_path: &str,
    flavor: FindPathFlavor,
) -> String {
    let separator = if flavor == FindPathFlavor::Win32 {
        '\\'
    } else {
        '/'
    };
    let had_trailing = result_path.ends_with(separator)
        || (flavor == FindPathFlavor::Win32 && result_path.ends_with('/'));
    let relative = if flavor_absolute(result_path, flavor) {
        flavor_relative(search_path, result_path, flavor)
    } else {
        result_path.replace(
            '\\',
            if flavor == FindPathFlavor::Win32 {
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
            FindPathFlavor::Win32
        } else {
            FindPathFlavor::Posix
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
        if (self.output_bytes as isize) - 1 <= DEFAULT_MAX_BYTES as isize {
            self.stored_results.push(result.clone());
        }
        self.output_bytes += result.len() + 1;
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

impl AgentTool for FindTool {
    fn tool(&self) -> &Tool {
        &self.declaration
    }

    fn label(&self) -> &'static str {
        "find"
    }

    #[expect(
        clippy::excessive_nesting,
        clippy::too_many_lines,
        reason = "find execution mirrors upstream's fd argument construction and streaming counting"
    )]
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
            let mut args = vec![String::from("--color=never"), String::from("--hidden")];
            if !inside_git_repo(&search_path).await {
                args.push(String::from("--no-require-git"));
            }
            if call.signal.is_cancelled() {
                return Err(String::from("Operation aborted"));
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
            let is_relative_path_pattern =
                is_path_pattern && !search::path_is_absolute(&effective_pattern);
            args.push(String::from("--glob"));
            args.push(String::from("--max-results"));
            args.push((effective_limit.saturating_add(1)).to_string());
            if is_path_pattern {
                args.push(String::from("--full-path"));
            }
            if is_relative_path_pattern {
                effective_pattern = format!(
                    "{}/{}",
                    search::escape_fd_root(&search_path),
                    effective_pattern
                );
                if ignore_case {
                    args.push(String::from("--ignore-case"));
                }
            }
            args.push(String::from("--"));
            args.push(effective_pattern);
            args.push(search_path.clone());
            if call.signal.is_cancelled() {
                return Err(String::from("Operation aborted"));
            }
            let state = std::sync::Arc::new(std::sync::Mutex::new(FindState {
                search_path: search_path.clone(),
                effective_limit,
                stored_results: Vec::new(),
                output_bytes: 0,
                result_count: 0,
                result_limit_reached: false,
            }));
            let lines_state = std::sync::Arc::clone(&state);
            let run = search::run_program(
                &context,
                fd,
                args,
                context.cwd.clone(),
                call.signal.clone(),
                move |line| {
                    lines_state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .line(&line)
                },
            )
            .await;
            if let Err(error) = run {
                return Err(if error.starts_with("spawn ") {
                    format!("Failed to run fd: {error}")
                } else {
                    error
                });
            }
            let (code, stderr) = run.unwrap_or((1, String::new()));
            let state = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if code != 0 && state.result_count == 0 {
                let trimmed = stderr.trim();
                return Err(if trimmed.is_empty() {
                    format!("fd exited with code {code}")
                } else {
                    trimmed.to_owned()
                });
            }
            if state.result_count == 0 {
                let mut result =
                    AgentToolResult::text(String::from("No files found matching pattern"));
                result.details = None;
                return Ok(result);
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
            let mut output = truncation.content.clone();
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
            if !notices.is_empty() {
                output.push_str("\n\n[");
                output.push_str(&notices.join(". "));
                output.push(']');
            }
            let mut result = AgentToolResult::text(output);
            result.details = search::details_with(details);
            Ok(result)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{FindPathFlavor, relativize_find_result_path_for as rel};

    #[test]
    fn win32_root_relativization() {
        let w = FindPathFlavor::Win32;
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
        let p = FindPathFlavor::Posix;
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
