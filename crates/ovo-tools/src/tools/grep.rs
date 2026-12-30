// Ported from earendil-works/pi packages/coding-agent/src/core/tools/grep.ts (MIT).
//! The `grep` search tool.

#![expect(
    clippy::unnecessary_first_then_check,
    reason = "the path.relative port mirrors Node's segment-pair consumption loop"
)]
#![expect(
    clippy::map_unwrap_or,
    reason = "base64 decoding uses the same empty-text fallback as upstream decodeRgText"
)]
#![expect(
    clippy::semicolon_if_nothing_returned,
    reason = "the ripgrep JSON callback mirrors upstream statement-oriented event processing"
)]
#![expect(
    clippy::significant_drop_tightening,
    reason = "the grep-state mutex is deliberately held while upstream's close/error/result branches are mirrored"
)]
#![expect(
    clippy::missing_const_for_fn,
    reason = "the line-terminator helper is a trivial upstream string rule and remains non-const because str stripping is not const here"
)]
#![expect(
    clippy::cast_sign_loss,
    reason = "the context conversion is guarded to finite positive values"
)]
#![expect(
    clippy::cast_possible_truncation,
    reason = "the context value is explicitly clamped to MAX_SAFE_INTEGER before conversion"
)]
#![expect(
    clippy::cast_possible_wrap,
    reason = "grep output is capped near 50KiB before the signed byte-cap arithmetic"
)]
#![expect(
    clippy::struct_excessive_bools,
    reason = "GrepState mirrors upstream's independent ripgrep parser booleans rather than inventing a new state encoding"
)]

use std::path::{Path, PathBuf};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use ovo_agent::{AgentTool, AgentToolResult, ToolCallRequest, ToolRun};
use ovo_ai::types::tool::Tool;
use serde_json::{Value, json};

use super::search;
use crate::context::ToolContext;
use crate::truncate::{
    DEFAULT_MAX_BYTES, GREP_MAX_LINE_LENGTH, format_size, truncate_head, truncate_line,
};

const DEFAULT_LIMIT: usize = 100;
const DESCRIPTION: &str = "Search file contents for a pattern. Returns matching lines with file paths and line numbers. Respects .gitignore. Output is truncated to 100 matches or 50KB (whichever is hit first). Long lines are truncated to 500 chars.";
const SCHEMA: &str = r#"{"type":"object","required":["pattern"],"properties":{"pattern":{"type":"string","description":"Search pattern (regex or literal string)"},"path":{"type":"string","description":"Directory or file to search (default: current directory)"},"glob":{"type":"string","description":"Filter files by glob pattern relative to path, e.g. 'src/**/*.ts'. Without '/', e.g. '*.ts', it matches file names at any depth"},"ignoreCase":{"type":"boolean","description":"Case-insensitive search (default: false)"},"literal":{"type":"boolean","description":"Treat pattern as literal string instead of regex (default: false)"},"context":{"type":"number","description":"Number of lines to show before and after each match (default: 0)"},"limit":{"type":"number","description":"Maximum number of matches to return (default: 100)"}}}"#;
const SNIPPET: &str = "Search file contents for patterns (respects .gitignore)";

/// Built-in content-search tool backed by ripgrep.
pub struct GrepTool {
    context: ToolContext,
    declaration: Tool,
}

impl std::fmt::Debug for GrepTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("GrepTool").finish_non_exhaustive()
    }
}

impl GrepTool {
    /// Construct the tool for a context.
    #[must_use]
    pub fn new(context: &ToolContext) -> Self {
        Self {
            context: context.clone(),
            declaration: super::tool_declaration_plain("grep", DESCRIPTION, SCHEMA),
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
    #[expect(clippy::unused_self, reason = "grep has no upstream guidelines")]
    pub const fn prompt_guidelines(&self) -> &[String] {
        &[]
    }
}

fn decode_rg_text(value: Option<&Value>) -> String {
    let Some(value) = value else {
        return String::new();
    };
    if let Some(text) = value.get("text").and_then(Value::as_str) {
        return text.to_owned();
    }
    if let Some(bytes) = value.get("bytes").and_then(Value::as_str) {
        return STANDARD
            .decode(bytes)
            .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
            .unwrap_or_default();
    }
    String::new()
}

fn normalize_slashes(text: &str) -> String {
    text.replace('\\', "/")
}

fn lexical_join(root: &str, path: &str) -> String {
    if Path::new(path).is_absolute() {
        crate::resolve_to_cwd(path, "/", None).unwrap_or_else(|_| path.to_owned())
    } else {
        crate::resolve_to_cwd(path, root, None).unwrap_or_else(|_| format!("{root}/{path}"))
    }
}

fn relative_path(from: &str, to: &str) -> String {
    let mut a = from
        .trim_end_matches('/')
        .split('/')
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>();
    let mut b = to
        .trim_end_matches('/')
        .split('/')
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>();
    while a.first().is_some() && a.first() == b.first() {
        a.remove(0);
        b.remove(0);
    }
    let mut parts = vec![".."; a.len()];
    parts.extend(b);
    parts.join("/")
}

fn format_path(file_path: &str, search_path: &str, is_directory: bool) -> String {
    if is_directory {
        let resolved = lexical_join(search_path, file_path);
        let relative = relative_path(search_path, &resolved);
        if !relative.is_empty() && !relative.starts_with("..") {
            return normalize_slashes(&relative);
        }
    }
    Path::new(file_path).file_name().map_or_else(
        || file_path.to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

fn strip_line_terminator(text: &str) -> &str {
    text.strip_suffix("\r\n")
        .or_else(|| text.strip_suffix('\n'))
        .unwrap_or(text)
}

struct GrepState {
    search_path: String,
    is_directory: bool,
    effective_limit: usize,
    context_value: u64,
    output_lines: Vec<String>,
    output_bytes: usize,
    output_line_count: usize,
    match_count: usize,
    match_limit_reached: bool,
    done: bool,
    lines_truncated: bool,
    limit_hit: bool,
    trailing_context_end: u64,
    last_file: Option<String>,
}

impl GrepState {
    fn push_line(&mut self, file_path: &str, line_number: u64, line_text: &str, is_match: bool) {
        self.last_file = Some(file_path.to_owned());
        let relative = format_path(file_path, &self.search_path, self.is_directory);
        let sanitized = strip_line_terminator(line_text);
        let (truncated, was_truncated) = truncate_line(sanitized, GREP_MAX_LINE_LENGTH);
        if was_truncated {
            self.lines_truncated = true;
        }
        let separator = if is_match { ':' } else { '-' };
        let line = format!("{relative}{separator}{line_number}{separator} {truncated}");
        if (self.output_bytes as isize) - 1 <= DEFAULT_MAX_BYTES as isize {
            self.output_lines.push(line.clone());
        }
        self.output_bytes += line.len() + 1;
        self.output_line_count += 1;
    }

    fn line(&mut self, line: &[u8]) {
        if self.done || line.iter().all(u8::is_ascii_whitespace) {
            return;
        }
        let Ok(event) = serde_json::from_slice::<Value>(line) else {
            return;
        };
        let kind = event.get("type").and_then(Value::as_str).unwrap_or("");
        let is_match = kind == "match";
        if !is_match && kind != "context" {
            return;
        }
        let data = event.get("data");
        let file_path = decode_rg_text(data.and_then(|data| data.get("path")));
        let Some(line_number) = data
            .and_then(|data| data.get("line_number"))
            .and_then(Value::as_u64)
        else {
            return;
        };
        if file_path.is_empty() {
            return;
        }
        let line_text = decode_rg_text(data.and_then(|data| data.get("lines")));
        if !self.limit_hit {
            self.push_line(&file_path, line_number, &line_text, is_match);
            if !is_match {
                return;
            }
            self.match_count += 1;
            if self.match_count >= self.effective_limit {
                self.limit_hit = true;
                self.trailing_context_end = line_number.saturating_add(self.context_value);
            }
            return;
        }
        let in_window = self.last_file.as_deref() == Some(file_path.as_str())
            && line_number <= self.trailing_context_end;
        if in_window {
            self.push_line(&file_path, line_number, &line_text, false);
        }
        if is_match {
            self.match_limit_reached = true;
        }
        if self.match_limit_reached && !(in_window && line_number < self.trailing_context_end) {
            self.done = true;
        }
    }

    fn finished(&self) -> bool {
        self.done
    }
}

impl AgentTool for GrepTool {
    fn tool(&self) -> &Tool {
        &self.declaration
    }

    fn label(&self) -> &'static str {
        "grep"
    }

    #[expect(
        clippy::excessive_nesting,
        clippy::too_many_lines,
        reason = "grep execution mirrors upstream's single ripgrep JSON state machine"
    )]
    fn execute(&self, call: ToolCallRequest) -> ToolRun {
        let context = self.context.clone();
        super::single_run(async move {
            if call.signal.is_cancelled() {
                return Err(String::from("Operation aborted"));
            }
            let Some(rg) = search::find_tool(&context, "rg") else {
                return Err(String::from(
                    "ripgrep (rg) is not available and could not be downloaded",
                ));
            };
            let pattern = search::value_string(&call.params, "pattern").unwrap_or_default();
            let search_path = search::resolve_tool_path(
                &context,
                search::value_string(&call.params, "path").as_deref(),
            )?;
            let metadata = tokio::fs::metadata(&search_path)
                .await
                .map_err(|_| format!("Path not found: {search_path}"))?;
            let is_directory = metadata.is_dir();
            let context_number = search::value_number(&call.params, "context").unwrap_or(0.0);
            let context_value = if context_number > 0.0 && context_number.is_finite() {
                context_number.floor().min(9_007_199_254_740_991.0) as u64
            } else {
                0
            };
            let effective_limit =
                search::effective_limit(search::value_number(&call.params, "limit"), DEFAULT_LIMIT);
            let mut args = vec![
                String::from("--no-config"),
                String::from("--json"),
                String::from("--line-number"),
                String::from("--color=never"),
                String::from("--hidden"),
            ];
            if search::value_bool(&call.params, "ignoreCase") {
                args.push(String::from("--ignore-case"));
            }
            if search::value_bool(&call.params, "literal") {
                args.push(String::from("--fixed-strings"));
            }
            if let Some(glob) = search::value_string(&call.params, "glob") {
                let mut chars = glob.as_str();
                let mut negated = false;
                if let Some(rest) = chars.strip_prefix('!') {
                    negated = true;
                    chars = rest;
                }
                while let Some(rest) = chars.strip_prefix("./") {
                    chars = rest;
                }
                args.push(String::from("--glob"));
                args.push(format!("{}{}", if negated { "!" } else { "" }, chars));
            }
            if context_value > 0 {
                args.push(String::from("--context"));
                args.push(context_value.to_string());
            }
            args.push(String::from("--"));
            args.push(pattern);
            args.push(if is_directory {
                String::from(".")
            } else {
                search_path.clone()
            });
            let cwd = if is_directory {
                PathBuf::from(&search_path)
            } else {
                context.cwd.clone()
            };
            let state = std::sync::Arc::new(std::sync::Mutex::new(GrepState {
                search_path: search_path.clone(),
                is_directory,
                effective_limit,
                context_value,
                output_lines: Vec::new(),
                output_bytes: 0,
                output_line_count: 0,
                match_count: 0,
                match_limit_reached: false,
                done: false,
                lines_truncated: false,
                limit_hit: false,
                trailing_context_end: 0,
                last_file: None,
            }));
            let state_lines = std::sync::Arc::clone(&state);
            let state_stop = std::sync::Arc::clone(&state);
            let run = search::run_program_killable(
                &context,
                rg,
                args,
                cwd,
                call.signal.clone(),
                move |line| {
                    state_lines
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .line(&line)
                },
                move || {
                    state_stop
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .finished()
                },
            )
            .await;
            let state = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Err(error) = run {
                return Err(if error.starts_with("spawn ") {
                    format!("Failed to run ripgrep: {error}")
                } else {
                    error
                });
            }
            let (code, stderr) = run.unwrap_or((1, String::new()));
            let killed_due_to_limit = state.match_limit_reached;
            if !killed_due_to_limit && code != 0 && code != 1 {
                let trimmed = stderr.trim();
                return Err(if trimmed.is_empty() {
                    format!("ripgrep exited with code {code}")
                } else {
                    trimmed.to_owned()
                });
            }
            if state.match_count == 0 {
                let mut result = AgentToolResult::text(String::from("No matches found"));
                result.details = None;
                return Ok(result);
            }
            let raw = state.output_lines.join("\n");
            let mut truncation = truncate_head(
                raw.as_str(),
                crate::TruncationOptions {
                    max_lines: Some(9_007_199_254_740_991),
                    max_bytes: None,
                },
            );
            truncation.total_lines = state.output_line_count;
            truncation.total_bytes = state.output_bytes.saturating_sub(1);
            let mut output = truncation.content.clone();
            let mut notices = Vec::new();
            let mut details = Vec::new();
            if state.match_limit_reached {
                notices.push(format!(
                    "{effective_limit} matches limit reached. Use limit={} for more, or refine pattern",
                    effective_limit.saturating_mul(2)
                ));
                details.push(("matchLimitReached", json!(effective_limit)));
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
            if state.lines_truncated {
                notices.push(format!(
                    "Some lines truncated to {GREP_MAX_LINE_LENGTH} chars. Use read tool to see full lines"
                ));
                details.push(("linesTruncated", json!(true)));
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
