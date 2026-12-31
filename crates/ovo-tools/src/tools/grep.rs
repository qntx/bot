// Ported from earendil-works/pi packages/coding-agent/src/core/tools/grep.ts (MIT).
//! The `grep` search tool.

use std::path::{Path, PathBuf};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use ovo_agent::{AgentTool, AgentToolResult, ToolCallRequest, ToolRun};
use ovo_ai::types::tool::Tool;
use serde_json::{Value, json};

use super::search::{self, PathFlavor};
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
        return STANDARD.decode(bytes).map_or_else(
            |_| String::new(),
            |decoded| String::from_utf8_lossy(&decoded).into_owned(),
        );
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

fn format_path(file_path: &str, search_path: &str, is_directory: bool) -> String {
    if is_directory {
        let resolved = lexical_join(search_path, file_path);
        let relative = search::relative_path(search_path, &resolved, PathFlavor::Posix);
        if !relative.is_empty() && !relative.starts_with("..") {
            return normalize_slashes(&relative);
        }
    }
    Path::new(file_path).file_name().map_or_else(
        || file_path.to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

#[expect(
    clippy::missing_const_for_fn,
    reason = "str::strip_suffix is not const in this toolchain"
)]
fn strip_line_terminator(text: &str) -> &str {
    text.strip_suffix("\r\n")
        .or_else(|| text.strip_suffix('\n'))
        .unwrap_or(text)
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "GrepState mirrors upstream's independent ripgrep parser booleans"
)]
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
        let byte_len = line.len() + 1;
        if self.output_bytes <= DEFAULT_MAX_BYTES + 1 {
            self.output_lines.push(line);
        }
        self.output_bytes += byte_len;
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
}

#[expect(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "context value is guarded to finite positive values and clamped to MAX_SAFE_INTEGER"
)]
fn parse_context_value(params: &Value) -> u64 {
    let context_number = search::value_number(params, "context").unwrap_or(0.0);
    if context_number > 0.0 && context_number.is_finite() {
        context_number.floor().min(9_007_199_254_740_991.0) as u64
    } else {
        0
    }
}

fn build_rg_args(
    params: &Value,
    pattern: String,
    search_path: &str,
    is_directory: bool,
    context_value: u64,
) -> Vec<String> {
    let mut args = vec![
        String::from("--no-config"),
        String::from("--json"),
        String::from("--line-number"),
        String::from("--color=never"),
        String::from("--hidden"),
    ];
    if search::value_bool(params, "ignoreCase") {
        args.push(String::from("--ignore-case"));
    }
    if search::value_bool(params, "literal") {
        args.push(String::from("--fixed-strings"));
    }
    if let Some(glob) = search::value_string(params, "glob") {
        let mut rest = glob.as_str();
        let prefix = if let Some(stripped) = rest.strip_prefix('!') {
            rest = stripped;
            "!"
        } else {
            ""
        };
        while let Some(stripped) = rest.strip_prefix("./") {
            rest = stripped;
        }
        args.push(String::from("--glob"));
        args.push(format!("{prefix}{rest}"));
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
        search_path.to_owned()
    });
    args
}

fn format_grep_result(state: &GrepState, effective_limit: usize) -> AgentToolResult {
    if state.match_count == 0 {
        let mut result = AgentToolResult::text(String::from("No matches found"));
        result.details = None;
        return result;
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

impl AgentTool for GrepTool {
    fn tool(&self) -> &Tool {
        &self.declaration
    }

    fn label(&self) -> &'static str {
        "grep"
    }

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
            let context_value = parse_context_value(&call.params);
            let effective_limit =
                search::effective_limit(search::value_number(&call.params, "limit"), DEFAULT_LIMIT);
            let args = build_rg_args(
                &call.params,
                pattern,
                &search_path,
                is_directory,
                context_value,
            );
            let cwd = if is_directory {
                PathBuf::from(&search_path)
            } else {
                context.cwd.clone()
            };
            let mut state = GrepState {
                search_path,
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
            };
            let (code, stderr) = search::run_program_killable(
                &context,
                rg,
                args,
                cwd,
                call.signal,
                |line| {
                    state.line(line);
                    state.done
                },
            )
            .await
            .map_err(|error| {
                if error.starts_with("spawn ") {
                    format!("Failed to run ripgrep: {error}")
                } else {
                    error
                }
            })?;
            if !state.match_limit_reached && code != 0 && code != 1 {
                let trimmed = stderr.trim();
                return Err(if trimmed.is_empty() {
                    format!("ripgrep exited with code {code}")
                } else {
                    trimmed.to_owned()
                });
            }
            Ok(format_grep_result(&state, effective_limit))
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::GrepState;

    fn rg_event(kind: &str, path: &str, line_number: u64, text: &str) -> Vec<u8> {
        ovo_ai::json::to_string(&json!({
            "type": kind,
            "data": {
                "path": { "text": path },
                "line_number": line_number,
                "lines": { "text": text }
            }
        }))
        .expect("rg event json")
        .into_bytes()
    }

    #[test]
    fn grep_state_stops_after_trailing_context_and_extra_match() {
        let mut state = GrepState {
            search_path: String::from("/workspace"),
            is_directory: true,
            effective_limit: 1,
            context_value: 2,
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
        };
        state.line(&rg_event("match", "a.rs", 10, "hit\n"));
        assert!(!state.done, "should wait for trailing context");
        state.line(&rg_event("context", "a.rs", 11, "ctx1\n"));
        assert!(!state.done, "still inside trailing context window");
        state.line(&rg_event("match", "a.rs", 12, "hit2\n"));
        assert!(state.match_limit_reached, "limit reached flag set");
        assert!(state.done, "stops at end of trailing context window");
        state.line(&rg_event("context", "a.rs", 13, "outside\n"));
        assert_eq!(
            state.output_lines,
            vec!["a.rs:10: hit", "a.rs-11- ctx1", "a.rs-12- hit2"]
        );
    }
}
