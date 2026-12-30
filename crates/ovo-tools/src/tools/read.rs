// Ported from earendil-works/pi packages/coding-agent/src/core/tools/read.ts (MIT).
//! The `read` tool.

use ovo_agent::{AgentTool, AgentToolResult, ToolCallRequest, ToolRun};
use ovo_ai::text::js_number_to_string;
use ovo_ai::types::model::ModelInputModality;
use ovo_ai::types::tool::Tool;
use serde_json::{Map, Value, json};

use crate::context::ToolContext;
use crate::image::{ProcessedImage, detect_supported_image_mime_type_from_file, process_image};
use crate::node_error;
use crate::path::resolve_read_path;
use crate::text::{push_format, split_lf, utf8_len};
use crate::truncate::{
    DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES, TruncationOptions, TruncationResult, format_size,
    truncate_head,
};

const DESCRIPTION: &str = "Read the contents of a file. Supports text files and images (jpg, png, gif, webp, bmp). Images are sent as attachments. For text files, output is truncated to 2000 lines or 50KB (whichever is hit first). Use offset/limit for large files. When you need the full file, continue with offset until complete.";
const SCHEMA: &str = r#"{"type":"object","required":["path"],"properties":{"path":{"type":"string","description":"Path to the file to read (relative or absolute)"},"offset":{"type":"number","description":"Line number to start reading from (1-indexed)"},"limit":{"type":"number","description":"Maximum number of lines to read"}}}"#;
/// `readOutputSchema`: codemode's result type (text, or an image block).
const OUTPUT_SCHEMA: &str = r#"{"anyOf":[{"type":"string"},{"type":"object","required":["type","data","mimeType","note"],"properties":{"type":{"type":"string","const":"image"},"data":{"type":"string"},"mimeType":{"type":"string"},"note":{"type":"string"}}}]}"#;
const SNIPPET: &str = "Read file contents";
const GUIDELINE: &str = "Use read to examine files instead of cat or sed.";

/// Built-in file-reading tool.
pub struct ReadTool {
    context: ToolContext,
    declaration: Tool,
    output_schema: Map<String, Value>,
    guidelines: Vec<String>,
}

impl std::fmt::Debug for ReadTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("ReadTool").finish_non_exhaustive()
    }
}

impl ReadTool {
    /// Construct the tool for a context.
    #[must_use]
    pub fn new(context: &ToolContext) -> Self {
        Self {
            context: context.clone(),
            declaration: super::tool_declaration("read", DESCRIPTION, SCHEMA),
            output_schema: super::schema_map(OUTPUT_SCHEMA),
            guidelines: vec![GUIDELINE.to_owned()],
        }
    }

    /// System-prompt snippet.
    #[must_use]
    #[expect(
        clippy::unused_self,
        reason = "the method belongs to the upstream tool object interface although this implementation is constant"
    )]
    pub const fn prompt_snippet(&self) -> &str {
        SNIPPET
    }

    /// System-prompt guidelines.
    #[must_use]
    pub fn prompt_guidelines(&self) -> &[String] {
        &self.guidelines
    }
}

struct SelectedLines {
    total_file_lines: usize,
    truncation: TruncationResult,
    first_line_bytes: usize,
}

fn streamable(offset: Option<f64>, limit: Option<f64>) -> bool {
    (offset.is_none_or(|value| value.is_finite() && value.fract() == 0.0))
        && (limit.is_none_or(|value| value.is_finite() && value.fract() == 0.0 && value >= 0.0))
}

struct StreamSelection {
    end_line: f64,
    start_line: f64,
    stored_lines: Vec<String>,
    stored_bytes: usize,
    stored_past_caps: bool,
    line: f64,
    selected_lines: usize,
    selected_bytes: usize,
    first_line_bytes: usize,
    last_line_empty: bool,
    pieces: Option<Vec<String>>,
    line_bytes: usize,
    line_has_text: bool,
}

impl StreamSelection {
    fn new(start_line: f64, limit: Option<f64>) -> Self {
        Self {
            end_line: limit.map_or(f64::INFINITY, |limit| start_line + limit),
            start_line,
            stored_lines: Vec::new(),
            stored_bytes: 0,
            stored_past_caps: false,
            line: 0.0,
            selected_lines: 0,
            selected_bytes: 0,
            first_line_bytes: 0,
            last_line_empty: true,
            pieces: Some(Vec::new()),
            line_bytes: 0,
            line_has_text: false,
        }
    }

    fn append_to_line(&mut self, text: &str, start: usize, end: usize) {
        self.line_has_text = true;
        let Some(pieces) = &mut self.pieces else {
            return;
        };
        // A line over the byte cap is never shown, and a first line over it
        // is only measured: never store all of an arbitrarily large line.
        if self.line_bytes <= DEFAULT_MAX_BYTES {
            pieces.push(text.get(start..end).unwrap_or_default().to_owned());
        }
        self.line_bytes += end.saturating_sub(start);
    }

    fn finish_line(&mut self) {
        if let Some(pieces) = self.pieces.take() {
            if self.selected_lines == 0 {
                self.first_line_bytes = self.line_bytes;
            }
            // Storing continues one line past the caps: truncateHead ignores
            // a trailing empty line, so the line after the cap must be there
            // for it to decide truncation as for the full text.
            if self.stored_lines.len() > DEFAULT_MAX_LINES || self.stored_bytes > DEFAULT_MAX_BYTES
            {
                self.stored_past_caps = true;
            }
            let text = pieces.join("");
            self.stored_bytes += utf8_len(&text) + usize::from(!self.stored_lines.is_empty());
            self.stored_lines.push(text);
        }
        self.selected_lines += 1;
        self.last_line_empty = !self.line_has_text;
        self.pieces = if self.stored_past_caps {
            None
        } else {
            Some(Vec::new())
        };
        self.line_bytes = 0;
        self.line_has_text = false;
    }

    #[expect(
        clippy::float_cmp,
        reason = "line selection keeps upstream's nested line/byte-cap state machine, whose branches mutate shared counters"
    )]
    #[expect(
        clippy::excessive_nesting,
        reason = "line selection keeps upstream's nested line/byte-cap state machine, whose branches mutate shared counters"
    )]
    fn select(&mut self, text: &str) {
        let mut position = 0usize;
        // Start of the selected text in this decoded piece, measured as a
        // whole: the joined lines' byte size.
        let mut selection_start = None::<usize>;
        loop {
            let selected = self.line >= self.start_line && self.line < self.end_line;
            if selected && selection_start.is_none() {
                selection_start = Some(position);
            }
            let newline = text
                .get(position..)
                .and_then(|rest| rest.find('\n').map(|index| position + index));
            let end = newline.unwrap_or(text.len());
            if selected && end > position {
                self.append_to_line(text, position, end);
            }
            let Some(newline) = newline else {
                break;
            };
            if selected {
                self.finish_line();
                if self.line + 1.0 == self.end_line
                    && let Some(start) = selection_start.take()
                {
                    self.selected_bytes += newline.saturating_sub(start);
                }
            }
            self.line += 1.0;
            position = newline + 1;
        }
        if let Some(start) = selection_start {
            self.selected_bytes += text.len().saturating_sub(start);
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "line and byte counts are bounded by the retained output length before conversion"
    )]
    fn finish(mut self) -> SelectedLines {
        if self.line >= self.start_line && self.line < self.end_line {
            self.finish_line();
        }
        let mut truncation = truncate_head(
            &self.stored_lines.join("\n"),
            TruncationOptions {
                max_lines: None,
                max_bytes: None,
            },
        );
        truncation.total_lines = if self.selected_bytes == 0 {
            0
        } else {
            self.selected_lines
                .saturating_sub(usize::from(self.last_line_empty))
        };
        truncation.total_bytes = self.selected_bytes;
        SelectedLines {
            total_file_lines: self.line as usize + 1,
            truncation,
            first_line_bytes: self.first_line_bytes,
        }
    }
}

/// Read a local file the way `fs.readFile` reads it: a regular file up to
/// its size when opened, while files reporting size zero and other file types
/// are read to EOF.
#[expect(
    clippy::cast_possible_truncation,
    clippy::indexing_slicing,
    reason = "chunk lengths and file sizes are bounded by the opened file length before conversion"
)]
async fn select_lines_from_stream(
    path: &str,
    start_line: f64,
    limit: Option<f64>,
) -> Result<SelectedLines, std::io::Error> {
    let mut file = crate::async_file::AsyncReadFile::open(path).await?;
    let stats = file.metadata().await?;
    let mut remaining = if stats.is_file() && stats.len() > 0 {
        Some(stats.len())
    } else {
        None
    };
    let mut decoder = crate::text::Utf8StreamDecoder::default();
    let mut selection = StreamSelection::new(start_line, limit);
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read_len =
            remaining.map_or(buffer.len(), |left| left.min(buffer.len() as u64) as usize);
        if read_len == 0 {
            break;
        }
        let count = file.read(&mut buffer[..read_len]).await?;
        if count == 0 {
            break;
        }
        if let Some(left) = &mut remaining {
            *left = left.saturating_sub(count as u64);
        }
        let text = decoder.push(&buffer[..count]);
        selection.select(&text);
    }
    let tail = decoder.finish();
    selection.select(&tail);
    Ok(selection.finish())
}

fn decode_lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "JavaScript array indexes are clamped to the Rust slice length before conversion"
)]
fn array_index(index: f64, len: usize) -> usize {
    if index.is_nan() {
        return 0;
    }
    if index == f64::NEG_INFINITY {
        return 0;
    }
    if index == f64::INFINITY {
        return len;
    }
    let integer = index.trunc();
    if integer < 0.0 {
        (len as f64 + integer).max(0.0) as usize
    } else {
        integer.min(len as f64) as usize
    }
}

#[expect(
    clippy::indexing_slicing,
    reason = "line indexes are clamped to the split-line vector before slicing"
)]
fn select_lines_from_buffer(bytes: &[u8], start_line: f64, limit: Option<f64>) -> SelectedLines {
    let all_lines = split_lf(&decode_lossy(bytes));
    let len = all_lines.len();
    let end = limit.map_or(len as f64, |limit| (start_line + limit).min(len as f64));
    let start_index = array_index(start_line, len);
    let end_index = array_index(end, len);
    let selected = if start_index <= end_index {
        all_lines[start_index..end_index].join("\n")
    } else {
        String::new()
    };
    let truncation = truncate_head(
        &selected,
        TruncationOptions {
            max_lines: None,
            max_bytes: None,
        },
    );
    let first_line_bytes = if truncation.first_line_exceeds_limit {
        let index = array_index(start_line, len);
        all_lines.get(index).map_or(0, |line| utf8_len(line))
    } else {
        0
    };
    SelectedLines {
        total_file_lines: len,
        truncation,
        first_line_bytes,
    }
}

fn structured_text(text: &str) -> Value {
    Value::String(text.to_owned())
}

fn image_structured(data: &str, mime: &str, note: &str) -> Value {
    let mut object = Map::new();
    object.insert(String::from("type"), Value::String(String::from("image")));
    object.insert(String::from("data"), Value::String(data.to_owned()));
    object.insert(String::from("mimeType"), Value::String(mime.to_owned()));
    object.insert(String::from("note"), Value::String(note.to_owned()));
    Value::Object(object)
}

impl AgentTool for ReadTool {
    fn tool(&self) -> &Tool {
        &self.declaration
    }

    fn output_schema(&self) -> Option<&Map<String, Value>> {
        Some(&self.output_schema)
    }

    fn label(&self) -> &'static str {
        "read"
    }

    #[expect(
        clippy::match_same_arms,
        reason = "tool execution keeps upstream's nested validation, cancellation, filesystem, and result branches in one operation"
    )]
    #[expect(
        clippy::excessive_nesting,
        clippy::too_many_lines,
        reason = "tool execution keeps upstream's nested validation, cancellation, filesystem, and result branches in one operation"
    )]
    fn execute(&self, call: ToolCallRequest) -> ToolRun {
        let context = self.context.clone();
        let signal = call.signal.clone();
        super::single_run(async move {
            let operation = async move {
                if call.signal.is_cancelled() {
                    return Err(String::from("Operation aborted"));
                }
                let path = call
                    .params
                    .get("path")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let offset = call.params.get("offset").and_then(Value::as_f64);
                let limit = call.params.get("limit").and_then(Value::as_f64);
                let home = context
                    .home_dir
                    .as_ref()
                    .map(|home_path| home_path.to_string_lossy().into_owned());
                let absolute =
                    resolve_read_path(&path, &context.cwd.to_string_lossy(), home.as_deref())
                        .await
                        .map_err(|error| error.to_string())?;
                if call.signal.is_cancelled() {
                    return Err(String::from("Operation aborted"));
                }
                if let Err(error) = crate::fs_access::access_read(&absolute).await {
                    return Err(node_error::fs_error_with_path(&error, "access", &absolute));
                }
                if call.signal.is_cancelled() {
                    return Err(String::from("Operation aborted"));
                }
                let mime = detect_supported_image_mime_type_from_file(&absolute).await;
                let mut details = None;
                let mut content = Vec::new();
                if let Some(mime) = mime {
                    let bytes = tokio::fs::read(&absolute).await.map_err(|error| {
                        node_error::fs_error_with_path(&error, "read", &absolute)
                    })?;
                    let model = context.session.as_ref().and_then(|session| session.model());
                    let resize = model
                        .as_ref()
                        .and_then(|model| model.input_limits)
                        .and_then(|limits| limits.images)
                        .and_then(|images| images.resize)
                        .or(context.images.resize);
                    let processed =
                        process_image(&bytes, &mime, context.images.auto_resize, resize);
                    match processed {
                        ProcessedImage::Failed { message } => {
                            content.push(super::text_block(format!(
                                "Read image file [{mime}]\n{message}"
                            )));
                        }
                        ProcessedImage::Pass { data, mime_type } => {
                            let note = format!("Read image file [{mime_type}]");
                            content.push(super::text_block(note));
                            content.push(super::image_block(data, mime_type));
                            if let Some(model) = model
                                && !model.input.contains(&ModelInputModality::Image)
                            {
                                let mut object = Map::new();
                                object.insert(
                                    String::from("imageUnsupportedByModel"),
                                    Value::String(model.id),
                                );
                                details = Some(Value::Object(object));
                            }
                        }
                    }
                } else {
                    let start_line = offset
                        .filter(|value| *value != 0.0)
                        .map_or(0.0, |value| (value - 1.0).max(0.0));
                    let start_line_display = start_line + 1.0;
                    if call.signal.is_cancelled() {
                        return Err(String::from("Operation aborted"));
                    }
                    let selected = if streamable(offset, limit) {
                        select_lines_from_stream(&absolute, start_line, limit)
                            .await
                            .map_err(|error| {
                                if error.raw_os_error() == Some(21)
                                    || error.kind() == std::io::ErrorKind::IsADirectory
                                {
                                    node_error::fs_error(&error, "read")
                                } else {
                                    node_error::fs_error_with_path(&error, "read", &absolute)
                                }
                            })?
                    } else {
                        let bytes = tokio::fs::read(&absolute).await.map_err(|error| {
                            if error.raw_os_error() == Some(21)
                                || error.kind() == std::io::ErrorKind::IsADirectory
                            {
                                node_error::fs_error(&error, "read")
                            } else {
                                node_error::fs_error_with_path(&error, "read", &absolute)
                            }
                        })?;
                        select_lines_from_buffer(&bytes, start_line, limit)
                    };
                    if start_line >= selected.total_file_lines as f64 {
                        return Err(format!(
                            "Offset {} is beyond end of file ({} lines total)",
                            js_number_to_string(offset.unwrap_or(0.0)),
                            selected.total_file_lines
                        ));
                    }
                    let user_limited_lines = limit.map(|limit| {
                        (start_line + limit).min(selected.total_file_lines as f64) - start_line
                    });
                    let output_text = if selected.truncation.first_line_exceeds_limit {
                        let first_size = format_size(selected.first_line_bytes as u64);
                        details = Some(json!({"truncation": selected.truncation}));
                        format!(
                            "[Line {} is {first_size}, exceeds {} limit. Use bash: sed -n '{}p' {} | head -c {DEFAULT_MAX_BYTES}]",
                            js_number_to_string(start_line_display),
                            format_size(DEFAULT_MAX_BYTES as u64),
                            js_number_to_string(start_line_display),
                            path
                        )
                    } else if selected.truncation.truncated {
                        let end_line_display =
                            start_line_display + selected.truncation.output_lines as f64 - 1.0;
                        let next_offset = end_line_display + 1.0;
                        let mut text = selected.truncation.content.clone();
                        if selected.truncation.truncated_by == Some(crate::TruncatedBy::Lines) {
                            push_format(
                                &mut text,
                                format_args!(
                                    "\n\n[Showing lines {}-{} of {}. Use offset={} to continue.]",
                                    js_number_to_string(start_line_display),
                                    js_number_to_string(end_line_display),
                                    selected.total_file_lines,
                                    js_number_to_string(next_offset)
                                ),
                            );
                        } else {
                            push_format(
                                &mut text,
                                format_args!(
                                    "\n\n[Showing lines {}-{} of {} ({} limit). Use offset={} to continue.]",
                                    js_number_to_string(start_line_display),
                                    js_number_to_string(end_line_display),
                                    selected.total_file_lines,
                                    format_size(DEFAULT_MAX_BYTES as u64),
                                    js_number_to_string(next_offset)
                                ),
                            );
                        }
                        details = Some(json!({"truncation": selected.truncation}));
                        text
                    } else if user_limited_lines
                        .is_some_and(|lines| start_line + lines < selected.total_file_lines as f64)
                    {
                        let lines = user_limited_lines.unwrap_or(0.0);
                        let remaining = selected.total_file_lines as f64 - (start_line + lines);
                        let next_offset = start_line + lines + 1.0;
                        format!(
                            "{}\n\n[{} more lines in file. Use offset={} to continue.]",
                            selected.truncation.content,
                            js_number_to_string(remaining),
                            js_number_to_string(next_offset)
                        )
                    } else {
                        selected.truncation.content
                    };
                    content.push(super::text_block(output_text));
                }
                if call.signal.is_cancelled() {
                    return Err(String::from("Operation aborted"));
                }
                let mut result = AgentToolResult::default();
                result.content.clone_from(&content);
                result.details = details;
                let text = content
                    .iter()
                    .find_map(|block| match block {
                        ovo_ai::types::content::UserContentBlock::Text(text) => {
                            Some(text.text.clone())
                        }
                        ovo_ai::types::content::UserContentBlock::Image(_) => None,
                        _ => None,
                    })
                    .unwrap_or_default();
                let image = content.iter().find_map(|block| match block {
                    ovo_ai::types::content::UserContentBlock::Image(image) => Some(image),
                    ovo_ai::types::content::UserContentBlock::Text(_) => None,
                    _ => None,
                });
                result.structured_content = Some(image.map_or_else(
                    || structured_text(&text),
                    |image| image_structured(&image.data, &image.mime_type, &text),
                ));
                Ok(result)
            };
            // Like upstream's abort listener, cancellation rejects
            // immediately even when the filesystem operation itself would
            // settle later. The losing operation future is dropped with the
            // select; FIFO reads use the reactor-backed path in async_file.
            tokio::select! {
                biased;
                () = signal.cancelled() => Err(String::from("Operation aborted")),
                result = operation => result,
            }
        })
    }
}
