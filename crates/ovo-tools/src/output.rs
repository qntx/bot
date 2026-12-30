// Ported from earendil-works/pi packages/coding-agent/src/core/tools/output-accumulator.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/utils/output-files.ts (MIT).
//! Bounded streaming-output accumulation and full-output spill files.

use std::path::{Path, PathBuf};

use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt};

use crate::text::{Utf8StreamDecoder, utf8_len};
use crate::truncate::{
    DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES, TruncatedBy, TruncationOptions, TruncationResult,
    truncate_tail,
};

/// Where streamed full output ended up.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum OutputFileResult {
    Saved { path: PathBuf },
    Failed { error: String },
}

pub(crate) struct OutputFileStream {
    path: PathBuf,
    file: Option<tokio::fs::File>,
    result: OutputFileResult,
    opened: bool,
}

impl OutputFileStream {
    pub(crate) async fn create(dir: &Path, prefix: &str) -> Self {
        let random = uuid::Uuid::new_v4().simple().to_string();
        let path = dir
            .join(format!("{prefix}-{}", &random[..16]))
            .with_extension("log");
        let mut options = tokio::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            options.mode(0o600);
        }
        match options.open(&path).await {
            Ok(file) => Self {
                path,
                file: Some(file),
                result: OutputFileResult::Saved {
                    path: dir
                        .join(format!("{prefix}-{}", &random[..16]))
                        .with_extension("log"),
                },
                opened: true,
            },
            Err(error) => {
                let message =
                    crate::node_error::fs_error_with_path(&error, "open", &path.to_string_lossy());
                Self {
                    path,
                    file: None,
                    result: OutputFileResult::Failed { error: message },
                    opened: false,
                }
            }
        }
    }

    pub(crate) async fn write(&mut self, data: &[u8]) {
        if !matches!(self.result, OutputFileResult::Saved { .. }) {
            return;
        }
        let Some(file) = &mut self.file else {
            return;
        };
        if let Err(error) = file.write_all(data).await {
            self.result = OutputFileResult::Failed {
                error: crate::node_error::fs_error_with_path(
                    &error,
                    "write",
                    &self.path.to_string_lossy(),
                ),
            };
        }
    }

    pub(crate) async fn close(mut self) -> OutputFileResult {
        if let Some(mut file) = self.file.take()
            && let Err(error) = file.flush().await
            && matches!(self.result, OutputFileResult::Saved { .. })
        {
            self.result = OutputFileResult::Failed {
                error: crate::node_error::fs_error_with_path(
                    &error,
                    "close",
                    &self.path.to_string_lossy(),
                ),
            };
        }
        if matches!(self.result, OutputFileResult::Failed { .. }) && self.opened {
            drop(tokio::fs::remove_file(&self.path).await);
        }
        self.result
    }
}

fn decode_whole_output(bytes: &[u8]) -> String {
    let bytes = bytes.trim_prefix(&[0xef, 0xbb, 0xbf]);
    String::from_utf8_lossy(bytes).into_owned()
}

pub(crate) struct OutputSnapshot {
    pub content: String,
    pub truncation: TruncationResult,
    pub full_output_file: Option<OutputFileResult>,
}

pub(crate) struct FullOutput {
    pub content: String,
    pub truncated: bool,
}

/// Incremental output accumulator with bounded retained memory.
pub(crate) struct OutputAccumulator {
    max_lines: usize,
    max_bytes: usize,
    max_rolling_bytes: usize,
    spill_dir: PathBuf,
    spill_prefix: String,
    decoder: Utf8StreamDecoder,
    raw_chunks: Vec<Vec<u8>>,
    tail_text: String,
    tail_bytes: usize,
    tail_starts_at_line_boundary: bool,
    total_raw_bytes: usize,
    total_decoded_bytes: usize,
    completed_lines: usize,
    total_lines: usize,
    current_line_bytes: usize,
    has_open_line: bool,
    finished: bool,
    temp_file: Option<OutputFileStream>,
    temp_file_result: Option<OutputFileResult>,
}

impl OutputAccumulator {
    pub(crate) fn new(
        max_lines: usize,
        max_bytes: usize,
        spill_dir: PathBuf,
        spill_prefix: String,
    ) -> Self {
        Self {
            max_lines,
            max_bytes,
            max_rolling_bytes: (max_bytes * 2).max(1),
            spill_dir,
            spill_prefix,
            decoder: Utf8StreamDecoder::stripping_bom(),
            raw_chunks: Vec::new(),
            tail_text: String::new(),
            tail_bytes: 0,
            tail_starts_at_line_boundary: true,
            total_raw_bytes: 0,
            total_decoded_bytes: 0,
            completed_lines: 0,
            total_lines: 0,
            current_line_bytes: 0,
            has_open_line: false,
            finished: false,
            temp_file: None,
            temp_file_result: None,
        }
    }

    const fn should_use_temp_file(&self) -> bool {
        self.total_raw_bytes > self.max_bytes
            || self.total_decoded_bytes > self.max_bytes
            || self.total_lines > self.max_lines
    }

    async fn ensure_temp_file(&mut self) {
        if self.temp_file.is_some() || self.temp_file_result.is_some() {
            return;
        }
        let mut file = OutputFileStream::create(&self.spill_dir, &self.spill_prefix).await;
        for chunk in std::mem::take(&mut self.raw_chunks) {
            file.write(&chunk).await;
        }
        self.temp_file = Some(file);
    }

    pub(crate) async fn append(&mut self, data: &[u8]) {
        if self.finished {
            return;
        }
        self.total_raw_bytes += data.len();
        let text = self.decoder.push(data);
        self.append_decoded_text(&text);
        if self.temp_file.is_some() {
            if let Some(file) = &mut self.temp_file {
                file.write(data).await;
            }
        } else if self.should_use_temp_file() {
            self.ensure_temp_file().await;
            if let Some(file) = &mut self.temp_file {
                file.write(data).await;
            }
        } else if !data.is_empty() {
            self.raw_chunks.push(data.to_vec());
        }
    }

    pub(crate) async fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        let text = self.decoder.finish();
        self.append_decoded_text(&text);
        if self.should_use_temp_file() {
            self.ensure_temp_file().await;
        }
    }

    pub(crate) async fn snapshot(&mut self, persist_if_truncated: bool) -> OutputSnapshot {
        let tail_truncation = truncate_tail(
            &self.retained_text(),
            TruncationOptions {
                max_lines: Some(self.max_lines),
                max_bytes: Some(self.max_bytes),
            },
        );
        let truncated =
            self.total_lines > self.max_lines || self.total_decoded_bytes > self.max_bytes;
        let truncated_by = if truncated {
            tail_truncation
                .truncated_by
                .or(if self.total_decoded_bytes > self.max_bytes {
                    Some(TruncatedBy::Bytes)
                } else {
                    Some(TruncatedBy::Lines)
                })
        } else {
            None
        };
        let truncation = TruncationResult {
            content: tail_truncation.content.clone(),
            truncated,
            truncated_by,
            total_lines: self.total_lines,
            total_bytes: self.total_decoded_bytes,
            output_lines: tail_truncation.output_lines,
            output_bytes: tail_truncation.output_bytes,
            last_line_partial: tail_truncation.last_line_partial,
            first_line_exceeds_limit: tail_truncation.first_line_exceeds_limit,
            max_lines: self.max_lines,
            max_bytes: self.max_bytes,
        };
        if persist_if_truncated && truncation.truncated {
            self.ensure_temp_file().await;
        }
        OutputSnapshot {
            content: truncation.content.clone(),
            truncation,
            full_output_file: self.current_file_result(),
        }
    }

    fn current_file_result(&self) -> Option<OutputFileResult> {
        self.temp_file
            .as_ref()
            .map(|file| file.result.clone())
            .or_else(|| self.temp_file_result.clone())
    }

    pub(crate) async fn close_temp_file(&mut self) {
        if let Some(file) = self.temp_file.take() {
            self.temp_file_result = Some(file.close().await);
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "u64 output sizes are clamped to usize only after comparison with the requested maximum"
    )]
    pub(crate) async fn read_full_output(&self, max_bytes: u64) -> FullOutput {
        let Some(file_result) = self.current_file_result() else {
            return FullOutput {
                content: decode_whole_output(&self.raw_chunks.concat()),
                truncated: false,
            };
        };
        let OutputFileResult::Saved { path } = file_result else {
            return self.read_retained_output(max_bytes as usize);
        };
        let Ok(mut file) = tokio::fs::File::open(&path).await else {
            return self.read_retained_output(max_bytes as usize);
        };
        let size = file.metadata().await.map_or(0, |meta| meta.len());
        if size <= max_bytes {
            let mut bytes = Vec::new();
            if file.read_to_end(&mut bytes).await.is_err() {
                return self.read_retained_output(max_bytes as usize);
            }
            return FullOutput {
                content: decode_whole_output(&bytes),
                truncated: false,
            };
        }
        let head_bytes = max_bytes / 2;
        let tail_bytes = max_bytes - head_bytes;
        let mut head = vec![0u8; head_bytes as usize];
        let mut tail = vec![0u8; tail_bytes as usize];
        if file.read_exact(&mut head).await.is_err()
            || file
                .seek(std::io::SeekFrom::Start(size - tail_bytes))
                .await
                .is_err()
            || file.read_exact(&mut tail).await.is_err()
        {
            return self.read_retained_output(max_bytes as usize);
        }
        let mut decoder = Utf8StreamDecoder::stripping_bom();
        let head_text = decoder.push(&head);
        let mut tail_start = 0usize;
        while tail_start < tail.len()
            && tail.get(tail_start).is_some_and(|byte| byte & 0xc0 == 0x80)
        {
            tail_start += 1;
        }
        let tail_text = String::from_utf8_lossy(tail.get(tail_start..).unwrap_or_default());
        let omitted = size - head_bytes - tail_bytes;
        FullOutput {
            content: format!("{head_text}\n\n[... {omitted} bytes omitted ...]\n\n{tail_text}"),
            truncated: true,
        }
    }

    pub(crate) const fn last_line_bytes(&self) -> usize {
        self.current_line_bytes
    }

    fn append_decoded_text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let bytes = utf8_len(text);
        self.total_decoded_bytes += bytes;
        self.tail_text.push_str(text);
        self.tail_bytes += bytes;
        if self.tail_bytes > self.max_rolling_bytes * 2 {
            self.trim_tail();
        }
        let newline_count = text.matches('\n').count();
        if newline_count == 0 {
            self.current_line_bytes += bytes;
            self.has_open_line = true;
        } else {
            self.completed_lines += newline_count;
            let last_newline = text.rfind('\n').unwrap_or(0);
            let tail = text.get(last_newline + 1..).unwrap_or_default();
            self.current_line_bytes = utf8_len(tail);
            self.has_open_line = !tail.is_empty();
        }
        self.total_lines = self.completed_lines + usize::from(self.has_open_line);
    }

    fn trim_tail(&mut self) {
        let bytes = self.tail_text.as_bytes();
        if bytes.len() <= self.max_rolling_bytes {
            self.tail_bytes = bytes.len();
            return;
        }
        let mut start = bytes.len() - self.max_rolling_bytes;
        while start < bytes.len() && bytes.get(start).is_some_and(|byte| byte & 0xc0 == 0x80) {
            start += 1;
        }
        self.tail_starts_at_line_boundary = if start == 0 {
            self.tail_starts_at_line_boundary
        } else {
            bytes.get(start.wrapping_sub(1)) == Some(&b'\n')
        };
        self.tail_text =
            String::from_utf8_lossy(bytes.get(start..).unwrap_or_default()).into_owned();
        self.tail_bytes = utf8_len(&self.tail_text);
    }

    fn snapshot_text(&self) -> &str {
        if self.tail_starts_at_line_boundary {
            return &self.tail_text;
        }
        self.tail_text
            .find('\n')
            .map_or(self.tail_text.as_str(), |index| {
                self.tail_text.get(index + 1..).unwrap_or_default()
            })
    }

    fn retained_text(&self) -> String {
        let clipped = self.snapshot_text();
        if clipped.trim().is_empty() {
            self.tail_text.clone()
        } else {
            clipped.to_owned()
        }
    }

    fn read_retained_output(&self, max_bytes: usize) -> FullOutput {
        let mut bytes = self.retained_text().into_bytes();
        if bytes.len() > max_bytes {
            let mut start = bytes.len() - max_bytes;
            while start < bytes.len() && bytes.get(start).is_some_and(|byte| byte & 0xc0 == 0x80) {
                start += 1;
            }
            bytes = bytes.get(start..).unwrap_or_default().to_vec();
        }
        let tail = String::from_utf8_lossy(&bytes).into_owned();
        let omitted = self.total_decoded_bytes.saturating_sub(bytes.len());
        if omitted == 0 {
            return FullOutput {
                content: tail,
                truncated: false,
            };
        }
        FullOutput {
            content: format!("[... {omitted} bytes omitted ...]\n\n{tail}"),
            truncated: true,
        }
    }
}

impl Default for OutputAccumulator {
    fn default() -> Self {
        Self::new(
            DEFAULT_MAX_LINES,
            DEFAULT_MAX_BYTES,
            std::env::temp_dir(),
            String::from("pi-output"),
        )
    }
}
