// Ported from earendil-works/pi packages/coding-agent/src/core/tools/output-accumulator.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/utils/output-files.ts (MIT).
//! Bounded streaming-output accumulation and full-output spill files.

use std::path::{Path, PathBuf};

use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt};

use crate::text::Utf8StreamDecoder;
use crate::truncate::{TruncatedBy, TruncationOptions, TruncationResult, truncate_tail};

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
                result: OutputFileResult::Saved { path: path.clone() },
                path,
                file: Some(file),
            },
            Err(error) => {
                let message =
                    crate::node_error::fs_error_with_path(&error, "open", &path.to_string_lossy());
                Self {
                    path,
                    file: None,
                    result: OutputFileResult::Failed { error: message },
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
        let opened = if let Some(mut file) = self.file.take() {
            if matches!(self.result, OutputFileResult::Saved { .. })
                && let Err(error) = file.flush().await
            {
                self.result = OutputFileResult::Failed {
                    error: crate::node_error::fs_error_with_path(
                        &error,
                        "close",
                        &self.path.to_string_lossy(),
                    ),
                };
            }
            true
        } else {
            false
        };
        if opened && matches!(self.result, OutputFileResult::Failed { .. }) {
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
    tail_starts_at_line_boundary: bool,
    total_raw_bytes: usize,
    total_decoded_bytes: usize,
    completed_lines: usize,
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
            tail_starts_at_line_boundary: true,
            total_raw_bytes: 0,
            total_decoded_bytes: 0,
            completed_lines: 0,
            current_line_bytes: 0,
            has_open_line: false,
            finished: false,
            temp_file: None,
            temp_file_result: None,
        }
    }

    const fn total_lines(&self) -> usize {
        if self.has_open_line {
            self.completed_lines + 1
        } else {
            self.completed_lines
        }
    }

    const fn should_use_temp_file(&self) -> bool {
        self.total_raw_bytes > self.max_bytes
            || self.total_decoded_bytes > self.max_bytes
            || self.total_lines() > self.max_lines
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

    pub(crate) fn snapshot(&self) -> OutputSnapshot {
        let tail_truncation = truncate_tail(
            self.retained_text(),
            TruncationOptions {
                max_lines: Some(self.max_lines),
                max_bytes: Some(self.max_bytes),
            },
        );
        let total_lines = self.total_lines();
        let truncated = total_lines > self.max_lines || self.total_decoded_bytes > self.max_bytes;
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
            content: tail_truncation.content,
            truncated,
            truncated_by,
            total_lines,
            total_bytes: self.total_decoded_bytes,
            output_lines: tail_truncation.output_lines,
            output_bytes: tail_truncation.output_bytes,
            last_line_partial: tail_truncation.last_line_partial,
            first_line_exceeds_limit: tail_truncation.first_line_exceeds_limit,
            max_lines: self.max_lines,
            max_bytes: self.max_bytes,
        };
        OutputSnapshot {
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
        let bytes = text.len();
        self.total_decoded_bytes += bytes;
        self.tail_text.push_str(text);
        if self.tail_text.len() > self.max_rolling_bytes * 2 {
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
            self.current_line_bytes = tail.len();
            self.has_open_line = !tail.is_empty();
        }
    }

    fn trim_tail(&mut self) {
        if self.tail_text.len() <= self.max_rolling_bytes {
            return;
        }
        let mut start = self.tail_text.len() - self.max_rolling_bytes;
        while start < self.tail_text.len() && !self.tail_text.is_char_boundary(start) {
            start += 1;
        }
        if start > 0 {
            self.tail_starts_at_line_boundary =
                self.tail_text.as_bytes().get(start - 1) == Some(&b'\n');
            self.tail_text.drain(..start);
        }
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

    fn retained_text(&self) -> &str {
        let clipped = self.snapshot_text();
        if clipped.trim().is_empty() {
            &self.tail_text
        } else {
            clipped
        }
    }

    fn read_retained_output(&self, max_bytes: usize) -> FullOutput {
        let retained = self.retained_text();
        let tail = if retained.len() > max_bytes {
            let mut start = retained.len() - max_bytes;
            while start < retained.len() && !retained.is_char_boundary(start) {
                start += 1;
            }
            retained.get(start..).unwrap_or_default()
        } else {
            retained
        };
        let omitted = self.total_decoded_bytes.saturating_sub(tail.len());
        if omitted == 0 {
            return FullOutput {
                content: tail.to_owned(),
                truncated: false,
            };
        }
        FullOutput {
            content: format!("[... {omitted} bytes omitted ...]\n\n{tail}"),
            truncated: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_tail_drains_on_utf8_boundary_and_tracks_line_boundary() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut acc = OutputAccumulator::new(10, 4, temp.path().to_path_buf(), String::from("t"));
        acc.append_decoded_text("abcd\n😀efg\nhijkl");
        assert!(
            acc.tail_text.len() <= acc.max_rolling_bytes * 2,
            "tail should be trimmed"
        );
        acc.trim_tail();
        assert!(
            acc.tail_text.len() <= acc.max_rolling_bytes,
            "tail should fit max_rolling_bytes"
        );
        assert_eq!(acc.total_lines(), 3);
        let snap = acc.snapshot();
        assert!(snap.truncation.truncated, "snapshot should be truncated");
    }

    #[tokio::test]
    async fn output_file_stream_removes_file_on_write_failure() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut stream = OutputFileStream::create(temp.path(), "fail").await;
        let path = stream.path.clone();
        assert!(path.exists(), "created spill file should exist");
        stream.result = OutputFileResult::Failed {
            error: String::from("simulated failure"),
        };
        let result = stream.close().await;
        assert!(
            matches!(result, OutputFileResult::Failed { .. }),
            "failure result should be preserved"
        );
        assert!(!path.exists(), "failed spill file should be removed");
    }
}
