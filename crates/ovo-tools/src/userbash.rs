// Ported from earendil-works/pi packages/coding-agent/src/core/bash-executor.ts (MIT).
//! User shell execution with streaming output and cancellation
//! (`core/bash-executor.ts` `executeBashWithOperations`).
//!
//! The pipeline per chunk is exactly upstream's: UTF-8 stream decode, hold
//! back an unfinished ANSI suffix, strip complete sequences, sanitize binary
//! control characters, drop carriage returns; the sanitized text is what the
//! chunk callback, the rolling buffer, and the spill file all see. The
//! rolling buffer is capped at twice `DEFAULT_MAX_BYTES` counted in UTF-16
//! units like upstream's `text.length`; once raw input bytes cross
//! `DEFAULT_MAX_BYTES` every further sanitized chunk is also written to a
//! spill file that receives the earlier chunks first.

use std::collections::VecDeque;
use std::future::Future;
use std::path::PathBuf;

use futures::StreamExt as _;
use ovo_ai::text::js_len;

use crate::ansi::{sanitize_binary_output, split_incomplete_ansi_suffix, strip_ansi};
use crate::exec::{ExecError, ExecEvent, ExecRequest, Executor};
use crate::output::{OutputFileResult, OutputFileStream};
use crate::text::Utf8StreamDecoder;
use crate::truncate::{DEFAULT_MAX_BYTES, TruncationOptions, truncate_tail};

/// Result of one user shell execution (`BashResult` in bash-executor.ts).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct UserBashResult {
    /// Combined output, sanitized and possibly truncated.
    pub output: String,
    /// Process exit code; absent when cancelled or the process never exited.
    pub exit_code: Option<i32>,
    /// Whether the run was cancelled through its signal.
    pub cancelled: bool,
    /// Whether the output was truncated or rolling-buffer text was dropped.
    pub truncated: bool,
    /// Spill file with the full sanitized output, when one was saved.
    pub full_output_path: Option<PathBuf>,
    /// Why the spill file could not be saved; only present when truncated.
    pub full_output_error: Option<String>,
}

/// Execution failure before the command ended (`executeBashWithOperations`
/// rethrows non-abort execution errors).
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum UserBashError {
    /// The executor backend failed.
    #[error(transparent)]
    Exec(#[from] ExecError),
}

/// Sanitize one decoded piece exactly like upstream `appendText`: strip
/// complete ANSI sequences, drop binary control characters, remove carriage
/// returns.
fn sanitize_piece(raw: &str) -> String {
    sanitize_binary_output(&strip_ansi(raw)).replace('\r', "")
}

/// The output accumulation of one run: rolling chunks, rolling UTF-16 unit
/// count, the spill file, and the raw input byte count that opens it.
struct Accumulation {
    chunks: VecDeque<String>,
    chunk_units: usize,
    discarded_output: bool,
    temp_file: Option<OutputFileStream>,
    total_bytes: usize,
    spill_dir: PathBuf,
    spill_prefix: String,
    max_output_units: usize,
}

impl Accumulation {
    /// Upstream `appendText`: sanitize, spill, roll. Returns the sanitized
    /// text when non-empty so the caller can invoke `onChunk`.
    async fn append_text(&mut self, raw: String) -> Option<String> {
        let text = sanitize_piece(&raw);
        if text.is_empty() {
            return None;
        }
        // The file opens once raw bytes crossed the threshold, checked
        // before the current chunk is written, and back-fills every
        // earlier chunk.
        if self.total_bytes > DEFAULT_MAX_BYTES && self.temp_file.is_none() {
            self.ensure_temp_file().await;
        }
        if let Some(file) = self.temp_file.as_mut() {
            file.write(text.as_bytes()).await;
        }
        let units = js_len(&text);
        self.chunks.push_back(text.clone());
        self.chunk_units += units;
        while self.chunk_units > self.max_output_units && self.chunks.len() > 1 {
            if let Some(removed) = self.chunks.pop_front() {
                self.chunk_units -= js_len(&removed);
                self.discarded_output = true;
            }
        }
        Some(text)
    }

    /// Upstream `ensureTempFile`: open the spill file once and back-fill it
    /// with the buffered chunks.
    async fn ensure_temp_file(&mut self) {
        if self.temp_file.is_some() {
            return;
        }
        let mut file = OutputFileStream::create(&self.spill_dir, &self.spill_prefix).await;
        for chunk in &self.chunks {
            file.write(chunk.as_bytes()).await;
        }
        self.temp_file = Some(file);
    }
}

/// The settled end of the execution stream: the process exit status, a
/// non-cancellation failure, and whether an exit event arrived at all.
struct StreamEnd {
    exit: Option<i32>,
    exec_error: Option<ExecError>,
    saw_exit: bool,
}

/// Consume the execution stream: decode, split, sanitize and roll every
/// output chunk, streaming each to `on_chunk`, until the exit event or the
/// end of the stream.
async fn drive_stream<OnChunk, OnChunkFuture>(
    stream: &mut (impl futures::Stream<Item = ExecEvent> + Unpin),
    accumulation: &mut Accumulation,
    decoder: &mut Utf8StreamDecoder,
    pending_ansi: &mut String,
    cancellation: &tokio_util::sync::CancellationToken,
    on_chunk: &mut OnChunk,
) -> StreamEnd
where
    OnChunk: FnMut(String) -> OnChunkFuture,
    OnChunkFuture: Future<Output = ()>,
{
    let mut end = StreamEnd {
        exit: None,
        exec_error: None,
        saw_exit: false,
    };
    while let Some(item) = stream.next().await {
        match item {
            // Output after the command ended (from processes it left
            // running) is not part of its result, so nothing is accepted
            // once the loop breaks.
            ExecEvent::Output(bytes) | ExecEvent::Stderr(bytes) => {
                accumulation.total_bytes += bytes.len();
                let decoded = decoder.push(&bytes);
                let combined = std::mem::take(&mut *pending_ansi) + &decoded;
                let (complete, pending) = split_incomplete_ansi_suffix(&combined);
                *pending_ansi = pending;
                if let Some(chunk) = accumulation.append_text(complete).await {
                    on_chunk(chunk).await;
                }
            }
            ExecEvent::Exit(result) => {
                end.saw_exit = true;
                match result {
                    Ok(status) => end.exit = status.code,
                    Err(error) if !cancellation.is_cancelled() => {
                        // An aborted command still returns the output it
                        // produced so far; any other failure rethrows.
                        end.exec_error = Some(error);
                    }
                    Err(_) => {}
                }
                break;
            }
        }
    }
    end
}

/// Execute one shell command, streaming sanitized output chunks to
/// `on_chunk` in arrival order.
///
/// `request` carries the already-resolved shell command (the caller applies
/// any configured prefix), environment, cancellation token, and execution
/// policy; its timeout is ignored because user shell executions have none.
///
/// # Errors
/// Returns [`UserBashError`] when execution fails for a reason other than
/// cancellation; a cancelled run still resolves its output so far.
pub async fn execute_user_bash<OnChunk, OnChunkFuture>(
    executor: &dyn Executor,
    request: ExecRequest,
    mut on_chunk: OnChunk,
) -> Result<UserBashResult, UserBashError>
where
    OnChunk: FnMut(String) -> OnChunkFuture,
    OnChunkFuture: Future<Output = ()>,
{
    let cancellation = request.signal.clone();
    let mut accumulation = Accumulation {
        chunks: VecDeque::new(),
        chunk_units: 0,
        discarded_output: false,
        temp_file: None,
        total_bytes: 0,
        spill_dir: request.policy.output.spill_dir.clone(),
        spill_prefix: request.policy.output.spill_prefix.clone(),
        max_output_units: DEFAULT_MAX_BYTES * 2,
    };
    let mut decoder = Utf8StreamDecoder::stripping_bom();
    let mut pending_ansi = String::new();

    let mut stream = executor.exec(request);
    let end = drive_stream(
        &mut stream,
        &mut accumulation,
        &mut decoder,
        &mut pending_ansi,
        &cancellation,
        &mut on_chunk,
    )
    .await;
    let cancelled = cancellation.is_cancelled();
    if let Some(error) = end.exec_error {
        if let Some(file) = accumulation.temp_file.take() {
            drop(file.close().await);
        }
        return Err(UserBashError::Exec(error));
    }
    if !end.saw_exit {
        drop(stream);
    }

    // Flush the decoder tail and any held-back ANSI suffix.
    let rest = std::mem::take(&mut pending_ansi) + &decoder.finish();
    if let Some(chunk) = accumulation.append_text(rest).await {
        on_chunk(chunk).await;
    }

    let mut full_output =
        String::with_capacity(accumulation.chunks.iter().map(String::len).sum());
    for chunk in &accumulation.chunks {
        full_output.push_str(chunk);
    }
    let truncation = truncate_tail(&full_output, TruncationOptions::default());
    if truncation.truncated && accumulation.temp_file.is_none() {
        // `ensureTempFile` after truncation, for output that never crossed
        // the raw-byte threshold in flight.
        accumulation.ensure_temp_file().await;
    }
    let saved = match accumulation.temp_file.take() {
        Some(file) => Some(file.close().await),
        None => None,
    };
    let truncated = accumulation.discarded_output || truncation.truncated;
    let mut full_output_path = None;
    let mut full_output_error = None;
    match saved {
        Some(OutputFileResult::Saved { path }) => {
            full_output_path = Some(path);
        }
        // The file opens on raw bytes, before ANSI codes and carriage
        // returns are stripped, so it can fail for output that turns out
        // not to be truncated; nothing is missing then.
        Some(OutputFileResult::Failed { error }) if truncated => {
            full_output_error = Some(error);
        }
        _ => {}
    }
    Ok(UserBashResult {
        output: truncation.content,
        exit_code: if cancelled { None } else { end.exit },
        cancelled,
        truncated,
        full_output_path,
        full_output_error,
    })
}
