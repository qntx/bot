// Ported from earendil-works/pi packages/ai/src/utils/sse.ts (MIT).
//! Server-Sent Events decoding — a verbatim port of the Stainless
//! `LineDecoder` (`internal/decoders/line.js`, `openai` 7.19 semantics)
//! and `SSEDecoder` (`core/streaming.js`) used by both provider SDKs.
//!
//! Written in-house rather than via `sse-stream`: the SDK decoders
//! carry observable quirks the crate does not reproduce — the
//! `skipLeadingLF` state for a `\r` ending the last byte of a chunk,
//! the EOF `flush()` delivering a pending event, `:` comment lines
//! collected into `raw`, and the single-leading-space strip on field
//! values. A spec-exact port is small and vector-verified.

use std::pin::Pin;
use std::task::{Context, Poll};

use futures::Stream;

/// `MAX_SSE_LINE_BYTES`: cap on one pending SSE line's bytes.
///
/// upstream ai's decoder has no cap; the value mirrors pi 1.10.0's
/// `DEFAULT_MAX_MESSAGE_BYTES` (packages/mcp/src/transports/transport.ts),
/// which pi applies to SSE events of the MCP streamable-HTTP transport
/// (`maxEventBytes`). Legitimate provider events (e.g. a Responses
/// `response.completed` carrying the full output) are far below it, and
/// without a cap a misbehaving endpoint can grow memory without bound.
pub const MAX_SSE_LINE_BYTES: usize = 16 * 1024 * 1024;

/// `MAX_SSE_EVENT_BYTES`: cap on the total bytes of the lines of one
/// accumulated SSE record (each line counted once). Same rationale as
/// [`MAX_SSE_LINE_BYTES`].
pub const MAX_SSE_EVENT_BYTES: usize = 16 * 1024 * 1024;

/// A decoder cap overflow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SseCapError {
    /// The pending line grew past the byte limit.
    LineTooLong {
        /// The configured limit.
        limit: usize,
    },
    /// The accumulated record grew past the byte limit.
    EventTooLarge {
        /// The configured limit.
        limit: usize,
    },
}

impl std::fmt::Display for SseCapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LineTooLong { limit } => {
                write!(f, "SSE line exceeded the {limit} byte limit")
            }
            Self::EventTooLarge { limit } => {
                write!(f, "SSE event exceeded the {limit} byte limit")
            }
        }
    }
}

impl std::error::Error for SseCapError {}

/// `LineDecoder`: incremental byte-to-line decoding (httpx-style).
///
/// UTF-8 is decoded per complete line, so multi-byte characters split
/// across chunks stay intact. `\n`, `\r\n` and lone `\r` all end lines;
/// a `\r` that ends the buffer defers the decision — `skip_leading_lf`
/// swallows a `\n` arriving at the start of the next chunk.
#[derive(Debug)]
pub struct LineDecoder {
    buffer: Vec<u8>,
    /// The line-ending `\r` fell at the buffer end — skip a `\n` that
    /// starts the next chunk.
    skip_leading_lf: bool,
    /// Bytes of `buffer` already scanned for a line break (none found).
    /// Scanning only the newly appended bytes keeps `decode` linear in
    /// the input size; the scanned prefix can never gain a line break
    /// because the buffer is append-only between drains.
    scan: usize,
    /// Cap on one pending line's bytes.
    max_line_bytes: usize,
    /// Set once the cap overflowed: the decoder stays failed.
    overflowed: bool,
    /// Test instrumentation: total bytes examined by the newline search.
    #[cfg(test)]
    pub(crate) examined: usize,
}

impl Default for LineDecoder {
    fn default() -> Self {
        Self {
            buffer: Vec::new(),
            skip_leading_lf: false,
            scan: 0,
            max_line_bytes: MAX_SSE_LINE_BYTES,
            overflowed: false,
            #[cfg(test)]
            examined: 0,
        }
    }
}

impl LineDecoder {
    /// First line break at or after `self.scan`, as
    /// `(preceding, index-after, carriage)`.
    fn find_newline_index(&mut self) -> Option<(usize, usize, bool)> {
        let mut i = self.scan;
        while i < self.buffer.len() {
            let Some(&b) = self.buffer.get(i) else {
                break;
            };
            #[cfg(test)]
            {
                self.examined += 1;
            }
            match b {
                b'\n' => return Some((i, i + 1, false)),
                b'\r' => return Some((i, i + 1, true)),
                _ => i += 1,
            }
        }
        self.scan = self.buffer.len();
        None
    }
}

impl LineDecoder {
    /// `with_limit` — test-only constructor overriding the line cap.
    #[cfg(test)]
    pub(crate) fn with_limit(max_line_bytes: usize) -> Self {
        Self {
            max_line_bytes,
            ..Self::default()
        }
    }

    /// The pending line overflowed the cap.
    fn overflow(&mut self) -> SseCapError {
        self.overflowed = true;
        self.buffer.clear();
        SseCapError::LineTooLong {
            limit: self.max_line_bytes,
        }
    }

    /// `decode(chunk)`: feed bytes, drain completed lines.
    ///
    /// # Errors
    /// [`SseCapError::LineTooLong`] once the pending line passes the
    /// byte cap; the decoder stays failed afterwards.
    pub fn decode(&mut self, chunk: &[u8]) -> Result<Vec<String>, SseCapError> {
        if self.overflowed {
            return Err(SseCapError::LineTooLong {
                limit: self.max_line_bytes,
            });
        }
        let mut lines = Vec::new();
        if chunk.is_empty() {
            return Ok(lines);
        }
        let mut chunk = chunk;
        if self.skip_leading_lf {
            self.skip_leading_lf = false;
            if chunk.first() == Some(&b'\n') {
                chunk = chunk.get(1..).unwrap_or_default();
            }
            if chunk.is_empty() {
                return Ok(lines);
            }
        }
        self.buffer.extend_from_slice(chunk);
        let mut start = 0usize;
        while let Some((preceding, index, carriage)) = self.find_newline_index() {
            if preceding - start > self.max_line_bytes {
                return Err(self.overflow());
            }
            let Some(line_bytes) = self.buffer.get(start..preceding) else {
                break;
            };
            lines.push(String::from_utf8_lossy(line_bytes).into_owned());
            start = index;
            if carriage && self.buffer.get(start) == Some(&b'\n') {
                start += 1;
            } else if carriage && start == self.buffer.len() {
                self.skip_leading_lf = true;
            }
            self.scan = start;
        }
        if self.buffer.len() - start > self.max_line_bytes {
            return Err(self.overflow());
        }
        self.buffer.drain(..start);
        self.scan = self.scan.saturating_sub(start);
        Ok(lines)
    }

    /// `flush()`: at EOF, decode the pending buffer as if `\n` ended it.
    ///
    /// # Errors
    /// See [`Self::decode`].
    pub fn flush(&mut self) -> Result<Vec<String>, SseCapError> {
        if self.buffer.is_empty() {
            return Ok(Vec::new());
        }
        self.decode(b"\n")
    }
}

/// `SseEvent`: one decoded record — `{event, data, raw}` per the SDKs.
///
/// `event` is `None` when the record carried no `event:` field; `data`
/// joins `data:` lines with `\n`; `raw` keeps the record's lines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SseEvent {
    /// `event:` field value (absent when the record carried none).
    pub event: Option<String>,
    /// Joined `data:` lines (`\n`-joined).
    pub data: String,
    /// Raw lines of the record, for diagnostics.
    pub raw: Vec<String>,
}

/// Keep the public event and Stream item shape independent of how the
/// transport finished the record.
#[cfg(feature = "http")]
pub(crate) enum RecordEnd {
    Delimiter,
    /// Original bytes of a final invalid UTF-8 sequence, if any.
    EofFlushed(Vec<u8>),
}

/// `EndOfStream`: what to do with a record left pending when the
/// stream ends without a trailing blank line — a real difference
/// between the two vendored SDKs, observable on truncated streams.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum EndOfStream {
    /// `flush()` emits the pending record — `openai@7.19` (and pi's
    /// non-SDK adapters that drive `openai`'s `_iterSSEMessages`).
    #[default]
    Flush,
    /// `flush()` discards the pending record — `@anthropic-ai/sdk@0.129`.
    Discard,
}

/// `SSEDecoder`: line-to-record accumulation.
///
/// Blank line dispatches when an event or data was seen; `:` lines
/// are comments kept in `raw`; field values drop one leading space.
/// `policy` selects the end-of-stream semantics. pi 1.10.0's anthropic
/// adapter uses `SseDecoder` (`packages/ai/src/utils/sse.ts`) through
/// `iterateSseMessages`, which emits a trailing record at EOF —
/// [`EndOfStream::Flush`]; [`EndOfStream::Discard`] mirrors
/// `@anthropic-ai/sdk` and is kept for the SDK vectors. `openai-*` uses
/// [`EndOfStream::Flush`].
#[derive(Debug)]
pub struct SseDecoder {
    event: Option<String>,
    data: Vec<String>,
    chunks: Vec<String>,
    policy: EndOfStream,
    /// Total bytes of the lines accumulated into the current record.
    record_bytes: usize,
    /// Cap on the accumulated record bytes.
    max_event_bytes: usize,
}

impl Default for SseDecoder {
    fn default() -> Self {
        Self::new(EndOfStream::default())
    }
}

impl SseDecoder {
    /// `new` — `policy` mirrors the vendored SDK's end-of-stream rule.
    #[must_use]
    pub const fn new(policy: EndOfStream) -> Self {
        Self {
            event: None,
            data: Vec::new(),
            chunks: Vec::new(),
            policy,
            record_bytes: 0,
            max_event_bytes: MAX_SSE_EVENT_BYTES,
        }
    }

    /// `with_limit` — test-only constructor overriding the event cap.
    #[cfg(test)]
    pub(crate) fn with_limit(policy: EndOfStream, max_event_bytes: usize) -> Self {
        Self {
            max_event_bytes,
            ..Self::new(policy)
        }
    }

    /// `decode(line)` — `Some(event)` on dispatch.
    ///
    /// # Errors
    /// [`SseCapError::EventTooLarge`] once the lines accumulated into the
    /// current record pass the byte cap.
    pub fn decode(&mut self, line: &str) -> Result<Option<SseEvent>, SseCapError> {
        let line = line.trim_suffix('\r');
        if line.is_empty() {
            if self.event.is_none() && self.data.is_empty() {
                return Ok(None);
            }
            let event = SseEvent {
                event: self.event.take(),
                data: self.data.join("\n"),
                raw: std::mem::take(&mut self.chunks),
            };
            self.data.clear();
            self.record_bytes = 0;
            return Ok(Some(event));
        }
        self.record_bytes += line.len();
        if self.record_bytes > self.max_event_bytes {
            return Err(SseCapError::EventTooLarge {
                limit: self.max_event_bytes,
            });
        }
        self.chunks.push(line.to_owned());
        if line.starts_with(':') {
            return Ok(None);
        }
        let (fieldname, value) = line.split_once(':').map_or((line, ""), |(f, v)| (f, v));
        let value = value.trim_prefix(' ');
        match fieldname {
            "event" => self.event = Some(value.to_owned()),
            "data" => self.data.push(value.to_owned()),
            _ => {}
        }
        Ok(None)
    }

    /// `flush()`: under [`EndOfStream::Flush`] (openai@7.19) emit a
    /// pending event when the stream ended without a trailing blank
    /// line; under [`EndOfStream::Discard`] (anthropic@0.129) drop it.
    ///
    /// # Errors
    /// See [`Self::decode`].
    pub fn flush(&mut self) -> Result<Option<SseEvent>, SseCapError> {
        match self.policy {
            EndOfStream::Flush => self.decode(""),
            EndOfStream::Discard => {
                self.event = None;
                self.data.clear();
                self.chunks.clear();
                self.record_bytes = 0;
                Ok(None)
            }
        }
    }
}

/// `sse_events`: adapt a byte stream into [`SseEvent`]s.
///
/// `LineDecoder`/`SseDecoder` flushes run at EOF; `policy` selects the
/// SDK's end-of-stream semantics ([`EndOfStream`]). Cancellation is
/// left to the caller (drop the stream / `select!` against a token).
#[derive(Debug)]
pub struct SseEventStream<S> {
    inner: S,
    lines: LineDecoder,
    decoder: SseDecoder,
    pending: std::collections::VecDeque<SseEvent>,
    #[cfg(feature = "http")]
    eof_tail: Vec<u8>,
    done: bool,
}

impl<S, E> SseEventStream<S>
where
    S: Stream<Item = Result<bytes::Bytes, E>> + Unpin,
    E: std::fmt::Debug,
{
    /// The queue drains before polling the source again. Only EOF can add
    /// a record after `done` becomes true.
    #[cfg(feature = "http")]
    pub(crate) async fn next_record(
        &mut self,
    ) -> Option<Result<(SseEvent, RecordEnd), SseStreamError<E>>> {
        let event = futures::StreamExt::next(self).await?;
        let end = if self.done {
            RecordEnd::EofFlushed(std::mem::take(&mut self.eof_tail))
        } else {
            RecordEnd::Delimiter
        };
        Some(event.map(|event| (event, end)))
    }

    /// Wrap a reqwest-style `bytes` stream under `policy`.
    pub fn new(inner: S, policy: EndOfStream) -> Self {
        Self {
            inner,
            lines: LineDecoder::default(),
            decoder: SseDecoder::new(policy),
            pending: std::collections::VecDeque::new(),
            #[cfg(feature = "http")]
            eof_tail: Vec::new(),
            done: false,
        }
    }
}

/// A decoder-level stream error.
#[derive(Debug)]
#[non_exhaustive]
pub enum SseStreamError<E> {
    /// The underlying byte stream failed.
    Source(E),
    /// A byte cap was exceeded; the stream ends.
    Limit(SseCapError),
}

impl<E: std::error::Error + 'static> std::fmt::Display for SseStreamError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Source(source) => write!(f, "SSE byte stream failed: {source}"),
            Self::Limit(error) => write!(f, "{error}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for SseStreamError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Source(source) => Some(source),
            Self::Limit(error) => Some(error),
        }
    }
}

/// Feed one decoded line through the `SseDecoder`, queueing any
/// dispatched record.
fn push_decoded(
    decoder: &mut SseDecoder,
    pending: &mut std::collections::VecDeque<SseEvent>,
    line: &str,
) -> Result<(), SseCapError> {
    if let Some(event) = decoder.decode(line)? {
        pending.push_back(event);
    }
    Ok(())
}

/// Feed a raw chunk: line-decode then event-decode each line.
fn decode_chunk(
    lines: &mut LineDecoder,
    decoder: &mut SseDecoder,
    pending: &mut std::collections::VecDeque<SseEvent>,
    chunk: &[u8],
) -> Result<(), SseCapError> {
    for line in lines.decode(chunk)? {
        push_decoded(decoder, pending, &line)?;
    }
    Ok(())
}

/// EOF: flush pending line bytes, then the decoder itself.
fn finish_decoder(
    lines: &mut LineDecoder,
    decoder: &mut SseDecoder,
    pending: &mut std::collections::VecDeque<SseEvent>,
) -> Result<(), SseCapError> {
    for line in lines.flush()? {
        push_decoded(decoder, pending, &line)?;
    }
    if let Some(event) = decoder.flush()? {
        pending.push_back(event);
    }
    Ok(())
}

const fn cap_stream_error<E>(error: SseCapError) -> SseStreamError<E> {
    SseStreamError::Limit(error)
}

/// What one inner poll produced: a terminal item for the outer stream,
/// or a nudge to continue the loop.
enum SourcePoll<E> {
    /// Yield this (error) item now.
    Item(Poll<Option<Result<SseEvent, SseStreamError<E>>>>),
    /// Keep polling.
    Continue,
}

impl<S, E> SseEventStream<S>
where
    S: Stream<Item = Result<bytes::Bytes, E>> + Unpin,
{
    /// Poll the byte source once, decoding chunks and flushing at EOF.
    fn poll_source(&mut self, cx: &mut Context<'_>) -> SourcePoll<E> {
        match Pin::new(&mut self.inner).poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                let failed = decode_chunk(
                    &mut self.lines,
                    &mut self.decoder,
                    &mut self.pending,
                    &chunk,
                )
                .err();
                failed.map_or_else(
                    || SourcePoll::Continue,
                    |error| {
                        self.done = true;
                        SourcePoll::Item(Poll::Ready(Some(Err(cap_stream_error(error)))))
                    },
                )
            }
            Poll::Ready(Some(Err(e))) => {
                self.done = true;
                SourcePoll::Item(Poll::Ready(Some(Err(SseStreamError::Source(e)))))
            }
            Poll::Ready(None) => {
                self.done = true;
                // Lossy line decoding would make a split scalar indistinguishable
                // from a literal replacement character in a clean diagnostic.
                #[cfg(feature = "http")]
                if let Some(chunk) = self.lines.buffer.utf8_chunks().last() {
                    self.eof_tail.extend_from_slice(chunk.invalid());
                }
                let failed =
                    finish_decoder(&mut self.lines, &mut self.decoder, &mut self.pending).err();
                failed.map_or_else(
                    || SourcePoll::Continue,
                    |error| SourcePoll::Item(Poll::Ready(Some(Err(cap_stream_error(error))))),
                )
            }
            Poll::Pending => SourcePoll::Item(Poll::Pending),
        }
    }
}

impl<S, E> Stream for SseEventStream<S>
where
    S: Stream<Item = Result<bytes::Bytes, E>> + Unpin,
    E: std::fmt::Debug,
{
    type Item = Result<SseEvent, SseStreamError<E>>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if let Some(event) = this.pending.pop_front() {
                return Poll::Ready(Some(Ok(event)));
            }
            if this.done {
                return Poll::Ready(None);
            }
            match this.poll_source(cx) {
                SourcePoll::Item(item) => return item,
                SourcePoll::Continue => {}
            }
        }
    }
}

#[cfg(test)]
#[expect(clippy::panic, reason = "test code asserts freely")]
mod tests {
    use super::*;

    /// A 1 MiB line in 4 KiB chunks must cost a linear number of
    /// examined bytes; the pre-fix rescan-from-zero examined quadratically.
    #[test]
    fn decode_is_linear_in_input_size() {
        let mut lines = LineDecoder::default();
        let chunk = vec![b'a'; 4096];
        let chunks = 256; // 1 MiB total
        for _ in 0..chunks {
            let out = lines.decode(&chunk).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(out.len(), 0);
        }
        let out = lines.decode(b"\n").unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(out.len(), 1);
        let input = chunks * 4096 + 1;
        assert!(
            lines.examined <= 2 * input,
            "examined {} bytes for {} input bytes",
            lines.examined,
            input
        );
    }

    #[test]
    fn line_cap_overflows_and_latches() {
        let mut lines = LineDecoder::with_limit(8);
        let out = lines.decode(b"aaaa").unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(out.len(), 0);
        let err = lines.decode(b"aaaaa");
        assert_eq!(
            err,
            Err(SseCapError::LineTooLong { limit: 8 }),
            "9 pending bytes must exceed the cap of 8"
        );
        assert!(
            lines.decode(b"x").is_err(),
            "the decoder stays failed after the cap"
        );
    }

    #[test]
    fn line_cap_counts_a_single_chunk_line() {
        let mut lines = LineDecoder::with_limit(4);
        let err = lines.decode(b"aaaaaa\n");
        assert_eq!(err, Err(SseCapError::LineTooLong { limit: 4 }));
    }

    #[test]
    fn lines_under_the_cap_decode_unchanged() {
        let mut lines = LineDecoder::with_limit(8);
        let out = lines.decode(b"ab\rcd").unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(out, vec!["ab".to_owned()]);
        let tail = lines.decode(b"\nef\n").unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(tail, vec!["cd".to_owned(), "ef".to_owned()]);
    }

    #[test]
    fn event_cap_overflows() {
        let mut decoder = SseDecoder::with_limit(EndOfStream::Flush, 10);
        assert!(
            decoder
                .decode("data: 1234")
                .unwrap_or_else(|e| panic!("{e}"))
                .is_none()
        );
        let err = decoder.decode("data: 5678");
        assert_eq!(err, Err(SseCapError::EventTooLarge { limit: 10 }));
    }

    #[test]
    fn event_cap_counts_each_line_once_per_record() {
        let mut decoder = SseDecoder::with_limit(EndOfStream::Flush, 11);
        assert!(
            decoder
                .decode("data: 1234")
                .unwrap_or_else(|e| panic!("{e}"))
                .is_none()
        );
        assert!(
            decoder
                .decode("")
                .unwrap_or_else(|e| panic!("{e}"))
                .is_some(),
            "dispatch resets the accumulator"
        );
        assert!(
            decoder
                .decode("data: 1234")
                .unwrap_or_else(|e| panic!("{e}"))
                .is_none(),
            "a fresh record starts under the cap again"
        );
    }

    #[test]
    fn stream_ends_after_a_cap_error() {
        use futures::StreamExt;
        let big_line = format!("data: {}\n\n", "x".repeat(32));
        let bytes = big_line.into_bytes();
        let stream =
            futures::stream::iter(vec![Ok::<_, std::io::Error>(bytes::Bytes::from(bytes))]);
        let mut events = SseEventStream::new(stream, EndOfStream::Flush);
        events.lines.max_line_bytes = 8;
        let mut saw = Vec::new();
        futures::executor::block_on(async {
            while let Some(item) = events.next().await {
                saw.push(item.map(|e| e.data));
            }
        });
        assert_eq!(saw.len(), 1, "one error then the stream ends");
        assert!(
            matches!(
                saw.first(),
                Some(Err(SseStreamError::Limit(SseCapError::LineTooLong {
                    limit: 8
                })))
            ),
            "{saw:?}"
        );
    }
}
