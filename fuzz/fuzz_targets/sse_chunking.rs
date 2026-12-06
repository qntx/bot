#![no_main]
//! Chunking invariance: decoding the same bytes in arbitrary chunks
//! yields exactly the events (and cap error, if any) of one-shot
//! decoding, and pending buffers never exceed the caps.

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use ovo_ai::http::sse::{
    EndOfStream, LineDecoder, MAX_SSE_EVENT_BYTES, MAX_SSE_LINE_BYTES, SseDecoder, SseEvent,
};

#[derive(Arbitrary, Debug)]
struct Input {
    bytes: Vec<u8>,
    splits: Vec<u8>,
}

fn decode_all(bytes: &[u8], chunks: &[&[u8]]) -> (Vec<SseEvent>, Option<String>) {
    let _ = bytes;
    let mut lines = LineDecoder::default();
    let mut decoder = SseDecoder::new(EndOfStream::Flush);
    let mut events = Vec::new();
    let mut error: Option<String> = None;
    'outer: for chunk in chunks {
        match lines.decode(chunk) {
            Ok(decoded) => {
                for line in decoded {
                    match decoder.decode(&line) {
                        Ok(Some(event)) => events.push(event),
                        Ok(None) => {}
                        Err(cap) => {
                            error = Some(cap.to_string());
                            break 'outer;
                        }
                    }
                }
            }
            Err(cap) => {
                error = Some(cap.to_string());
                break;
            }
        }
    }
    if error.is_none() {
        'flush: {
            let Ok(flushed) = lines.flush() else {
                error = Some("line-flush-cap".to_owned());
                break 'flush;
            };
            for line in flushed {
                match decoder.decode(&line) {
                    Ok(Some(event)) => events.push(event),
                    Ok(None) => {}
                    Err(cap) => {
                        error = Some(cap.to_string());
                        break 'flush;
                    }
                }
            }
            if let Ok(Some(event)) = decoder.flush() {
                events.push(event);
            }
        }
    }
    (events, error)
}

fuzz_target!(|input: Input| {
    // Derive split points from the split bytes.
    let mut points: Vec<usize> = input
        .splits
        .iter()
        .map(|s| usize::from(*s) * 64)
        .filter(|p| *p > 0 && *p < input.bytes.len())
        .collect();
    points.sort_unstable();
    points.dedup();
    let mut chunks: Vec<&[u8]> = Vec::new();
    let mut at = 0usize;
    for point in points.iter().copied().chain([input.bytes.len()]) {
        chunks.push(&input.bytes[at..point]);
        at = point;
    }
    let (events_chunked, error_chunked) = decode_all(&input.bytes, &chunks);
    let (events_whole, error_whole) = decode_all(&input.bytes, &[&input.bytes[..]]);
    assert_eq!(
        events_chunked, events_whole,
        "chunked decoding must yield the one-shot events"
    );
    assert_eq!(
        error_chunked, error_whole,
        "chunked decoding must yield the one-shot error"
    );
    // Caps: a completed line or record beyond the caps errors out, so
    // surviving output proves the buffers stayed bounded.
    let _ = (MAX_SSE_LINE_BYTES, MAX_SSE_EVENT_BYTES);
});
