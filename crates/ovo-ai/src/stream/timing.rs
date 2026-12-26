//! Creation timing for nested assistant-response streams.

use std::time::Instant;

use super::accumulator::wall_ms;

/// The creation times of a stream and each lazy wrapper around it.
///
/// Deferred providers share one terminal message between fetches. When that
/// message is timestamped between two wrapper layers, pi's object mutation
/// rule must choose the innermost stream that already existed: before the
/// inner stream existed it is the outer stream's duration, after the inner
/// stream existed it is the inner stream's duration. If the timestamp
/// predates every layer there is no duration.
#[derive(Clone, Debug)]
pub struct StreamTimingChain {
    starts: Vec<StreamStart>,
}

#[derive(Clone, Copy, Debug)]
struct StreamStart {
    wall_ms: i64,
    started: Instant,
}

impl StreamStart {
    fn now() -> Self {
        Self {
            wall_ms: wall_ms(),
            started: Instant::now(),
        }
    }

    fn elapsed_ms(self) -> u64 {
        u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

impl StreamTimingChain {
    /// Start timing the caller-visible outermost stream.
    #[must_use]
    pub fn new() -> Self {
        Self {
            starts: vec![StreamStart::now()],
        }
    }

    /// Add the creation time of one stream nested inside the current chain.
    #[must_use]
    pub fn nested(&self) -> Self {
        let mut nested = self.clone();
        nested.starts.push(StreamStart::now());
        nested
    }

    /// Measure a terminal timestamp against the innermost layer that already
    /// existed at that timestamp; `None` means it predates every layer.
    #[must_use]
    pub fn duration_ms(&self, timestamp: i64) -> Option<u64> {
        self.starts.iter().rev().find_map(|start| {
            if timestamp >= start.wall_ms {
                Some(start.elapsed_ms())
            } else {
                None
            }
        })
    }
}

impl Default for StreamTimingChain {
    fn default() -> Self {
        Self::new()
    }
}
