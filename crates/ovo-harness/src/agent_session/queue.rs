// Ported from earendil-works/pi packages/coding-agent/src/core/agent-session.ts (MIT).
//! Steering/follow-up queue surface (`agent-session.ts` L2412-L2502,
//! L2656-L2684, L1778-L1784, L2938-L2957).

/// Where a prompt submitted mid-run goes (`streamingBehavior`,
/// agent-session.ts L2229-L2234).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum StreamingBehavior {
    /// Interrupt after the current turn's tool calls, before the next
    /// model call.
    Steer,
    /// Run after the agent finishes its current work.
    FollowUp,
}

/// The queue contents `clear_queue` returned before clearing
/// (agent-session.ts L2656-L2664).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ClearedQueues {
    /// Steering message texts in queue order.
    pub steering: Vec<String>,
    /// Follow-up message texts in queue order.
    pub follow_up: Vec<String>,
}
