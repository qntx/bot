//! Steering/follow-up queue surface (`agent-session.ts` L2412-L2502,
//! L2656-L2684, L1778-L1784, L2938-L2957).

/// How a queued input was disposed of (`QueuedInputDisposition`).
///
/// `Handled` is unreachable in ovo until extension input handlers land with
/// M5: nothing else consumes input before queueing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum QueueDisposition {
    /// An extension input handler consumed the input.
    Handled,
    /// The input entered the queue.
    Queued,
}

/// Where a prompt submitted mid-run goes (`streamingBehavior`,
/// agent-session.ts L2229-L2234).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StreamingBehavior {
    /// Interrupt after the current turn's tool calls, before the next
    /// model call.
    Steer,
    /// Run after the agent finishes its current work.
    FollowUp,
}

/// What `steer`/`follow_up` can fail with.
///
/// No variant is constructible in ovo yet: upstream's only failure is the
/// extension-command rejection (agent-session.ts `_throwIfExtensionCommand`
/// L2518-L2531), and extension commands arrive with M5. The type exists so
/// that landing them does not break the signature.
#[derive(Clone, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum QueueError {
    /// The text is a registered extension command, which cannot be queued.
    #[error(
        "Extension command \"/{0}\" cannot be queued. Use prompt() or execute the command when not streaming."
    )]
    ExtensionCommand(String),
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
