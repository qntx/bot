//! Print, RPC and event-stream modes downstream of the ovo harness.
//!
//! The crate owns the non-interactive prompt loop and typed JSON event
//! projection. It does not assemble sessions (that is `ovo-host`) and does
//! not spawn transport processes.

#![forbid(unsafe_code)]

mod event_json;
pub mod jsonl;
mod output;
mod print;
mod protocol;
pub mod rpc;
#[cfg(test)]
mod testutil;

pub use event_json::{JsonEventError, JsonSessionEvent, to_json_event};
pub use print::{
    ForceExit, PrintMode, PrintModeInput, PrintOutcome, PrintPrompt, PrintStreams, run_print_mode,
};
