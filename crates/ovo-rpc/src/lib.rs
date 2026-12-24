//! Print and event-stream modes downstream of the ovo harness.
//!
//! The crate owns the non-interactive prompt loop and typed JSON event
//! projection. It does not assemble sessions (that is `ovo-host`) and does
//! not spawn transport processes.

#![forbid(unsafe_code)]

pub mod output;
pub mod print;

pub use print::{
    PrintMode, PrintModeInput, PrintOutcome, PrintPrompt, PrintStreams, run_print_mode,
};
