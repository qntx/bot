#![forbid(unsafe_code)]
//! `ovo` — the non-interactive coding-agent binary.
//!
//! RPC mode reads session queries, prompts, queue controls and shell commands
//! from stdin and streams events and replies on stdout.
//! In print mode, `ovo` reads a
//! prompt from the command line, piped stdin, and `@file` arguments, drives
//! the configured model with the read/bash/edit/write tools, prints the
//! final assistant text on stdout, and exits nonzero when the request fails.
//! Sessions persist as JSONL under the agent directory and interoperate with
//! pi's session files.

mod app;
mod args;
mod auth;
mod auth_terminal;
mod export;
mod help;
mod import_pi;
mod input;
mod sessions;
#[cfg(feature = "test-faux")]
mod test_faux;

fn main() -> std::process::ExitCode {
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            use std::io::Write as _;
            drop(writeln!(
                std::io::stderr(),
                "failed to start the tokio runtime: {error}"
            ));
            return std::process::ExitCode::from(1);
        }
    };
    runtime.block_on(app::run())
}
