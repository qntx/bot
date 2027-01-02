//! Isolated `--export <input> [output]` CLI execution path.

use std::path::Path;
use std::process::ExitCode;

use crate::app::{stderr_line, stdout_write};

/// Export a session JSONL file to standalone HTML without starting an agent session.
pub(crate) fn run(input: &str, output: Option<&str>, cwd: &Path) -> ExitCode {
    match ovo_harness::export::export_from_file(Path::new(input), output.map(Path::new), cwd) {
        Ok(path) => {
            stdout_write(&format!("Exported to: {}\n", path.display()));
            ExitCode::SUCCESS
        }
        Err(error) => {
            stderr_line(&format!("Error: {error}"));
            ExitCode::from(1)
        }
    }
}
