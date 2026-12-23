//! `ovo import-pi` — one-way import of a pi agent directory (CLI-IMPORT-PI).
//! Never overwrites: existing destination files are skipped. Not imported
//! (by design, the walk covers only the five entries below): `auth.json`
//! (log in again), `trust.json`, extensions and packages, themes, and
//! project `.pi/` directories.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use ovo_host::home_dir;
use serde_json::Value;

use crate::app::{stderr_line, stdout_write};

/// Entry point; `import-pi` takes no options — unknown options print the
/// parser's `Unknown option: <arg>`, anything else a short usage.
pub(crate) fn run(argv: &[String], agent: &ovo_config::AgentDir) -> ExitCode {
    if let Some(arg) = argv.first() {
        if arg.starts_with('-') {
            stderr_line(&format!("Unknown option: {arg}"));
        } else {
            stderr_line("Usage: ovo import-pi");
        }
        return ExitCode::from(1);
    }
    let home = home_dir();
    let source = match std::env::var("PI_CODING_AGENT_DIR") {
        Ok(dir) if !dir.is_empty() => ovo_config::paths::normalize(&dir, &home),
        _ => home.join(".pi").join("agent"),
    };
    if !source.is_dir() {
        stderr_line(&format!("No pi agent directory at {}", source.display()));
        return ExitCode::from(1);
    }
    let destination = agent.path();
    let mut outcome = ImportOutcome::default();
    for entry in [
        "settings.json",
        "models.json",
        "prompts",
        "sessions",
        "skills",
    ] {
        walk(&source.join(entry), &source, destination, &mut outcome);
    }
    stdout_write(&outcome.lines.concat());
    if outcome.failed {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

/// The walk's accumulated output: the imported/skipped lines and whether
/// any failure was reported.
#[derive(Default)]
struct ImportOutcome {
    lines: Vec<String>,
    failed: bool,
}

impl ImportOutcome {
    fn push(&mut self, line: String) {
        self.lines.push(line);
    }

    fn report_failure(&mut self, relative: &str, error: &impl std::fmt::Display) {
        stderr_line(&format!("Failed: {relative}: {error}"));
        self.failed = true;
    }
}

/// Walk one entry; directories recurse with entries sorted by name.
fn walk(path: &Path, source: &Path, destination: &Path, outcome: &mut ImportOutcome) {
    let relative = relative_path(path, source);
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        // A missing entry (above all the missing top-level entries of a
        // fresh pi directory) is not a failure; any other error is.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
        Err(error) => {
            outcome.report_failure(&relative, &error);
            return;
        }
    };
    if meta.file_type().is_symlink() {
        outcome.push(format!("Skipped {relative} (symlink)\n"));
        return;
    }
    if meta.is_dir() {
        let entries = match std::fs::read_dir(path) {
            Ok(entries) => entries,
            Err(error) => {
                outcome.report_failure(&relative, &error);
                return;
            }
        };
        let mut names: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
        names.sort();
        for child in names {
            walk(&child, source, destination, outcome);
        }
        return;
    }
    if !meta.is_file() {
        return;
    }
    import_file(path, &relative, source, destination, outcome);
}

/// The `/`-separated path relative to the source root.
fn relative_path(path: &Path, source: &Path) -> String {
    path.strip_prefix(source)
        .unwrap_or(path)
        .components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

fn import_file(
    path: &Path,
    relative: &str,
    source: &Path,
    destination: &Path,
    outcome: &mut ImportOutcome,
) {
    let target = destination.join(relative.replace('/', std::path::MAIN_SEPARATOR_STR));
    if target.exists() {
        outcome.push(format!("Skipped {relative} (already exists)\n"));
        return;
    }
    let Some(bytes) = import_bytes(path, relative, source, destination, outcome) else {
        return;
    };
    let write = (|| -> std::io::Result<()> {
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        // create-new: an existing destination is never overwritten even
        // when it appears after the existence check.
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&target)?;
        std::io::Write::write_all(&mut file, &bytes)?;
        Ok(())
    })();
    match write {
        Ok(()) => outcome.push(format!("Imported {relative}\n")),
        Err(error) => {
            if error.kind() == std::io::ErrorKind::AlreadyExists {
                outcome.push(format!("Skipped {relative} (already exists)\n"));
            } else {
                outcome.report_failure(relative, &error);
            }
        }
    }
}

/// The bytes to write for one source file; `None` skips the file (the
/// failure, if any, already reported).
fn import_bytes(
    path: &Path,
    relative: &str,
    source: &Path,
    destination: &Path,
    outcome: &mut ImportOutcome,
) -> Option<Vec<u8>> {
    if relative == "settings.json" {
        return settings_bytes(path, relative, outcome);
    }
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) => {
            outcome.report_failure(relative, &error);
            return None;
        }
    };
    #[expect(
        clippy::case_sensitive_file_extension_comparisons,
        reason = "only lowercase .jsonl is a session file, like upstream's suffix checks"
    )]
    let is_session = relative.starts_with("sessions/") && relative.ends_with(".jsonl");
    if is_session {
        let sessions_source = source.join("sessions");
        let sessions_destination = destination.join("sessions");
        if let Some(rewritten) =
            ovo_session::retarget_parent_session(&bytes, &sessions_source, &sessions_destination)
        {
            return Some(rewritten);
        }
    }
    Some(bytes)
}

/// Migrated legacy settings as `JSON.stringify(value, null, 2)` bytes.
fn settings_bytes(path: &Path, relative: &str, outcome: &mut ImportOutcome) -> Option<Vec<u8>> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) => {
            outcome.report_failure(relative, &error);
            return None;
        }
    };
    let mut document = match ovo_ai::json::from_str::<Value>(&text) {
        Ok(Value::Object(object)) => object,
        Ok(_) => {
            stderr_line("Failed: settings.json: not an object");
            outcome.failed = true;
            return None;
        }
        Err(error) => {
            stderr_line(&format!("Failed: settings.json: {error}"));
            outcome.failed = true;
            return None;
        }
    };
    ovo_config::settings::migrate_legacy_settings(&mut document);
    match ovo_ai::json::to_string_pretty(&Value::Object(document)) {
        Ok(pretty) => Some(pretty.into_bytes()),
        Err(error) => {
            outcome.report_failure(relative, &error);
            None
        }
    }
}
