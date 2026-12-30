// Ported from earendil-works/pi packages/coding-agent/src/modes/interactive/components/session-selector.ts (MIT).
//! `ovo sessions list|delete` — session file management (CLI-SESSIONS).
//! Delete verifies one session before dispatch. Only a missing `trash`
//! executable permits permanent deletion.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

use ovo_host::{custom_session_dir, load_startup_settings, resolve_session_arg};
use ovo_session::{SessionInfo, SessionStore, SystemSources};

use crate::app::{stderr_line, stdout_write};

const USAGE: &str = "Usage: ovo sessions <list|delete> [options]";

/// Entry point: `argv` are the arguments after `sessions`.
pub(crate) fn run(argv: &[String], agent: &ovo_config::AgentDir, cwd: &Path) -> ExitCode {
    let Some(action) = argv.first() else {
        stderr_line(USAGE);
        return ExitCode::from(1);
    };
    let rest = argv.get(1..).unwrap_or(&[]);
    match action.as_str() {
        "list" => list(rest, agent, cwd),
        "delete" => delete(rest, agent, cwd),
        _ => {
            stderr_line(USAGE);
            ExitCode::from(1)
        }
    }
}

/// The store plus the startup settings loaded exactly like the print
/// path's (the shared bootstrap-trust → policy → trusted-load sequence);
/// `custom` is the `--session-dir`/env/setting session directory.
struct SessionContext {
    store: SessionStore,
    custom: Option<PathBuf>,
    cwd_string: String,
}

fn session_context(
    agent: &ovo_config::AgentDir,
    cwd: &Path,
    session_dir_flag: Option<&str>,
) -> Result<SessionContext, ExitCode> {
    let store = SessionStore::new(agent.path(), std::sync::Arc::new(SystemSources));
    let startup = load_startup_settings(agent, cwd, None).map_err(|error| {
        stderr_line(&format!("Error: {error}"));
        ExitCode::from(1)
    })?;
    let custom = custom_session_dir(session_dir_flag, &startup.settings, cwd);
    Ok(SessionContext {
        store,
        custom,
        cwd_string: cwd.to_string_lossy().into_owned(),
    })
}

struct ListOptions {
    all: bool,
    session_dir: Option<String>,
    positional: Vec<String>,
}

/// Parse the shared `--all`/`--session-dir` surface; unknown options print
/// the parser's `Unknown option: <arg>` and exit 1.
fn parse_list_options(argv: &[String]) -> Result<ListOptions, String> {
    let mut options = ListOptions {
        all: false,
        session_dir: None,
        positional: Vec::new(),
    };
    let mut iter = argv.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--all" => options.all = true,
            "--session-dir" => {
                let Some(value) = iter.next() else {
                    return Err("--session-dir requires a value".to_owned());
                };
                options.session_dir = Some(value.clone());
            }
            _ if arg.starts_with('-') => {
                return Err(format!("Unknown option: {arg}"));
            }
            _ => options.positional.push(arg.clone()),
        }
    }
    Ok(options)
}

fn list(argv: &[String], agent: &ovo_config::AgentDir, cwd: &Path) -> ExitCode {
    let options = match parse_list_options(argv) {
        Ok(options) => options,
        Err(error) => {
            stderr_line(&error);
            return ExitCode::from(1);
        }
    };
    if !options.positional.is_empty() {
        stderr_line(USAGE);
        return ExitCode::from(1);
    }
    let context = match session_context(agent, cwd, options.session_dir.as_deref()) {
        Ok(context) => context,
        Err(code) => return code,
    };
    let sessions = if options.all {
        // `listAll(sessionDir?)`: the custom directory only when one was
        // given by flag, env, or setting.
        context
            .store
            .list_all(context.custom.as_deref(), None)
            .unwrap_or_default()
    } else {
        let dir = context
            .custom
            .or_else(|| context.store.default_session_dir(&context.cwd_string).ok());
        context
            .store
            .list(&context.cwd_string, dir.as_deref(), None)
            .unwrap_or_default()
    };
    let mut out = String::new();
    for session in &sessions {
        out.push_str(&line(session, options.all));
    }
    stdout_write(&out);
    ExitCode::SUCCESS
}

fn line(session: &SessionInfo, with_cwd: bool) -> String {
    let raw_title = session.name.as_deref().unwrap_or(&session.first_message);
    let normalized: String = raw_title
        .chars()
        .map(|c| {
            if c <= '\u{1f}' || c == '\u{7f}' {
                ' '
            } else {
                c
            }
        })
        .collect();
    let trimmed = ovo_ai::text::js_trim(&normalized);
    let cwd_column = if with_cwd {
        format!("{}\t", session.cwd)
    } else {
        String::new()
    };
    format!(
        "{}\t{}\t{}\t{cwd_column}{trimmed}\n",
        session.path.display(),
        ovo_session::to_iso_string(session.modified),
        session.message_count,
    )
}

fn delete(argv: &[String], agent: &ovo_config::AgentDir, cwd: &Path) -> ExitCode {
    let mut target = None;
    let mut session_dir = None;
    let mut iter = argv.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--session-dir" => {
                let Some(value) = iter.next() else {
                    stderr_line("--session-dir requires a value");
                    return ExitCode::from(1);
                };
                session_dir = Some(value.as_str());
            }
            _ if arg.starts_with('-') => {
                stderr_line(&format!("Unknown option: {arg}"));
                return ExitCode::from(1);
            }
            _ if target.is_none() && !arg.is_empty() => target = Some(arg.as_str()),
            _ => {
                stderr_line(USAGE);
                return ExitCode::from(1);
            }
        }
    }
    let Some(target) = target else {
        stderr_line(USAGE);
        return ExitCode::from(1);
    };
    let context = match session_context(agent, cwd, session_dir) {
        Ok(context) => context,
        Err(code) => return code,
    };
    let dir = context
        .custom
        .or_else(|| context.store.default_session_dir(&context.cwd_string).ok());
    // A session of another project is a valid delete target.
    let resolved =
        match resolve_session_arg(&context.store, &context.cwd_string, dir.as_deref(), target) {
            Ok(resolved) => resolved,
            Err(error) => {
                stderr_line(&error);
                return ExitCode::from(1);
            }
        };
    match delete_file(&resolved.path) {
        Ok(message) => {
            stdout_write(message);
            ExitCode::SUCCESS
        }
        Err(error) => {
            stderr_line(&format!("Failed to delete: {error}"));
            ExitCode::from(1)
        }
    }
}

fn delete_file(path: &Path) -> Result<&'static str, String> {
    let metadata = match path.symlink_metadata() {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok("Session already absent\n"),
        Err(error) => return Err(format!("{}: {error}", path.display())),
    };
    if !metadata.is_file()
        || !ovo_session::has_session_header(path)
            .map_err(|error| format!("{}: {error}", path.display()))?
    {
        return Err(format!("Not a session file: {}", path.display()));
    }
    let mut command = Command::new("trash");
    if path.as_os_str().as_encoded_bytes().starts_with(b"-") {
        command.arg("--");
    }
    let spawned = command
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn();
    let child = match spawned {
        Ok(child) => child,
        Err(error) if error.kind() == ErrorKind::NotFound && trash_missing() => {
            std::fs::remove_file(path).map_err(|unlink| {
                let detail =
                    ovo_tools::fs_error_with_path(&unlink, "unlink", &path.to_string_lossy());
                format!("{detail} (trash: {error})")
            })?;
            return Ok("Session deleted\n");
        }
        Err(error) => return Err(format!("trash: {error}")),
    };
    let output = child
        .wait_with_output()
        .map_err(|error| format!("trash: {error}"))?;
    if output.status.success() {
        return Ok("Session moved to trash\n");
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let hint = ovo_ai::text::js_trim(&stderr).lines().next().map_or_else(
        || output.status.to_string(),
        |line| ovo_ai::text::js_slice(line, 0, 200).to_owned(),
    );
    Err(format!("trash: {hint}"))
}

// ENOENT can also mean that an installed script's interpreter is missing.
fn trash_missing() -> bool {
    let name = format!("trash{}", std::env::consts::EXE_SUFFIX);
    std::env::var_os("PATH").is_some_and(|paths| {
        std::env::split_paths(&paths).all(|dir| {
            dir.join(&name)
                .symlink_metadata()
                .is_err_and(|e| e.kind() == ErrorKind::NotFound)
        })
    })
}
