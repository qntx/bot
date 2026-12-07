//! Shared helpers for the search tools.

#![expect(
    clippy::map_unwrap_or,
    reason = "a missing PATH means the same empty lookup list as upstream commandExists failure"
)]
#![expect(
    clippy::redundant_clone,
    reason = "the fd primary/alternate name list keeps both owned names explicit"
)]
#![expect(
    clippy::cast_possible_truncation,
    reason = "limits are explicitly clamped to the usize range before conversion"
)]
#![expect(
    clippy::cast_sign_loss,
    reason = "limit conversion is guarded by max(1) before conversion"
)]
#![expect(
    clippy::excessive_nesting,
    reason = "fd/fdfind lookup keeps upstream's small nested binary-name fallback in one loop"
)]

use std::path::{Path, PathBuf};

use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::exec::{EnvBase, ExecEnv, ExecEvent, ExecExit, ExecPolicy, ExecRequest};
use crate::{ExecCommand, ExecError, ToolContext};

pub(crate) fn env_path_entries(base: &EnvBase) -> Vec<PathBuf> {
    let entries = match base {
        EnvBase::Inherit => std::env::vars_os().collect::<Vec<_>>(),
        EnvBase::Explicit(entries) => entries.clone(),
    };
    let delimiter = if cfg!(windows) { b';' } else { b':' };
    entries
        .iter()
        .find(|(key, _)| key.to_string_lossy().eq_ignore_ascii_case("path"))
        .map(|(_, value)| {
            value
                .to_string_lossy()
                .split(delimiter as char)
                .filter(|part| !part.is_empty())
                .map(PathBuf::from)
                .collect()
        })
        .unwrap_or_default()
}

fn executable_name(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_owned()
    }
}

fn exists(path: &Path) -> bool {
    path.is_file()
}

/// Locate rg/fd in the agent bin directory, then in the environment PATH.
pub(crate) fn find_tool(context: &ToolContext, tool: &str) -> Option<PathBuf> {
    let primary = executable_name(tool);
    if let Some(bin) = &context.bin_dir {
        let local = bin.join(&primary);
        if exists(&local) {
            return Some(local);
        }
    }
    let names: Vec<String> = if tool == "fd" {
        vec![primary.clone(), executable_name("fdfind")]
    } else {
        vec![primary]
    };
    for directory in env_path_entries(&context.env_base) {
        for name in &names {
            let candidate = directory.join(name);
            if exists(&candidate) {
                return Some(PathBuf::from(
                    if tool == "fd" && name.starts_with("fdfind") {
                        "fdfind"
                    } else {
                        tool
                    },
                ));
            }
        }
    }
    None
}

pub(crate) fn child_env(context: &ToolContext) -> ExecEnv {
    ExecEnv {
        base: context.env_base.clone(),
        path_prepend: context.bin_dir.clone(),
        remove: Vec::new(),
        set: Vec::new(),
    }
}

pub(crate) async fn run_program(
    context: &ToolContext,
    program: PathBuf,
    args: Vec<String>,
    cwd: PathBuf,
    caller_signal: CancellationToken,
    on_stdout_line: impl FnMut(Vec<u8>),
) -> Result<(i32, String), String> {
    run_program_killable(
        context,
        program,
        args,
        cwd,
        caller_signal,
        on_stdout_line,
        || false,
    )
    .await
}

/// Run a program and process stdout lines as they arrive.
pub(crate) async fn run_program_killable(
    context: &ToolContext,
    program: PathBuf,
    args: Vec<String>,
    cwd: PathBuf,
    caller_signal: CancellationToken,
    mut on_stdout_line: impl FnMut(Vec<u8>),
    mut should_stop: impl FnMut() -> bool,
) -> Result<(i32, String), String> {
    use futures::StreamExt as _;

    let exec_signal = CancellationToken::new();
    let request = ExecRequest::new(
        ExecCommand::Program { program, args },
        ExecPolicy {
            env: child_env(context),
            timeout: None,
            output: crate::OutputPolicy::default(),
            kill: crate::KillPolicy::ProcessTree,
            ..ExecPolicy::new(cwd)
        },
        exec_signal.clone(),
    );
    let mut run = context.executor.exec(request);
    let mut pending = Vec::<u8>::new();
    let mut stderr = Vec::<u8>::new();
    let mut stopped = false;
    let exit = loop {
        tokio::select! {
            item = run.next() => {
                match item {
                    Some(ExecEvent::Output(bytes)) => {
                        pending.extend_from_slice(&bytes);
                        while let Some(index) = pending.iter().position(|byte| *byte == b'\n') {
                            let mut line = pending.drain(..=index).collect::<Vec<_>>();
                            if line.last() == Some(&b'\n') { line.pop(); }
                            on_stdout_line(line);
                        }
                        if !stopped && should_stop() {
                            stopped = true;
                            exec_signal.cancel();
                        }
                    }
                    Some(ExecEvent::Stderr(bytes)) => stderr.extend_from_slice(&bytes),
                    Some(ExecEvent::Exit(result)) => break result,
                    None => break Err(ExecError::Backend(String::from("executor ended without an exit"))),
                }
            }
            () = caller_signal.cancelled(), if !caller_signal.is_cancelled() => {
                exec_signal.cancel();
            }
        }
    };
    if !pending.is_empty() {
        on_stdout_line(pending);
    }
    if caller_signal.is_cancelled() {
        return Err(String::from("Operation aborted"));
    }
    match exit {
        Ok(ExecExit { code }) => Ok((
            code.unwrap_or(1),
            String::from_utf8_lossy(&stderr).into_owned(),
        )),
        Err(ExecError::Aborted) if stopped => {
            Ok((0, String::from_utf8_lossy(&stderr).into_owned()))
        }
        Err(ExecError::Aborted) => Err(String::from("Operation aborted")),
        Err(error) => Err(error.to_string()),
    }
}

pub(crate) fn js_trim(text: &str) -> &str {
    text.trim_matches(char::is_whitespace)
}

pub(crate) fn value_string(params: &Value, key: &str) -> Option<String> {
    params.get(key).and_then(Value::as_str).map(str::to_owned)
}

pub(crate) fn value_bool(params: &Value, key: &str) -> bool {
    params.get(key).and_then(Value::as_bool) == Some(true)
}

pub(crate) fn value_number(params: &Value, key: &str) -> Option<f64> {
    params.get(key).and_then(Value::as_f64)
}

pub(crate) fn effective_limit(value: Option<f64>, default: usize) -> usize {
    value.map_or(default, |number| {
        if number.is_finite() {
            number.floor().max(1.0).min(usize::MAX as f64) as usize
        } else {
            usize::MAX
        }
    })
}

pub(crate) fn resolve_tool_path(
    context: &ToolContext,
    path: Option<&str>,
) -> Result<String, String> {
    let home = context
        .home_dir
        .as_ref()
        .map(|home| home.to_string_lossy().into_owned());
    crate::resolve_to_cwd(
        path.unwrap_or("."),
        &context.cwd.to_string_lossy(),
        home.as_deref(),
    )
    .map_err(|error| error.to_string())
}

pub(crate) fn path_is_absolute(path: &str) -> bool {
    Path::new(path).is_absolute()
}

pub(crate) fn details_with(entries: Vec<(&str, Value)>) -> Option<Value> {
    let object = entries
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value))
        .collect::<serde_json::Map<_, _>>();
    (!object.is_empty()).then_some(Value::Object(object))
}

pub(crate) fn escape_fd_root(root: &str) -> String {
    let trimmed = root.trim_end_matches('/');
    let mut out = String::new();
    for ch in trimmed.chars() {
        if matches!(ch, '\\' | '*' | '?' | '[' | ']' | '{' | '}') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}
