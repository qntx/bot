// Ported from earendil-works/pi packages/coding-agent/src/utils/tools-manager.ts (MIT).
//! Shared helpers for the search tools.

use std::path::{Path, PathBuf};

pub(crate) use ovo_ai::text::js_trim;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::exec::{EnvBase, ExecEnv, ExecEvent, ExecExit, ExecPolicy, ExecRequest};
use crate::{ExecCommand, ExecError, ToolContext};

/// Path-module flavor used by search result relativization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PathFlavor {
    Posix,
    Win32,
}

fn split_flavor(path: &str, flavor: PathFlavor) -> Vec<&str> {
    match flavor {
        PathFlavor::Posix => path.split('/').filter(|part| !part.is_empty()).collect(),
        PathFlavor::Win32 => path
            .split(['\\', '/'])
            .filter(|part| !part.is_empty())
            .collect(),
    }
}

fn win32_drive(path: &str) -> u8 {
    let bytes = path.as_bytes();
    if let (Some(&first), Some(&b':')) = (bytes.first(), bytes.get(1))
        && first.is_ascii_alphabetic()
    {
        first.to_ascii_lowercase()
    } else {
        0
    }
}

/// Compute a relative slash-separated path in O(depth).
pub(crate) fn relative_path(from: &str, to: &str, flavor: PathFlavor) -> String {
    if flavor == PathFlavor::Win32 && win32_drive(from) != win32_drive(to) {
        return to.replace('\\', "/");
    }
    let from_parts = split_flavor(from, flavor);
    let to_parts = split_flavor(to, flavor);
    let common = from_parts
        .iter()
        .zip(&to_parts)
        .take_while(|(left, right)| match flavor {
            PathFlavor::Posix => left == right,
            PathFlavor::Win32 => left.eq_ignore_ascii_case(right),
        })
        .count();
    let ups = from_parts.len().saturating_sub(common);
    let tail = to_parts.get(common..).unwrap_or_default();
    let mut parts = Vec::with_capacity(ups + tail.len());
    parts.extend(std::iter::repeat_n("..", ups));
    parts.extend_from_slice(tail);
    parts.join("/")
}

pub(crate) fn env_path_entries(base: &EnvBase) -> Vec<PathBuf> {
    let entries = match base {
        EnvBase::Inherit => std::env::vars_os().collect::<Vec<_>>(),
        EnvBase::Explicit(entries) => entries.clone(),
    };
    let delimiter = if cfg!(windows) { b';' } else { b':' };
    entries
        .iter()
        .find(|(key, _)| key.to_string_lossy().eq_ignore_ascii_case("path"))
        .map_or_else(Vec::new, |(_, value)| {
            value
                .to_string_lossy()
                .split(delimiter as char)
                .filter(|part| !part.is_empty())
                .map(PathBuf::from)
                .collect()
        })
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
    let alternate = (tool == "fd").then(|| executable_name("fdfind"));
    for directory in env_path_entries(&context.env_base) {
        if exists(&directory.join(&primary)) {
            return Some(PathBuf::from(tool));
        }
        if let Some(alt) = &alternate
            && exists(&directory.join(alt))
        {
            return Some(PathBuf::from("fdfind"));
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

fn drain_lines(pending: &mut Vec<u8>, on_stdout_line: &mut impl FnMut(&[u8]) -> bool) -> bool {
    let mut offset = 0usize;
    let mut stop = false;
    while let Some(rest) = pending.get(offset..)
        && let Some(rel) = rest.iter().position(|&byte| byte == b'\n')
    {
        offset += rel + 1;
        if !stop
            && let Some(line) = rest.get(..rel)
            && on_stdout_line(line)
        {
            stop = true;
        }
    }
    if offset > 0 {
        pending.drain(..offset);
    }
    stop
}

/// Run a program and process stdout lines as they arrive.
///
/// Returning `true` from `on_stdout_line` stops delivering further lines and
/// cancels the child process while draining remaining output until exit.
pub(crate) async fn run_program_killable(
    context: &ToolContext,
    program: PathBuf,
    args: Vec<String>,
    cwd: PathBuf,
    caller_signal: CancellationToken,
    mut on_stdout_line: impl FnMut(&[u8]) -> bool,
) -> Result<(i32, String), String> {
    use futures::StreamExt as _;

    let exec_signal = caller_signal.child_token();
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
    if exec_signal.is_cancelled() {
        return Err(String::from("Operation aborted"));
    }
    let mut run = context.executor.exec(request);
    let mut pending = Vec::<u8>::new();
    let mut stderr = Vec::<u8>::new();
    let mut stopped = false;
    let exit = loop {
        match run.next().await {
            Some(ExecEvent::Output(bytes)) if !stopped => {
                pending.extend_from_slice(&bytes);
                if drain_lines(&mut pending, &mut on_stdout_line) {
                    stopped = true;
                    pending.clear();
                    exec_signal.cancel();
                }
            }
            Some(ExecEvent::Output(_)) => {}
            Some(ExecEvent::Stderr(bytes)) => stderr.extend_from_slice(&bytes),
            Some(ExecEvent::Exit(result)) => break result,
            None => {
                break Err(ExecError::Backend(String::from(
                    "executor ended without an exit",
                )));
            }
        }
    };
    if !stopped && !pending.is_empty() {
        let _ = on_stdout_line(&pending);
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

pub(crate) fn value_string(params: &Value, key: &str) -> Option<String> {
    params.get(key).and_then(Value::as_str).map(str::to_owned)
}

pub(crate) fn value_bool(params: &Value, key: &str) -> bool {
    params.get(key).and_then(Value::as_bool) == Some(true)
}

pub(crate) fn value_number(params: &Value, key: &str) -> Option<f64> {
    params.get(key).and_then(Value::as_f64)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "limits are explicitly clamped to [1.0, usize::MAX] before conversion"
)]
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use bytes::Bytes;
    use futures::StreamExt as _;
    use futures::future::BoxFuture;

    use super::*;
    use crate::exec::{ExecRun, Executor, StdioRun};

    struct ChunkExecutor {
        chunks: Vec<&'static [u8]>,
        cancelled: Arc<AtomicBool>,
        abort_on_cancel: bool,
    }

    fn map_chunk_event(
        event: ExecEvent,
        signal: &CancellationToken,
        cancelled: &AtomicBool,
        abort_on_cancel: bool,
    ) -> ExecEvent {
        if signal.is_cancelled() {
            cancelled.store(true, Ordering::SeqCst);
            if abort_on_cancel && matches!(event, ExecEvent::Exit(_)) {
                return ExecEvent::Exit(Err(ExecError::Aborted));
            }
        }
        event
    }

    impl Executor for ChunkExecutor {
        fn open_stdio(&self, _: ExecRequest) -> BoxFuture<'static, Result<StdioRun, ExecError>> {
            Box::pin(async { Err(ExecError::Backend(String::from("unsupported"))) })
        }

        fn exec(&self, request: ExecRequest) -> ExecRun {
            let mut events = self
                .chunks
                .iter()
                .map(|chunk| ExecEvent::Output(Bytes::from_static(chunk)))
                .collect::<Vec<_>>();
            let signal = request.signal;
            let cancelled = Arc::clone(&self.cancelled);
            let abort_on_cancel = self.abort_on_cancel;
            events.push(ExecEvent::Exit(Ok(ExecExit::new(Some(0)))));
            futures::stream::iter(events)
                .map(move |event| map_chunk_event(event, &signal, &cancelled, abort_on_cancel))
                .boxed()
        }
    }

    #[tokio::test]
    async fn run_program_killable_frames_lines_and_stops_early() {
        let temp = tempfile::tempdir().expect("tempdir");
        let cancelled = Arc::new(AtomicBool::new(false));
        let executor = Arc::new(ChunkExecutor {
            chunks: vec![b"first\nsec", b"ond\nstop\nafter\n", b"ignored"],
            cancelled: Arc::clone(&cancelled),
            abort_on_cancel: true,
        });
        let context = ToolContext::new(temp.path().to_path_buf(), executor).expect("context");
        let mut lines = Vec::new();
        let (code, stderr) = run_program_killable(
            &context,
            PathBuf::from("mock"),
            Vec::new(),
            temp.path().to_path_buf(),
            CancellationToken::new(),
            |line| {
                let text = String::from_utf8_lossy(line).into_owned();
                let should_stop = text == "stop";
                lines.push(text);
                should_stop
            },
        )
        .await
        .expect("early stop should succeed");
        assert_eq!(code, 0);
        assert_eq!(stderr, "");
        assert_eq!(lines, vec!["first", "second", "stop"]);
        assert!(
            cancelled.load(Ordering::SeqCst),
            "exec signal was cancelled"
        );
    }

    #[tokio::test]
    async fn run_program_killable_delivers_trailing_partial_line() {
        let temp = tempfile::tempdir().expect("tempdir");
        let executor = Arc::new(ChunkExecutor {
            chunks: vec![b"one\ntwo"],
            cancelled: Arc::new(AtomicBool::new(false)),
            abort_on_cancel: false,
        });
        let context = ToolContext::new(temp.path().to_path_buf(), executor).expect("context");
        let mut lines = Vec::new();
        let (code, _) = run_program_killable(
            &context,
            PathBuf::from("mock"),
            Vec::new(),
            temp.path().to_path_buf(),
            CancellationToken::new(),
            |line| {
                lines.push(String::from_utf8_lossy(line).into_owned());
                false
            },
        )
        .await
        .expect("run should succeed");
        assert_eq!(code, 0);
        assert_eq!(lines, vec!["one", "two"]);
    }
}
