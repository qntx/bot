// Ported from earendil-works/pi packages/coding-agent/src/cli/auth-terminal.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/utils/open-browser.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/utils/web-url.ts (MIT).
//! Safe terminal input (hidden secret entry, line prompts) and browser launch
//! helpers for `ovo auth login` with zero `unsafe` code.

use std::io::Write as _;
use std::process::{Command, Stdio};

use tokio_util::sync::CancellationToken;

pub(crate) const MAX_SECRET_INPUT_BYTES: usize = 16 * 1024;
const LOGIN_CANCELLED: &str = "Login cancelled";
const SECRET_TOO_LARGE: &str = "Secret input exceeds the 16384 byte limit";

/// Replace terminal control characters before printing untrusted strings.
pub(crate) fn replace_control_characters(value: &str) -> String {
    value
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect()
}

/// Normalize an `http:` or `https:` URL, rejecting other schemes.
pub(crate) fn web_url(value: &str) -> Option<String> {
    let url = url::Url::parse(value).ok()?;
    matches!(url.scheme(), "http" | "https").then(|| url.to_string())
}

/// Return a normalized web URL, or sanitize control characters otherwise.
pub(crate) fn display_url(value: &str) -> String {
    web_url(value).unwrap_or_else(|| replace_control_characters(value))
}

/// Construct the platform browser launcher command using argv only (never a shell).
pub(crate) fn browser_command(target: &str) -> Option<Command> {
    let safe = web_url(target)?;
    let (program, args): (&str, Vec<&str>) = if cfg!(target_os = "macos") {
        ("open", vec![safe.as_str()])
    } else if cfg!(windows) {
        (
            "rundll32",
            vec!["url.dll,FileProtocolHandler", safe.as_str()],
        )
    } else {
        ("xdg-open", vec![safe.as_str()])
    };
    let mut command = Command::new(program);
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    command.current_dir("/");
    Some(command)
}

/// Best-effort open of a validated `http:`/`https:` URL in the default browser.
pub(crate) fn open_browser(target: &str) {
    let Some(safe) = web_url(target) else {
        return;
    };
    #[cfg(feature = "test-faux")]
    if let Ok(log_path) = std::env::var("OVO_TEST_BROWSER_LOG")
        && !log_path.is_empty()
    {
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_path)
        {
            drop(writeln!(file, "{safe}"));
        }
        return;
    }
    if let Some(mut command) = browser_command(&safe) {
        drop(command.spawn());
    }
}

#[cfg(any(windows, test))]
const fn raw_console_mode(original: u32) -> u32 {
    const ENABLE_PROCESSED_INPUT: u32 = 0x0001;
    const ENABLE_LINE_INPUT: u32 = 0x0002;
    const ENABLE_ECHO_INPUT: u32 = 0x0004;
    original & !(ENABLE_PROCESSED_INPUT | ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT)
}

async fn await_detached_reader(
    rx: tokio::sync::oneshot::Receiver<Result<String, String>>,
    signal: &CancellationToken,
    on_cancel: impl FnOnce(),
) -> Result<String, String> {
    tokio::select! {
        biased;
        () = signal.cancelled() => {
            on_cancel();
            Err(String::from(LOGIN_CANCELLED))
        }
        received = rx => received.unwrap_or_else(|_| Err(String::from(LOGIN_CANCELLED))),
    }
}

pub(crate) async fn read_secret(
    prompt: &str,
    signal: CancellationToken,
    interrupt: CancellationToken,
) -> Result<String, String> {
    if signal.is_cancelled() {
        return Err(String::from(LOGIN_CANCELLED));
    }
    let restore = TerminalModeRestore::enter()?;
    let _drop_guard = TerminalModeDrop(restore.clone());
    write_stdout_flush(prompt);
    let thread_signal = signal.clone();
    let thread_restore = restore.clone();
    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || {
        let _guard = TerminalModeDrop(thread_restore);
        let result = read_secret_blocking(&thread_signal, &interrupt);
        drop(tx.send(result));
    });
    let result = await_detached_reader(rx, &signal, || restore.restore()).await;
    write_stdout_flush("\n");
    result
}

pub(crate) async fn read_question(
    prompt: &str,
    signal: CancellationToken,
    interrupt: CancellationToken,
) -> Result<String, String> {
    if signal.is_cancelled() {
        return Err(String::from(LOGIN_CANCELLED));
    }
    write_stdout_flush(prompt);
    let thread_signal = signal.clone();
    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || {
        let result = read_question_blocking(&thread_signal, &interrupt);
        drop(tx.send(result));
    });
    await_detached_reader(rx, &signal, || {}).await
}

struct TerminalModeDrop(TerminalModeRestore);

impl Drop for TerminalModeDrop {
    fn drop(&mut self) {
        self.0.restore();
    }
}

fn write_stdout_flush(text: &str) {
    let mut stdout = std::io::stdout().lock();
    drop(stdout.write_all(text.as_bytes()));
    drop(stdout.flush());
}

fn process_secret_chunk(
    value: &mut String,
    chunk: &str,
    interrupt: &CancellationToken,
) -> Option<Result<String, String>> {
    if chunk.starts_with('\x1b') {
        return None;
    }
    for ch in chunk.chars() {
        match ch {
            '\r' | '\n' => return Some(Ok(std::mem::take(value))),
            '\x03' => {
                interrupt.cancel();
                return Some(Err(String::from(LOGIN_CANCELLED)));
            }
            '\x7f' | '\x08' => {
                value.pop();
            }
            c if c >= ' ' => {
                if value.len().saturating_add(c.len_utf8()) > MAX_SECRET_INPUT_BYTES {
                    return Some(Err(String::from(SECRET_TOO_LARGE)));
                }
                value.push(c);
            }
            _ => {}
        }
    }
    None
}

#[cfg(unix)]
#[derive(Clone)]
struct TerminalModeRestore(std::sync::Arc<std::sync::Mutex<Option<rustix::termios::Termios>>>);

#[cfg(unix)]
impl TerminalModeRestore {
    fn enter() -> Result<Self, String> {
        use rustix::termios::{
            InputModes, LocalModes, OptionalActions, SpecialCodeIndex, tcgetattr, tcsetattr,
        };

        let stdin = std::io::stdin();
        let original = tcgetattr(&stdin).map_err(|error| format!("Terminal error: {error}"))?;
        let mut raw = original.clone();
        raw.local_modes
            .remove(LocalModes::ECHO | LocalModes::ICANON | LocalModes::ISIG);
        raw.input_modes.remove(InputModes::ICRNL | InputModes::IXON);
        raw.special_codes[SpecialCodeIndex::VMIN] = 1;
        raw.special_codes[SpecialCodeIndex::VTIME] = 0;
        tcsetattr(&stdin, OptionalActions::Now, &raw)
            .map_err(|error| format!("Terminal error: {error}"))?;
        Ok(Self(std::sync::Arc::new(std::sync::Mutex::new(Some(
            original,
        )))))
    }

    fn restore(&self) {
        let saved = self.0.lock().ok().and_then(|mut slot| slot.take());
        if let Some(original) = saved {
            let stdin = std::io::stdin();
            rustix::termios::tcsetattr(&stdin, rustix::termios::OptionalActions::Now, &original)
                .ok();
        }
    }
}

#[cfg(unix)]
fn poll_stdin_readable() -> bool {
    use rustix::event::{PollFd, PollFlags, Timespec, poll};

    let stdin = std::io::stdin();
    let mut fds = [PollFd::new(&stdin, PollFlags::IN)];
    let timeout = Timespec {
        tv_sec: 0,
        tv_nsec: 50_000_000,
    };
    matches!(poll(&mut fds, Some(&timeout)), Ok(count) if count > 0)
}

#[cfg(unix)]
fn read_secret_blocking(
    signal: &CancellationToken,
    interrupt: &CancellationToken,
) -> Result<String, String> {
    use std::io::Read as _;

    let mut value = String::new();
    let mut pending = Vec::new();
    let mut buf = [0u8; 64];
    loop {
        if signal.is_cancelled() {
            return Err(String::from(LOGIN_CANCELLED));
        }
        if !poll_stdin_readable() {
            continue;
        }
        let read_result = std::io::stdin().lock().read(&mut buf);
        let read = match read_result {
            Ok(0) => {
                interrupt.cancel();
                return Err(String::from(LOGIN_CANCELLED));
            }
            Ok(n) => n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(format!("Failed to read input: {error}")),
        };
        pending.extend_from_slice(buf.get(..read).unwrap_or_default());
        let text = match std::str::from_utf8(&pending) {
            Ok(valid) => valid.to_owned(),
            Err(error) => {
                if error.error_len().is_some() {
                    pending.clear();
                    continue;
                }
                let valid_len = error.valid_up_to();
                let prefix = std::str::from_utf8(pending.get(..valid_len).unwrap_or_default())
                    .unwrap_or_default()
                    .to_owned();
                pending.drain(..valid_len);
                if let Some(outcome) = process_secret_chunk(&mut value, &prefix, interrupt) {
                    return outcome;
                }
                continue;
            }
        };
        pending.clear();
        if let Some(outcome) = process_secret_chunk(&mut value, &text, interrupt) {
            return outcome;
        }
    }
}

#[cfg(unix)]
fn read_question_blocking(
    signal: &CancellationToken,
    interrupt: &CancellationToken,
) -> Result<String, String> {
    use std::io::Read as _;

    let mut line = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        if signal.is_cancelled() {
            return Err(String::from(LOGIN_CANCELLED));
        }
        if !poll_stdin_readable() {
            continue;
        }
        let read_result = std::io::stdin().lock().read(&mut byte);
        let read = match read_result {
            Ok(0) => {
                interrupt.cancel();
                return Err(String::from(LOGIN_CANCELLED));
            }
            Ok(n) => n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(format!("Failed to read input: {error}")),
        };
        if read == 0 {
            continue;
        }
        match byte[0] {
            b'\r' | b'\n' => {
                return String::from_utf8(line)
                    .map_err(|_| String::from("Input is not valid UTF-8"));
            }
            b'\x03' => {
                interrupt.cancel();
                return Err(String::from(LOGIN_CANCELLED));
            }
            other => {
                if line.len() >= MAX_SECRET_INPUT_BYTES {
                    return Err(String::from(SECRET_TOO_LARGE));
                }
                line.push(other);
            }
        }
    }
}

#[cfg(windows)]
#[derive(Clone)]
struct TerminalModeRestore(std::sync::Arc<std::sync::Mutex<Option<u32>>>);

#[cfg(windows)]
impl TerminalModeRestore {
    fn enter() -> Result<Self, String> {
        let handle = winapi_util::HandleRef::stdin();
        let original = winapi_util::console::mode(&handle)
            .map_err(|error| format!("Terminal error: {error}"))?;
        let next = raw_console_mode(original);
        winapi_util::console::set_mode(&handle, next)
            .map_err(|error| format!("Terminal error: {error}"))?;
        Ok(Self(std::sync::Arc::new(std::sync::Mutex::new(Some(
            original,
        )))))
    }

    fn restore(&self) {
        let saved = self.0.lock().ok().and_then(|mut slot| slot.take());
        if let Some(original) = saved {
            let handle = winapi_util::HandleRef::stdin();
            drop(winapi_util::console::set_mode(&handle, original));
        }
    }
}

#[cfg(windows)]
fn read_secret_blocking(
    signal: &CancellationToken,
    interrupt: &CancellationToken,
) -> Result<String, String> {
    use std::io::Read as _;

    let mut stdin = std::io::stdin().lock();
    let mut value = String::new();
    let mut buf = [0u8; 64];
    loop {
        if signal.is_cancelled() {
            return Err(String::from(LOGIN_CANCELLED));
        }
        let read = match stdin.read(&mut buf) {
            Ok(0) => {
                interrupt.cancel();
                return Err(String::from(LOGIN_CANCELLED));
            }
            Ok(n) => n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(format!("Failed to read input: {error}")),
        };
        let text = String::from_utf8_lossy(buf.get(..read).unwrap_or_default());
        if let Some(outcome) = process_secret_chunk(&mut value, &text, interrupt) {
            return outcome;
        }
    }
}

#[cfg(windows)]
fn read_question_blocking(
    signal: &CancellationToken,
    interrupt: &CancellationToken,
) -> Result<String, String> {
    use std::io::BufRead as _;

    if signal.is_cancelled() {
        return Err(String::from(LOGIN_CANCELLED));
    }
    let mut line = String::new();
    let read = std::io::stdin()
        .lock()
        .read_line(&mut line)
        .map_err(|error| format!("Failed to read input: {error}"))?;
    if read == 0 {
        interrupt.cancel();
        return Err(String::from(LOGIN_CANCELLED));
    }
    if line.len() > MAX_SECRET_INPUT_BYTES {
        return Err(String::from(SECRET_TOO_LARGE));
    }
    Ok(line.trim_end_matches(['\r', '\n']).to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn browser_command_uses_safe_argv_and_rejects_non_web_urls() {
        assert!(browser_command("file:///etc/passwd").is_none());
        assert!(browser_command("javascript:alert(1)").is_none());
        let command = browser_command("https://example.test/auth?a=1&b=2").expect("web url");
        let program = command.get_program().to_string_lossy();
        let args: Vec<String> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        if cfg!(target_os = "macos") {
            assert_eq!(program, "open", "macOS uses open");
            assert_eq!(args, ["https://example.test/auth?a=1&b=2"]);
        } else if cfg!(windows) {
            assert_eq!(program, "rundll32", "Windows uses rundll32");
            assert_eq!(
                args,
                [
                    "url.dll,FileProtocolHandler",
                    "https://example.test/auth?a=1&b=2"
                ]
            );
        } else {
            assert_eq!(program, "xdg-open", "Linux uses xdg-open");
            assert_eq!(args, ["https://example.test/auth?a=1&b=2"]);
        }
    }

    #[test]
    fn url_helpers_sanitize_control_characters() {
        assert_eq!(
            web_url("https://example.test/a?b=1"),
            Some(String::from("https://example.test/a?b=1"))
        );
        assert_eq!(web_url("ftp://example.test"), None);
        assert!(!display_url("bad\x1b[31murl").contains('\x1b'));
        assert_eq!(replace_control_characters("a\tb\nc\x1b"), "a b c ");
    }

    #[test]
    fn secret_chunk_handles_editing_escapes_ctrl_c_and_limit() {
        let interrupt = CancellationToken::new();
        let mut value = String::new();
        assert!(process_secret_chunk(&mut value, "abc\x7f", &interrupt).is_none());
        assert_eq!(value, "ab");
        assert!(process_secret_chunk(&mut value, "\x1b[A", &interrupt).is_none());
        assert_eq!(value, "ab");
        let done = process_secret_chunk(&mut value, "d\r", &interrupt);
        assert_eq!(done, Some(Ok(String::from("abd"))));

        let mut exact = String::new();
        let max_input = "k".repeat(MAX_SECRET_INPUT_BYTES);
        assert!(process_secret_chunk(&mut exact, &max_input, &interrupt).is_none());
        assert_eq!(
            process_secret_chunk(&mut exact, "\n", &interrupt),
            Some(Ok(max_input))
        );
        let mut over = "k".repeat(MAX_SECRET_INPUT_BYTES);
        assert_eq!(
            process_secret_chunk(&mut over, "x", &interrupt),
            Some(Err(String::from(SECRET_TOO_LARGE)))
        );

        let mut cancelled = String::new();
        assert_eq!(
            process_secret_chunk(&mut cancelled, "\x03", &interrupt),
            Some(Err(String::from(LOGIN_CANCELLED)))
        );
        assert!(interrupt.is_cancelled());
    }

    #[test]
    fn raw_console_mode_clears_processed_line_and_echo_bits() {
        assert_eq!(
            raw_console_mode(0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0200),
            0x0010 | 0x0200
        );
        assert_eq!(raw_console_mode(0x0001), 0);
    }

    #[test]
    fn await_detached_reader_cancels_promptly_without_blocking_runtime_drop() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::{Duration, Instant};

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("build runtime");
        let (unblock_tx, unblock_rx) = std::sync::mpsc::channel::<()>();
        let (tx, rx) = tokio::sync::oneshot::channel();
        let reader_thread = std::thread::spawn(move || {
            unblock_rx.recv().expect("unblock reader");
            drop(tx.send(Ok(String::from("late"))));
        });
        let signal = CancellationToken::new();
        let cancel_signal = signal.clone();
        let restored = AtomicUsize::new(0);
        let started = Instant::now();
        let result = runtime.block_on(async {
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(20)).await;
                cancel_signal.cancel();
            });
            await_detached_reader(rx, &signal, || {
                restored.fetch_add(1, Ordering::SeqCst);
            })
            .await
        });
        let cancel_elapsed = started.elapsed();
        assert_eq!(result, Err(String::from(LOGIN_CANCELLED)));
        assert_eq!(restored.load(Ordering::SeqCst), 1);
        assert!(
            cancel_elapsed < Duration::from_millis(200),
            "cancellation took too long: {cancel_elapsed:?}"
        );

        let drop_started = Instant::now();
        drop(runtime);
        let drop_elapsed = drop_started.elapsed();
        assert!(
            drop_elapsed < Duration::from_millis(200),
            "runtime drop blocked on detached reader: {drop_elapsed:?}"
        );

        unblock_tx.send(()).expect("signal reader");
        reader_thread.join().expect("join reader thread");
    }
}
