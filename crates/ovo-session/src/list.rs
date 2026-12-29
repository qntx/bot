// Ported from earendil-works/pi packages/coding-agent/src/core/session-manager.ts (MIT).
//! Discovery header scan and session listing (`sm.ts` L599–742, L780–992,
//! L1942–2025). All blocking `std::fs` I/O.

#![expect(
    clippy::excessive_nesting,
    reason = "field extraction mirrors upstream nested checks"
)]
#![expect(
    clippy::cognitive_complexity,
    reason = "build_session_info mirrors upstream line handling"
)]
#![expect(
    clippy::too_many_lines,
    reason = "build_session_info handles every entry type in one pass"
)]
#![expect(clippy::collapsible_if, reason = "checks mirror upstream sequencing")]
#![expect(
    clippy::option_if_let_else,
    reason = "branch structure mirrors upstream"
)]
#![expect(
    clippy::shadow_unrelated,
    reason = "local names mirror upstream variables"
)]

use std::fs;
use std::io::Read;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use ovo_ai::json;
use ovo_ai::text::js_trim;
use serde_json::Value;

use crate::entry::SessionHeader;
use crate::js::date_value;
use crate::lines::is_header;
use crate::paths;
use crate::storage::ListError;

const SCAN_CHUNK: usize = 4096;
const SCAN_LIMIT: usize = 1024 * 1024;

/// Progress of a session listing.
#[non_exhaustive]
pub struct ListProgress<'a> {
    /// Files loaded so far.
    pub loaded: usize,
    /// Total files to load.
    pub total: usize,
    /// Sessions loaded so far, filtered and sorted by activity. Present on
    /// periodic updates only.
    pub partial: Option<&'a [SessionInfo]>,
}

impl std::fmt::Debug for ListProgress<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ListProgress")
            .field("loaded", &self.loaded)
            .field("total", &self.total)
            .finish_non_exhaustive()
    }
}

/// Progress callback; `Break` cancels the listing with [`ListError::Cancelled`].
pub type ListProgressFn<'a> = dyn FnMut(ListProgress<'_>) -> ControlFlow<()> + 'a;

/// A listed session (`buildSessionInfo`).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct SessionInfo {
    /// The session file.
    pub path: PathBuf,
    /// The session id.
    pub id: String,
    /// Working directory the session started in; empty for old sessions.
    pub cwd: String,
    /// User-defined display name.
    pub name: Option<String>,
    /// Path of the parent session, when forked.
    pub parent_session_path: Option<String>,
    /// Creation time in milliseconds; `None` is an invalid date.
    pub created: Option<i64>,
    /// Last activity in milliseconds (message activity, header time, or mtime).
    pub modified: i64,
    /// Number of message entries.
    pub message_count: usize,
    /// First user message text; `(no messages)` when none.
    pub first_message: String,
    /// All user/assistant message texts joined by a space.
    pub all_messages_text: String,
}

/// `readSessionHeader`: scan at most 1 MiB in 4096-byte chunks for the first parsed value.
///
/// Blank and unparsable lines are skipped. A parsed non-header value, a
/// scan-limit overrun, or any I/O error yields `None`.
#[must_use]
pub(crate) fn read_session_header(path: &Path) -> Option<SessionHeader> {
    let mut file = fs::File::open(path).ok()?;
    let mut bytes: Vec<u8> = Vec::new();
    let mut chunk = [0u8; SCAN_CHUNK];
    let mut over_limit = false;
    loop {
        let remaining = SCAN_LIMIT.saturating_sub(bytes.len());
        if remaining == 0 {
            // Probe one more byte: EOF means the header may end exactly at
            // the scan limit; anything more exceeds the bounded scan.
            let mut probe = [0u8; 1];
            match file.read(&mut probe) {
                Ok(0) => break,
                Ok(_) => {
                    over_limit = true;
                    break;
                }
                Err(_) => return None,
            }
        }
        let want = remaining.min(SCAN_CHUNK);
        let slice = chunk.get_mut(..want)?;
        let Ok(read) = file.read(slice) else {
            return None;
        };
        if read == 0 {
            break;
        }
        let read_bytes = chunk.get(..read)?;
        bytes.extend_from_slice(read_bytes);
        // Decide as early as possible on complete lines.
        match scan_text(&String::from_utf8_lossy(&bytes), false) {
            Some(Candidate::Header(header)) => return Some(header),
            Some(Candidate::NotASession) => return None,
            _ => {}
        }
    }
    if over_limit {
        return None;
    }
    match scan_text(&String::from_utf8_lossy(&bytes), true) {
        Some(Candidate::Header(header)) => Some(header),
        _ => None,
    }
}

/// The decision one parsed line leads to.
enum Candidate {
    /// Blank or unparsable: keep scanning.
    Skip,
    /// A session header.
    Header(SessionHeader),
    /// A parsed non-header value: not a session.
    NotASession,
}

/// Scan complete lines; with `final_line` the remainder is parsed too.
/// `None` means no decision yet.
fn scan_text(text: &str, final_line: bool) -> Option<Candidate> {
    let mut rest = text;
    loop {
        let Some(position) = rest.find('\n') else {
            if final_line {
                return Some(match header_candidate(rest) {
                    Candidate::Skip => Candidate::NotASession,
                    decision => decision,
                });
            }
            return None;
        };
        let line = rest.get(..position)?;
        match header_candidate(line) {
            Candidate::Skip => {}
            decision => return Some(decision),
        }
        let after = rest.get(position + 1..)?;
        rest = after;
    }
}

/// Classify one line: blank and unparsable lines are skipped.
fn header_candidate(line: &str) -> Candidate {
    if js_trim(line).is_empty() {
        return Candidate::Skip;
    }
    let Ok(value) = json::from_str::<Value>(line) else {
        return Candidate::Skip;
    };
    if !json::is_truthy(&value) {
        return Candidate::Skip;
    }
    if is_header(&value) {
        if let Value::Object(map) = value {
            return Candidate::Header(SessionHeader::from_map_unchecked(map));
        }
    }
    Candidate::NotASession
}

/// Node readline line splitting: `\r\n`, `\n`, and lone `\r` all end a line.
fn split_readline(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let bytes = text.as_bytes();
    let mut position = 0;
    while position < bytes.len() {
        let byte = bytes.get(position).copied().unwrap_or_default();
        if byte == b'\n' {
            lines.push(&text[start..position]);
            position += 1;
            start = position;
        } else if byte == b'\r' {
            lines.push(&text[start..position]);
            position += 1;
            if bytes.get(position).copied() == Some(b'\n') {
                position += 1;
            }
            start = position;
        } else {
            position += 1;
        }
    }
    if start < bytes.len() {
        lines.push(&text[start..]);
    }
    lines
}

/// `buildSessionInfo`: parse one session file into its listing entry.
/// `None` when the file is unreadable or not a session. Blocking.
#[must_use]
pub(crate) fn build_session_info(path: &Path, stats: Option<&fs::Metadata>) -> Option<SessionInfo> {
    let metadata = match stats {
        Some(metadata) => Some(metadata.clone()),
        None => fs::metadata(path).ok(),
    };
    let bytes = fs::read(path).ok()?;
    let text = String::from_utf8_lossy(&bytes);

    let mut header: Option<Value> = None;
    let mut message_count = 0usize;
    let mut first_message = String::new();
    let mut all_messages: Vec<String> = Vec::new();
    let mut name: Option<String> = None;
    let mut last_activity: Option<i64> = None;

    for line in split_readline(&text) {
        if js_trim(line).is_empty() {
            continue;
        }
        let Ok(value) = json::from_str::<Value>(line) else {
            continue;
        };
        if !json::is_truthy(&value) {
            continue;
        }
        if header.is_none() {
            // The first parsed value must be an object of type "session"
            // with a string id (the id check is a deviation).
            if value.get("type").and_then(Value::as_str) != Some("session") {
                return None;
            }
            if !value.get("id").is_some_and(Value::is_string) {
                return None;
            }
            header = Some(value);
            continue;
        }

        match value.get("type").and_then(Value::as_str) {
            Some("session_info") => {
                match value.get("name") {
                    Some(Value::String(text)) => {
                        let trimmed = js_trim(text);
                        name = if trimmed.is_empty() {
                            None
                        } else {
                            Some(trimmed.to_owned())
                        };
                    }
                    None | Some(Value::Null) => {
                        name = None;
                    }
                    // Upstream throws inside the try: the session is None.
                    Some(_) => return None,
                }
            }
            Some("message") => {
                message_count += 1;
                let message = value.get("message");
                let is_message_with_content = message
                    .and_then(|m| m.get("role"))
                    .is_some_and(Value::is_string)
                    && message.is_some_and(|m| m.get("content").is_some());
                let role = message.and_then(|m| m.get("role")).and_then(Value::as_str);
                if is_message_with_content && matches!(role, Some("user" | "assistant")) {
                    let activity = match message.and_then(|m| m.get("timestamp")) {
                        Some(Value::Number(number)) => {
                            number.as_i64().or_else(|| number.as_f64().map(truncf))
                        }
                        _ => value.get("timestamp").and_then(date_value),
                    };
                    if let Some(activity) = activity {
                        last_activity = Some(last_activity.unwrap_or(0).max(activity));
                    }
                    let text = match message.and_then(|m| m.get("content")) {
                        Some(Value::String(text)) => text.clone(),
                        Some(Value::Array(blocks)) => {
                            let mut parts: Vec<String> = Vec::new();
                            for block in blocks {
                                let Value::Object(block) = block else {
                                    // A null block throws upstream: the session is None.
                                    return None;
                                };
                                if block.get("type").and_then(Value::as_str) == Some("text") {
                                    // Non-string `text` joins as "" upstream.
                                    parts.push(
                                        block
                                            .get("text")
                                            .and_then(Value::as_str)
                                            .unwrap_or_default()
                                            .to_owned(),
                                    );
                                }
                            }
                            parts.join(" ")
                        }
                        // Non-array/non-string content throws upstream.
                        Some(_) => return None,
                        None => String::new(),
                    };
                    if !text.is_empty() {
                        if first_message.is_empty() && role == Some("user") {
                            first_message.clone_from(&text);
                        }
                        all_messages.push(text);
                    }
                }
            }
            _ => {}
        }
    }

    let header = header?;
    let id = header.get("id").and_then(Value::as_str)?.to_owned();
    let cwd = header
        .get("cwd")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let parent_session_path = header
        .get("parentSession")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let created = header.get("timestamp").and_then(date_value);
    let header_time = match header.get("timestamp") {
        Some(Value::String(_)) => header.get("timestamp").and_then(date_value),
        _ => None,
    };
    let file_mtime = metadata
        .and_then(|metadata| metadata.modified().ok())
        .and_then(|mtime| mtime.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|duration| i64::try_from(duration.as_millis()).unwrap_or(i64::MAX));
    let modified = match last_activity {
        Some(activity) if activity > 0 => activity,
        _ => match header_time {
            Some(time) => time,
            None => file_mtime.unwrap_or(0),
        },
    };

    Some(SessionInfo {
        path: path.to_path_buf(),
        id,
        cwd,
        name,
        parent_session_path,
        created,
        modified,
        message_count,
        first_message: if first_message.is_empty() {
            "(no messages)".to_owned()
        } else {
            first_message
        },
        all_messages_text: all_messages.join(" "),
    })
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "timestamps fit i64 in practice"
)]
const fn truncf(value: f64) -> i64 {
    value.trunc() as i64
}

/// Case-sensitive on purpose: upstream uses `endsWith(".jsonl")`.
#[expect(
    clippy::case_sensitive_file_extension_comparisons,
    reason = "upstream compares extensions case-sensitively"
)]
fn is_jsonl(name: &str) -> bool {
    name.ends_with(".jsonl")
}

fn sort_by_modified_desc(sessions: &mut [SessionInfo]) {
    sessions.sort_by_key(|info| std::cmp::Reverse(info.modified));
}

fn publish(
    progress: &mut Option<&mut ListProgressFn<'_>>,
    loaded: usize,
    total: usize,
    partial: Option<&[SessionInfo]>,
) -> Result<(), ListError> {
    if let Some(callback) = progress {
        if callback(ListProgress {
            loaded,
            total,
            partial,
        }) == ControlFlow::Break(())
        {
            return Err(ListError::Cancelled);
        }
    }
    Ok(())
}

/// `listSessionsFromDir`: best-effort sequential load, `*.jsonl` sorted by
/// name descending (byte order — a deviation from upstream's ICU
/// `localeCompare`, identical for pi's file names). Missing directory or
/// I/O errors yield an empty list.
#[expect(
    clippy::needless_pass_by_value,
    reason = "the filter is owned by the include closure for the whole scan"
)]
pub(crate) fn list_sessions(
    dir: &Path,
    filter_cwd: Option<PathBuf>,
    mut progress: Option<&mut ListProgressFn<'_>>,
) -> Result<Vec<SessionInfo>, ListError> {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return Ok(Vec::new());
    };
    let mut names: Vec<String> = Vec::new();
    for entry in read_dir {
        let Ok(entry) = entry else {
            return Ok(Vec::new());
        };
        let name = entry.file_name().to_string_lossy().into_owned();
        if is_jsonl(&name) {
            names.push(name);
        }
    }
    names.sort_by(|a, b| b.cmp(a));
    let total = names.len();
    let include = |info: &SessionInfo| match &filter_cwd {
        None => true,
        Some(resolved) => {
            !info.cwd.is_empty()
                && paths::resolve(&info.cwd).is_ok_and(|cwd| paths::paths_equal(&cwd, resolved))
        }
    };
    let mut loaded = 0usize;
    let mut partial: Vec<SessionInfo> = Vec::new();
    let mut results: Vec<SessionInfo> = Vec::new();
    for name in names {
        let path = dir.join(&name);
        let info = build_session_info(&path, None);
        loaded += 1;
        if let Some(info) = info {
            partial.push(info.clone());
            results.push(info);
        }
        let publish_partial = loaded == 1 || loaded.is_multiple_of(10) || loaded == total;
        let slice = if publish_partial {
            let mut filtered: Vec<SessionInfo> = partial
                .iter()
                .filter(|info| include(info))
                .cloned()
                .collect();
            sort_by_modified_desc(&mut filtered);
            Some(filtered)
        } else {
            None
        };
        publish(&mut progress, loaded, total, slice.as_deref())?;
    }
    let mut filtered: Vec<SessionInfo> = results.into_iter().filter(|info| include(info)).collect();
    sort_by_modified_desc(&mut filtered);
    Ok(filtered)
}

/// `listAll`: with a custom dir like [`list_sessions`] without the cwd
/// filter; otherwise every directory or symlink child of `sessions_dir`.
pub(crate) fn list_all_sessions(
    sessions_dir: &Path,
    custom_dir: Option<&Path>,
    mut progress: Option<&mut ListProgressFn<'_>>,
) -> Result<Vec<SessionInfo>, ListError> {
    if let Some(custom) = custom_dir {
        return list_sessions(custom, None, progress);
    }
    if !sessions_dir.exists() {
        return Ok(Vec::new());
    }
    let Ok(read_dir) = fs::read_dir(sessions_dir) else {
        return Ok(Vec::new());
    };
    let mut dirs: Vec<PathBuf> = Vec::new();
    for entry in read_dir {
        let Ok(entry) = entry else {
            return Ok(Vec::new());
        };
        let Ok(metadata) = fs::symlink_metadata(entry.path()) else {
            continue;
        };
        let file_type = metadata.file_type();
        if file_type.is_dir() || file_type.is_symlink() {
            dirs.push(entry.path());
        }
    }
    let mut candidates: Vec<(PathBuf, Option<std::time::SystemTime>)> = Vec::new();
    for dir in dirs {
        let Ok(files) = fs::read_dir(&dir) else {
            continue;
        };
        for file in files {
            let Ok(file) = file else {
                continue;
            };
            if !is_jsonl(&file.file_name().to_string_lossy()) {
                continue;
            }
            let path = file.path();
            let mtime = fs::metadata(&path)
                .and_then(|metadata| metadata.modified())
                .ok();
            candidates.push((path, mtime));
        }
    }
    // mtime descending, missing stats last, then file name descending.
    candidates.sort_by(|a, b| {
        let key = |mtime: &Option<std::time::SystemTime>| mtime.is_some();
        match (key(&b.1), key(&a.1)) {
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            _ => match (b.1, a.1) {
                (Some(bm), Some(am)) if bm != am => bm.cmp(&am),
                _ => {
                    let name_a =
                        a.0.file_name()
                            .map_or_default(|n| n.to_string_lossy().into_owned());
                    let name_b =
                        b.0.file_name()
                            .map_or_default(|n| n.to_string_lossy().into_owned());
                    name_b.cmp(&name_a)
                }
            },
        }
    });
    let total = candidates.len();
    let mut loaded = 0usize;
    let mut partial: Vec<SessionInfo> = Vec::new();
    let mut results: Vec<SessionInfo> = Vec::new();
    for (index, (path, mtime)) in candidates.into_iter().enumerate() {
        let info = match mtime {
            Some(_) => build_session_info(&path, None),
            None => match fs::metadata(&path) {
                // Missing stats: stat again at load time; failure is None.
                Ok(_) => build_session_info(&path, None),
                Err(_) => None,
            },
        };
        loaded += 1;
        if let Some(info) = info {
            partial.push(info.clone());
            results.push(info);
        }
        let publish_partial = index == 0 || loaded.is_multiple_of(100) || loaded == total;
        let slice = if publish_partial {
            let mut sorted = partial.clone();
            sort_by_modified_desc(&mut sorted);
            Some(sorted)
        } else {
            None
        };
        publish(&mut progress, loaded, total, slice.as_deref())?;
    }
    sort_by_modified_desc(&mut results);
    Ok(results)
}
