//! Self-contained offline HTML export for session files and live sessions.

mod render;

use std::fs;
use std::io::{self, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ovo_session::{
    NewSessionOptions, Session, SystemSources, open_session_reader, parse_session_lines,
};
use serde::Serialize;
use serde_json::{Map, Value};

/// Errors produced when exporting a session to standalone HTML.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ExportError {
    /// Live session has no backing file.
    #[error("Cannot export in-memory session to HTML")]
    InMemory,
    /// Backing session file does not exist yet.
    #[error("Nothing to export yet - start a conversation first")]
    EmptySession,
    /// Requested session input file does not exist.
    #[error("File not found: {}", .0.display())]
    FileNotFound(PathBuf),
    /// Destination resolves to the same file as the source session.
    #[error("Output aliases session file")]
    OutputAliasesSource,
    /// Input path exists but is not a regular file.
    #[error("Session input is not a regular file: {}", .0.display())]
    NonRegularInput(PathBuf),
    /// Output path exists and is a symlink or non-regular file.
    #[error("Output path is not a regular file: {}", .0.display())]
    NonRegularOutput(PathBuf),
    /// Session file contents could not be parsed as a valid session.
    #[error("{0}")]
    InvalidSession(String),
    /// Serializing the embedded snapshot failed.
    #[error("failed to serialize session export data: {0}")]
    Serialize(String),
    /// Filesystem operation failed while reading or publishing the export.
    #[error("{}: {source}", path.display())]
    Io {
        /// Path involved in the failed operation.
        path: PathBuf,
        /// Underlying OS error.
        #[source]
        source: io::Error,
    },
}

/// Public tool declaration included on live HTML session snapshots.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ExportToolDefinition {
    /// Tool name exposed to the model.
    pub name: String,
    /// Human-readable tool description.
    pub description: String,
    /// JSON Schema of tool arguments.
    pub parameters: Value,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ExportSnapshot {
    pub(crate) header: Map<String, Value>,
    pub(crate) entries: Vec<Map<String, Value>>,
    pub(crate) leaf_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) system_prompt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tools: Option<Vec<ExportToolDefinition>>,
}

/// Export a v3 session JSONL file to a self-contained offline HTML document.
///
/// File exports omit `systemPrompt` and `tools`. When `output_path` is `None`,
/// the output is placed in `cwd` as `<APP_NAME>-session-<stem>.html`.
///
/// # Errors
/// Returns [`ExportError`] for missing, non-regular, invalid, or aliased paths
/// and for filesystem or serialization failures.
pub fn export_from_file(
    input_path: &Path,
    output_path: Option<&Path>,
    cwd: &Path,
) -> Result<PathBuf, ExportError> {
    let resolved_input = resolve_path(input_path, cwd);
    ensure_regular_input(&resolved_input)?;
    let snapshot = load_snapshot_from_file(&resolved_input, cwd)?;
    let output = resolve_output_path(&resolved_input, output_path, cwd);
    validate_output_destination(&resolved_input, &output)?;
    let html = render::render_html(&snapshot)?;
    write_atomic_private(&output, html.as_bytes())?;
    Ok(output)
}

pub(crate) fn export_live_snapshot(
    session_file: Option<&Path>,
    output_path: Option<&Path>,
    cwd: &Path,
    snapshot: &ExportSnapshot,
) -> Result<PathBuf, ExportError> {
    let Some(source) = session_file else {
        return Err(ExportError::InMemory);
    };
    let resolved_source = resolve_path(source, cwd);
    match fs::metadata(&resolved_source) {
        Ok(meta) if meta.is_file() => {}
        Ok(_) => return Err(ExportError::NonRegularInput(resolved_source)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            match fs::symlink_metadata(&resolved_source) {
                Err(sym_err) if sym_err.kind() == io::ErrorKind::NotFound => {
                    return Err(ExportError::EmptySession);
                }
                Ok(_) => return Err(ExportError::FileNotFound(resolved_source)),
                Err(source_err) => {
                    return Err(ExportError::Io {
                        path: resolved_source,
                        source: source_err,
                    });
                }
            }
        }
        Err(source_err) => {
            return Err(ExportError::Io {
                path: resolved_source,
                source: source_err,
            });
        }
    }
    let output = resolve_output_path(&resolved_source, output_path, cwd);
    validate_output_destination(&resolved_source, &output)?;
    let html = render::render_html(snapshot)?;
    write_atomic_private(&output, html.as_bytes())?;
    Ok(output)
}

fn resolve_path(path: &Path, cwd: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    }
}

fn resolve_output_path(source: &Path, output_path: Option<&Path>, cwd: &Path) -> PathBuf {
    output_path.map_or_else(
        || {
            let stem = source
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("session");
            cwd.join(format!("{}-session-{stem}.html", ovo_config::APP_NAME))
        },
        |path| resolve_path(path, cwd),
    )
}

fn ensure_regular_input(path: &Path) -> Result<(), ExportError> {
    // Check file type before opening so FIFOs never block waiting for a writer.
    let meta = match fs::metadata(path) {
        Ok(meta) => meta,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Err(ExportError::FileNotFound(path.to_path_buf()));
        }
        Err(source) => {
            return Err(ExportError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    if !meta.is_file() {
        return Err(ExportError::NonRegularInput(path.to_path_buf()));
    }
    Ok(())
}

fn validate_output_destination(source: &Path, output: &Path) -> Result<(), ExportError> {
    match fs::symlink_metadata(output) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                if same_file::is_same_file(source, output).unwrap_or(false) {
                    return Err(ExportError::OutputAliasesSource);
                }
                return Err(ExportError::NonRegularOutput(output.to_path_buf()));
            }
            if !meta.is_file() {
                return Err(ExportError::NonRegularOutput(output.to_path_buf()));
            }
            if same_file::is_same_file(source, output).unwrap_or(false) {
                return Err(ExportError::OutputAliasesSource);
            }
        }
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
            ) => {}
        Err(source_err) => {
            return Err(ExportError::Io {
                path: output.to_path_buf(),
                source: source_err,
            });
        }
    }
    if let (Some(src_parent), Some(dst_parent), Some(src_name), Some(dst_name)) = (
        source.parent(),
        output.parent(),
        source.file_name(),
        output.file_name(),
    ) && src_name == dst_name
        && same_file::is_same_file(src_parent, dst_parent).unwrap_or(false)
    {
        return Err(ExportError::OutputAliasesSource);
    }
    Ok(())
}

fn load_snapshot_from_file(path: &Path, cwd: &Path) -> Result<ExportSnapshot, ExportError> {
    let mut file = open_session_reader(path).map_err(|source| ExportError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut text = String::new();
    #[expect(
        clippy::verbose_file_reads,
        reason = "open_session_reader verifies regular file before opening so FIFOs never block"
    )]
    file.read_to_string(&mut text)
        .map_err(|source| ExportError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let records = parse_session_lines(&text);
    let Some(header) = records.first().and_then(Value::as_object).filter(|header| {
        header.get("type").and_then(Value::as_str) == Some("session")
            && header.get("id").and_then(Value::as_str).is_some()
    }) else {
        return Err(ExportError::InvalidSession(format!(
            "Session file is not a valid {} session: {}",
            ovo_config::APP_NAME,
            path.display()
        )));
    };
    let session_cwd = header
        .get("cwd")
        .and_then(Value::as_str)
        .filter(|value| Path::new(value).is_absolute())
        .map_or_else(|| cwd.to_string_lossy().into_owned(), str::to_owned);
    let session = Session::from_records(
        &session_cwd,
        NewSessionOptions::default(),
        records,
        Arc::new(SystemSources),
    )
    .map_err(|error| ExportError::InvalidSession(error.to_string()))?;
    Ok(ExportSnapshot {
        header: session.header().as_map().clone(),
        entries: session
            .entries()
            .map(|entry| entry.as_map().clone())
            .collect(),
        leaf_id: session.leaf_id().map(str::to_owned),
        system_prompt: None,
        tools: None,
    })
}

fn write_atomic_private(output: &Path, bytes: &[u8]) -> Result<(), ExportError> {
    let parent = output
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut builder = tempfile::Builder::new();
    builder.prefix(".ovo-export-").suffix(".tmp");
    #[cfg(unix)]
    builder.permissions(fs::Permissions::from_mode(0o600));
    let mut temp = builder
        .tempfile_in(parent)
        .map_err(|source| ExportError::Io {
            path: output.to_path_buf(),
            source,
        })?;
    temp.write_all(bytes).map_err(|source| ExportError::Io {
        path: output.to_path_buf(),
        source,
    })?;
    temp.as_file()
        .sync_all()
        .map_err(|source| ExportError::Io {
            path: output.to_path_buf(),
            source,
        })?;
    temp.persist(output).map_err(|error| ExportError::Io {
        path: output.to_path_buf(),
        source: error.error,
    })?;
    Ok(())
}
