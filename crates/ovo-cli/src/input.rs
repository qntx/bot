// Ported from earendil-works/pi packages/coding-agent/src/cli/file-processor.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/cli/initial-message.ts (MIT).
//! `ca/cli/file-processor.ts` + `ca/cli/initial-message.ts` — `@file`
//! arguments, piped stdin, and the initial-message composition.

use std::io::Read;
use std::path::PathBuf;

use ovo_ai::types::content::ImageContent;
use ovo_tools::ProcessedImage;

/// File-processing failure; printed as `Error: <message>` with exit 1.
#[derive(Debug, thiserror::Error)]
pub(crate) enum FileError {
    /// `Error: File not found: <abs>`.
    #[error("File not found: {}", .0.display())]
    NotFound(PathBuf),
    /// `Error: Could not read file <abs>: <message>`.
    #[error("Could not read file {}: {message}", .path.display())]
    Unreadable {
        /// Absolute path.
        path: PathBuf,
        /// OS error text.
        message: String,
    },
}

/// `ProcessedFiles`.
pub(crate) struct ProcessedFiles {
    /// Concatenated `<file>` blocks.
    pub text: String,
    /// Image attachments.
    pub images: Vec<ImageContent>,
}

fn strip_bom(text: &str) -> &str {
    text.trim_prefix('\u{feff}')
}

/// `processFileArguments` — text files inline, images as attachments.
///
/// # Errors
/// Missing files and unreadable text files are fatal, like upstream.
pub(crate) async fn process_file_arguments(
    file_args: &[String],
    cwd: &std::path::Path,
) -> Result<ProcessedFiles, FileError> {
    let mut text = String::new();
    let mut images = Vec::new();
    for file_arg in file_args {
        let resolved = ovo_tools::resolve_read_path(file_arg, &cwd.to_string_lossy(), None)
            .await
            .map_or_else(|_| cwd.join(file_arg), PathBuf::from);
        let absolute = std::fs::canonicalize(&resolved).unwrap_or(resolved);
        let Ok(metadata) = std::fs::metadata(&absolute) else {
            return Err(FileError::NotFound(absolute));
        };
        if metadata.len() == 0 {
            continue;
        }
        let bytes = std::fs::read(&absolute).map_err(|error| FileError::Unreadable {
            path: absolute.clone(),
            message: error.to_string(),
        })?;
        if let Some(mime_type) = ovo_tools::detect_supported_image_mime_type(&bytes) {
            match ovo_tools::process_image(&bytes, &mime_type, false, None) {
                ProcessedImage::Pass { data, mime_type } => {
                    images.push(ImageContent { mime_type, data });
                    text.push_str("<file name=\"");
                    text.push_str(&absolute.display().to_string());
                    text.push_str("\"></file>\n");
                }
                ProcessedImage::Failed { message } => {
                    text.push_str("<file name=\"");
                    text.push_str(&absolute.display().to_string());
                    text.push_str("\">");
                    text.push_str(&message);
                    text.push_str("</file>\n");
                }
                _ => {}
            }
        } else {
            let content = std::str::from_utf8(&bytes).map_err(|error| FileError::Unreadable {
                path: absolute.clone(),
                message: error.to_string(),
            })?;
            text.push_str("<file name=\"");
            text.push_str(&absolute.display().to_string());
            text.push_str("\">\n");
            text.push_str(strip_bom(content));
            text.push_str("\n</file>\n");
        }
    }
    Ok(ProcessedFiles { text, images })
}

/// `readPipedStdin` — read stdin fully; `None` when a terminal or empty after
/// trimming.
#[must_use]
pub(crate) fn read_piped_stdin(stdin_is_terminal: bool) -> Option<String> {
    if stdin_is_terminal {
        return None;
    }
    let mut buffer = String::new();
    if std::io::stdin().read_to_string(&mut buffer).is_err() {
        return None;
    }
    let trimmed = buffer.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

/// `buildInitialMessage` — `[stdin, fileText, messages[0]]` joined with `""`.
#[must_use]
pub(crate) fn build_initial_message(
    stdin_content: Option<&str>,
    file_text: Option<&str>,
    messages: &mut Vec<String>,
) -> Option<String> {
    let mut parts = String::new();
    if let Some(stdin) = stdin_content {
        parts.push_str(stdin);
    }
    if let Some(file_text) = file_text {
        parts.push_str(file_text);
    }
    if !messages.is_empty() {
        parts.push_str(&messages.remove(0));
    }
    if parts.is_empty() { None } else { Some(parts) }
}
