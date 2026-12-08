//! Shared line and byte truncation utilities.

use serde::{Deserialize, Serialize};

use crate::text::{to_fixed_one, utf8_len};

/// Default maximum number of retained lines.
pub const DEFAULT_MAX_LINES: usize = 2000;
/// Default maximum number of retained bytes.
pub const DEFAULT_MAX_BYTES: usize = 50 * 1024;
/// Maximum characters retained in one grep match line.
pub const GREP_MAX_LINE_LENGTH: usize = 500;

/// Which truncation limit was hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum TruncatedBy {
    /// The line limit was hit.
    Lines,
    /// The byte limit was hit.
    Bytes,
}

/// Result of head or tail truncation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct TruncationResult {
    /// The truncated content.
    pub content: String,
    /// Whether truncation occurred.
    pub truncated: bool,
    /// Which limit was hit, or `None` when untruncated.
    pub truncated_by: Option<TruncatedBy>,
    /// Lines in the original content.
    pub total_lines: usize,
    /// Bytes in the original content.
    pub total_bytes: usize,
    /// Complete lines in the output.
    pub output_lines: usize,
    /// Bytes in the output.
    pub output_bytes: usize,
    /// Whether tail truncation partially retained the first output line.
    pub last_line_partial: bool,
    /// Whether the first line alone exceeded the byte limit.
    pub first_line_exceeds_limit: bool,
    /// Applied line limit.
    pub max_lines: usize,
    /// Applied byte limit.
    pub max_bytes: usize,
}

/// Truncation limits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct TruncationOptions {
    /// Maximum number of lines.
    pub max_lines: Option<usize>,
    /// Maximum number of UTF-8 bytes.
    pub max_bytes: Option<usize>,
}

fn limits(options: TruncationOptions) -> (usize, usize) {
    (
        options.max_lines.unwrap_or(DEFAULT_MAX_LINES),
        options.max_bytes.unwrap_or(DEFAULT_MAX_BYTES),
    )
}

fn split_lines_for_counting(content: &str) -> Vec<&str> {
    if content.is_empty() {
        return Vec::new();
    }
    let mut lines = content.split('\n').collect::<Vec<_>>();
    if content.ends_with('\n') {
        lines.pop();
    }
    lines
}

fn untruncated(
    content: &str,
    total_lines: usize,
    total_bytes: usize,
    max_lines: usize,
    max_bytes: usize,
) -> TruncationResult {
    TruncationResult {
        content: content.to_owned(),
        truncated: false,
        truncated_by: None,
        total_lines,
        total_bytes,
        output_lines: total_lines,
        output_bytes: total_bytes,
        last_line_partial: false,
        first_line_exceeds_limit: false,
        max_lines,
        max_bytes,
    }
}

/// Format bytes as a human-readable size.
#[must_use]
pub fn format_size(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes}B")
    } else if bytes < 1024 * 1024 {
        format!("{}KB", to_fixed_one(bytes as f64 / 1024.0))
    } else {
        format!("{}MB", to_fixed_one(bytes as f64 / (1024.0 * 1024.0)))
    }
}

/// Truncate content from the head, retaining complete lines only.
#[must_use]
pub fn truncate_head(content: &str, options: TruncationOptions) -> TruncationResult {
    let (max_lines, max_bytes) = limits(options);
    let total_bytes = utf8_len(content);
    let lines = split_lines_for_counting(content);
    let total_lines = lines.len();
    if total_lines <= max_lines && total_bytes <= max_bytes {
        return untruncated(content, total_lines, total_bytes, max_lines, max_bytes);
    }
    let first_line_bytes = lines.first().map_or(0, |line| utf8_len(line));
    if first_line_bytes > max_bytes {
        return TruncationResult {
            content: String::new(),
            truncated: true,
            truncated_by: Some(TruncatedBy::Bytes),
            total_lines,
            total_bytes,
            output_lines: 0,
            output_bytes: 0,
            last_line_partial: false,
            first_line_exceeds_limit: true,
            max_lines,
            max_bytes,
        };
    }

    let mut output = Vec::<&str>::new();
    let mut output_bytes_count = 0usize;
    let mut truncated_by = TruncatedBy::Lines;
    for (index, line) in lines.iter().enumerate().take(max_lines) {
        let line_bytes = utf8_len(line) + usize::from(index > 0);
        if output_bytes_count + line_bytes > max_bytes {
            truncated_by = TruncatedBy::Bytes;
            break;
        }
        output.push(line);
        output_bytes_count += line_bytes;
    }
    if output.len() >= max_lines && output_bytes_count <= max_bytes {
        truncated_by = TruncatedBy::Lines;
    }
    let output_content = output.join("\n");
    TruncationResult {
        output_bytes: utf8_len(&output_content),
        output_lines: output.len(),
        content: output_content,
        truncated: true,
        truncated_by: Some(truncated_by),
        total_lines,
        total_bytes,
        last_line_partial: false,
        first_line_exceeds_limit: false,
        max_lines,
        max_bytes,
    }
}

fn is_blank(line: &str) -> bool {
    // LF and CR are ECMAScript whitespace even though the shared helper's
    // table omits them; blank-line detection must match `line.trim()`.
    line.chars()
        .all(|ch| ovo_ai::text::is_js_whitespace(ch) || matches!(ch, '\n' | '\r'))
}

fn truncate_string_to_bytes_from_end(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let mut start = text.len().saturating_sub(max_bytes);
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    text.get(start..).unwrap_or_default().to_owned()
}

/// Truncate content from the tail, retaining the end of the content.
#[must_use]
pub fn truncate_tail(content: &str, options: TruncationOptions) -> TruncationResult {
    let (max_lines, max_bytes) = limits(options);
    let total_bytes = utf8_len(content);
    let lines = split_lines_for_counting(content);
    let total_lines = lines.len();
    if total_lines <= max_lines && total_bytes <= max_bytes {
        return untruncated(content, total_lines, total_bytes, max_lines, max_bytes);
    }

    let mut output = Vec::<String>::new();
    let mut output_bytes_count = 0usize;
    let mut truncated_by = TruncatedBy::Lines;
    let mut last_line_partial = false;
    for index in (0..lines.len()).rev() {
        if output.len() >= max_lines {
            break;
        }
        let line = lines.get(index).copied().unwrap_or_default();
        let line_bytes = utf8_len(line) + usize::from(!output.is_empty());
        if output_bytes_count + line_bytes > max_bytes {
            truncated_by = TruncatedBy::Bytes;
            let remaining_bytes = max_bytes
                .saturating_sub(output_bytes_count)
                .saturating_sub(usize::from(!output.is_empty()));
            if output.is_empty()
                || (!is_blank(line)
                    && output.iter().all(|item| is_blank(item))
                    && remaining_bytes > 0)
            {
                let truncated_line = truncate_string_to_bytes_from_end(line, remaining_bytes);
                output_bytes_count += utf8_len(&truncated_line);
                output.insert(0, truncated_line);
                last_line_partial = true;
            }
            break;
        }
        output.insert(0, line.to_owned());
        output_bytes_count += line_bytes;
    }
    if output.len() >= max_lines && output_bytes_count <= max_bytes {
        truncated_by = TruncatedBy::Lines;
    }
    let output_content = output.join("\n");
    TruncationResult {
        output_bytes: utf8_len(&output_content),
        output_lines: output.len(),
        content: output_content,
        truncated: true,
        truncated_by: Some(truncated_by),
        total_lines,
        total_bytes,
        last_line_partial,
        first_line_exceeds_limit: false,
        max_lines,
        max_bytes,
    }
}

fn is_high_surrogate(unit: u16) -> bool {
    (0xd800..=0xdbff).contains(&unit)
}

fn is_low_surrogate(unit: u16) -> bool {
    (0xdc00..=0xdfff).contains(&unit)
}

#[expect(
    clippy::cast_sign_loss,
    reason = "negative JavaScript slice limits are clamped to zero before conversion to a Rust length"
)]
/// `sliceHead`: the leading UTF-16 code units, never splitting a surrogate pair.
#[must_use]
pub fn slice_head_units(text: &str, max_units: isize) -> String {
    let units = text.encode_utf16().collect::<Vec<_>>();
    let end = if max_units <= 0 {
        0
    } else {
        max_units as usize
    };
    let end = end.min(units.len());
    let end = if end > 0
        && end < units.len()
        && units
            .get(end - 1)
            .is_some_and(|unit| is_high_surrogate(*unit))
        && units.get(end).is_some_and(|unit| is_low_surrogate(*unit))
    {
        end - 1
    } else {
        end
    };
    String::from_utf16_lossy(units.get(..end).unwrap_or(&[]))
}
#[expect(
    clippy::cast_sign_loss,
    reason = "negative JavaScript slice limits return empty before conversion to a Rust length"
)]
#[cfg(test)]
pub(crate) fn slice_tail_units(text: &str, max_units: isize) -> String {
    if max_units <= 0 {
        return String::new();
    }
    let units = text.encode_utf16().collect::<Vec<_>>();
    let max = max_units as usize;
    let start = units.len().saturating_sub(max);
    let start = if start < units.len()
        && start > 0
        && units.get(start).is_some_and(|unit| is_low_surrogate(*unit))
        && units
            .get(start - 1)
            .is_some_and(|unit| is_high_surrogate(*unit))
    {
        start + 1
    } else {
        start
    };
    String::from_utf16_lossy(units.get(start..).unwrap_or(&[]))
}

/// Truncate one line to a UTF-16 length and append the upstream marker.
#[must_use]
#[expect(
    clippy::cast_possible_wrap,
    reason = "the character cap is a small nonnegative usize and fits the UTF-16 indexing type used here"
)]
pub fn truncate_line(line: &str, max_chars: usize) -> (String, bool) {
    if ovo_ai::text::js_len(line) <= max_chars {
        return (line.to_owned(), false);
    }
    (
        format!(
            "{}... [truncated]",
            slice_head_units(line, max_chars as isize)
        ),
        true,
    )
}

#[cfg(test)]
mod vector_tests {
    #![expect(
        clippy::indexing_slicing,
        clippy::cast_possible_truncation,
        reason = "vector replay indexes fixed-shape frozen cases"
    )]

    use ovo_testkit::support::vector_cases;

    use super::{slice_head_units, slice_tail_units};

    /// parity: TOOLS-TRUNCATE
    #[test]
    fn slice_vectors() {
        for case in vector_cases("vectors/tools/truncate.json") {
            if case["input"]["fn"] != "slice" {
                continue;
            }
            let text = case["input"]["text"].as_str().expect("text");
            let from = case["input"]["from"].as_i64().expect("from") as isize;
            let to = case["input"]["to"].as_i64().expect("to") as isize;
            let head = (from..=to)
                .map(|units| slice_head_units(text, units))
                .collect::<Vec<_>>();
            let tail = (from..=to)
                .map(|units| slice_tail_units(text, units))
                .collect::<Vec<_>>();
            let expected_head = case["expected"]["head"]
                .as_array()
                .expect("head")
                .iter()
                .map(|value| value.as_str().expect("head string").to_owned())
                .collect::<Vec<_>>();
            let expected_tail = case["expected"]["tail"]
                .as_array()
                .expect("tail")
                .iter()
                .map(|value| value.as_str().expect("tail string").to_owned())
                .collect::<Vec<_>>();
            assert_eq!(head, expected_head, "{}", case["name"]);
            assert_eq!(tail, expected_tail, "{}", case["name"]);
        }
    }
}
