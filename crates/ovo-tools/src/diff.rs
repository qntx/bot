// Ported from earendil-works/pi packages/coding-agent/src/core/tools/edit-diff.ts (MIT).
//! Display diffs and unified patches.

use crate::jsdiff::{Change, create_two_files_patch, diff_lines};

/// A display-oriented diff and the first changed line in the new file.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DiffString {
    /// Formatted display diff.
    pub diff: String,
    /// First changed line in the new file, one-based.
    pub first_changed_line: Option<usize>,
}

fn count_lines(text: &str) -> usize {
    count_line_feeds(text, 0, text.encode_utf16().count()) + 1
}

fn count_line_feeds(text: &str, _start: usize, _end: usize) -> usize {
    text.matches('\n').count()
}

fn pad_number(number: usize, width: usize) -> String {
    format!("{number:>width$}")
}

fn pad_empty(width: usize) -> String {
    " ".repeat(width)
}

#[expect(
    clippy::excessive_nesting,
    reason = "the hunk formatter keeps upstream's nested context/line-number state machine, whose branches mutate shared cursors"
)]
pub(crate) fn format_display_diff(
    parts: &[Change],
    old_start_line: usize,
    new_start_line: usize,
    line_num_width: usize,
    context_lines: usize,
) -> (Vec<String>, Option<usize>) {
    let mut output = Vec::new();
    let mut old_line_num = old_start_line;
    let mut new_line_num = new_start_line;
    let mut last_was_change = false;
    let mut first_changed_line = None;

    for (index, part) in parts.iter().enumerate() {
        let mut raw = part.value.split('\n').collect::<Vec<_>>();
        if raw.last() == Some(&"") {
            raw.pop();
        }
        if part.added || part.removed {
            if first_changed_line.is_none() {
                first_changed_line = Some(new_line_num);
            }
            for line in raw {
                if part.added {
                    output.push(format!(
                        "+{} {line}",
                        pad_number(new_line_num, line_num_width)
                    ));
                    new_line_num += 1;
                } else {
                    output.push(format!(
                        "-{} {line}",
                        pad_number(old_line_num, line_num_width)
                    ));
                    old_line_num += 1;
                }
            }
            last_was_change = true;
        } else {
            let next_is_change = parts
                .get(index + 1)
                .is_some_and(|next| next.added || next.removed);
            let has_leading_change = last_was_change;
            let has_trailing_change = next_is_change;
            if has_leading_change && has_trailing_change {
                if raw.len() <= context_lines * 2 {
                    for line in raw {
                        output.push(format!(
                            " {} {line}",
                            pad_number(old_line_num, line_num_width)
                        ));
                        old_line_num += 1;
                        new_line_num += 1;
                    }
                } else {
                    let leading = raw.len().min(context_lines);
                    for line in raw.iter().take(leading) {
                        output.push(format!(
                            " {} {line}",
                            pad_number(old_line_num, line_num_width)
                        ));
                        old_line_num += 1;
                        new_line_num += 1;
                    }
                    output.push(format!(" {} ...", pad_empty(line_num_width)));
                    let skipped = raw.len() - leading - context_lines;
                    old_line_num += skipped;
                    new_line_num += skipped;
                    for line in raw.iter().skip(raw.len() - context_lines) {
                        output.push(format!(
                            " {} {line}",
                            pad_number(old_line_num, line_num_width)
                        ));
                        old_line_num += 1;
                        new_line_num += 1;
                    }
                }
            } else if has_leading_change {
                let shown = raw.len().min(context_lines);
                for line in raw.iter().take(shown) {
                    output.push(format!(
                        " {} {line}",
                        pad_number(old_line_num, line_num_width)
                    ));
                    old_line_num += 1;
                    new_line_num += 1;
                }
                let skipped = raw.len() - shown;
                if skipped > 0 {
                    output.push(format!(" {} ...", pad_empty(line_num_width)));
                    old_line_num += skipped;
                    new_line_num += skipped;
                }
            } else if has_trailing_change {
                let skipped = raw.len().saturating_sub(context_lines);
                if skipped > 0 {
                    output.push(format!(" {} ...", pad_empty(line_num_width)));
                    old_line_num += skipped;
                    new_line_num += skipped;
                }
                for line in raw.iter().skip(skipped) {
                    output.push(format!(
                        " {} {line}",
                        pad_number(old_line_num, line_num_width)
                    ));
                    old_line_num += 1;
                    new_line_num += 1;
                }
            } else {
                old_line_num += raw.len();
                new_line_num += raw.len();
            }
            last_was_change = false;
        }
    }
    (output, first_changed_line)
}

/// Generate a display-oriented diff string with line numbers and context.
#[must_use]
pub fn generate_diff_string(
    old_content: &str,
    new_content: &str,
    context_lines: usize,
) -> DiffString {
    let width = count_lines(old_content)
        .max(count_lines(new_content))
        .to_string()
        .len();
    let parts = diff_lines(old_content, new_content);
    let (output, first_changed_line) = format_display_diff(&parts, 1, 1, width, context_lines);
    DiffString {
        diff: output.join("\n"),
        first_changed_line,
    }
}

/// Generate a standard unified patch with file headers and no timestamps.
#[must_use]
pub fn generate_unified_patch(
    path: &str,
    old_content: &str,
    new_content: &str,
    context_lines: usize,
) -> String {
    create_two_files_patch(path, old_content, new_content, context_lines)
}
