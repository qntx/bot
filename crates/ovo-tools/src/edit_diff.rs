// Ported from earendil-works/pi packages/coding-agent/src/core/tools/edit-diff.ts (MIT).
//! Exact-edit matching, line-ending preservation, and edit-scoped diffs.

use std::borrow::Cow;

use ovo_ai::text::{js_len, js_trim_end};
use unicode_normalization::UnicodeNormalization;

use crate::diff::{count_lines, format_display_diff};
use crate::jsdiff::{
    Hunk, Patch, diff_lines, format_patch_file_headers_only, structured_patch_from_diff,
};
use crate::text::{utf16_index_of, utf16_last_index_of, utf16_slice};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Edit {
    pub(crate) old_text: String,
    pub(crate) new_text: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TextReplacement {
    edit_index: Option<usize>,
    match_index: usize,
    match_length: usize,
    new_text: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AppliedEdits {
    new_content: String,
    replacements: Vec<TextReplacement>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AppliedEditWithDiff {
    pub(crate) new_content: String,
    pub(crate) diff: EditDiff,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EditDiff {
    pub(crate) diff: String,
    pub(crate) patch: String,
    pub(crate) first_changed_line: Option<usize>,
}

fn normalize_to_lf(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

fn utf16_char_at(text: &str, index: usize) -> Option<char> {
    let mut units = 0usize;
    for ch in text.chars() {
        let end = units + ch.len_utf16();
        if index >= units && index < end {
            return Some(ch);
        }
        units = end;
    }
    None
}

fn apply_replacements_to_original(original: &str, replacements: &[TextReplacement]) -> String {
    let mut crlf_before = 0usize;
    let mut next_crlf = utf16_index_of(original, "\r\n", 0);
    let mut to_original = |offset: usize| -> usize {
        while let Some(crlf) = next_crlf
            && crlf.saturating_sub(crlf_before) < offset
        {
            crlf_before += 1;
            next_crlf = utf16_index_of(original, "\r\n", crlf.saturating_add(2));
        }
        offset + crlf_before
    };

    let mut output = String::with_capacity(original.len());
    let mut ends_with_cr = false;
    let push = |part: &str, buffer: &mut String, output_ends_with_cr: &mut bool| {
        if part.is_empty() {
            return;
        }
        if *output_ends_with_cr && part.starts_with('\n') {
            buffer.push('\n');
        }
        *output_ends_with_cr = part.ends_with('\r');
        buffer.push_str(part);
    };

    let mut position = 0usize;
    for replacement in replacements {
        let start = to_original(replacement.match_index);
        push(
            utf16_slice(original, position, start),
            &mut output,
            &mut ends_with_cr,
        );
        let ending = line_ending_at(original, start);
        if ending == "\n" {
            push(&replacement.new_text, &mut output, &mut ends_with_cr);
        } else {
            push(
                &replacement.new_text.replace('\n', ending),
                &mut output,
                &mut ends_with_cr,
            );
        }
        position = to_original(replacement.match_index + replacement.match_length);
    }
    push(
        utf16_slice(original, position, usize::MAX),
        &mut output,
        &mut ends_with_cr,
    );
    output
}

fn line_ending_at(content: &str, offset: usize) -> &'static str {
    let line_feed = utf16_index_of(content, "\n", offset)
        .or_else(|| utf16_last_index_of(content, "\n", offset));
    let Some(index) = line_feed else {
        return if content.contains('\r') { "\r" } else { "\n" };
    };
    if index > 0 && utf16_char_at(content, index - 1) == Some('\r') {
        "\r\n"
    } else {
        "\n"
    }
}

fn normalize_for_fuzzy_match(text: &str) -> String {
    let normalized = text.nfkc().collect::<String>();
    normalized
        .split('\n')
        .map(js_trim_end)
        .collect::<Vec<_>>()
        .join("\n")
        .chars()
        .map(|ch| match ch {
            '\u{2018}' | '\u{2019}' | '\u{201a}' | '\u{201b}' => '\'',
            '\u{201c}' | '\u{201d}' | '\u{201e}' | '\u{201f}' => '"',
            '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' | '\u{2014}' | '\u{2015}'
            | '\u{2212}' => '-',
            '\u{a0}' | '\u{2002}'..='\u{200a}' | '\u{202f}' | '\u{205f}' | '\u{3000}' => ' ',
            _ => ch,
        })
        .collect()
}

fn split_lines_with_endings(content: &str) -> Vec<String> {
    if content.is_empty() {
        return Vec::new();
    }
    content.split_inclusive('\n').map(str::to_owned).collect()
}

#[derive(Clone, Copy, Debug)]
struct LineSpan {
    start: usize,
    end: usize,
}

fn line_spans(content: &str) -> Vec<LineSpan> {
    let mut offset = 0usize;
    split_lines_with_endings(content)
        .into_iter()
        .map(|line| {
            let end = offset + js_len(&line);
            let span = LineSpan { start: offset, end };
            offset = end;
            span
        })
        .collect()
}

fn replacement_line_range(
    lines: &[LineSpan],
    replacement: &TextReplacement,
) -> Result<(usize, usize), String> {
    let start = replacement.match_index;
    let end = replacement.match_index + replacement.match_length;
    let mut start_line = None;
    for (index, line) in lines.iter().enumerate() {
        if start >= line.start && start < line.end {
            start_line = Some(index);
            break;
        }
    }
    let Some(mut end_line) = start_line else {
        return Err(String::from(
            "Replacement range is outside the base content.",
        ));
    };
    while end_line < lines.len() && lines.get(end_line).is_some_and(|line| line.end < end) {
        end_line += 1;
    }
    if end_line >= lines.len() {
        return Err(String::from(
            "Replacement range is outside the base content.",
        ));
    }
    Ok((start_line.unwrap_or(0), end_line + 1))
}

fn apply_replacements(content: &str, replacements: &[TextReplacement], offset: usize) -> String {
    let mut result = content.to_owned();
    for replacement in replacements.iter().rev() {
        let index = replacement.match_index.saturating_sub(offset);
        let end = index + replacement.match_length;
        result = format!(
            "{}{}{}",
            utf16_slice(&result, 0, index),
            replacement.new_text,
            utf16_slice(&result, end, usize::MAX)
        );
    }
    result
}

fn widen_replacements_to_lines(
    original: &str,
    base: &str,
    replacements: &[TextReplacement],
) -> Result<Vec<TextReplacement>, String> {
    let original_lines = line_spans(original);
    let base_lines = line_spans(base);
    if original_lines.len() != base_lines.len() {
        return Err(String::from(
            "Cannot preserve unchanged lines because the base content has a different line count.",
        ));
    }
    let mut groups: Vec<(usize, usize, Vec<TextReplacement>)> = Vec::new();
    let mut sorted = replacements.to_vec();
    sorted.sort_by_key(|replacement| replacement.match_index);
    for replacement in sorted {
        let (start_line, end_line) = replacement_line_range(&base_lines, &replacement)?;
        if let Some((_, group_end, group_replacements)) = groups.last_mut()
            && start_line < *group_end
        {
            *group_end = (*group_end).max(end_line);
            group_replacements.push(replacement);
            continue;
        }
        groups.push((start_line, end_line, vec![replacement]));
    }
    let mut out = Vec::new();
    for (start_line, end_line, group_replacements) in groups {
        let Some(base_start_line) = base_lines.get(start_line) else {
            continue;
        };
        let Some(base_end_line) = base_lines.get(end_line.saturating_sub(1)) else {
            continue;
        };
        let Some(original_start_line) = original_lines.get(start_line) else {
            continue;
        };
        let Some(original_end_line) = original_lines.get(end_line.saturating_sub(1)) else {
            continue;
        };
        let group_start = base_start_line.start;
        let group_end = base_end_line.end;
        out.push(TextReplacement {
            edit_index: None,
            match_index: original_start_line.start,
            match_length: original_end_line.end - original_start_line.start,
            new_text: apply_replacements(
                utf16_slice(base, group_start, group_end),
                &group_replacements,
                group_start,
            ),
        });
    }
    Ok(out)
}

struct FuzzyMatch {
    found: bool,
    index: usize,
    match_length: usize,
    used_fuzzy: bool,
}

fn fuzzy_find_in_normalized(fuzzy_content: &str, old_text: &str) -> FuzzyMatch {
    if let Some(index) = utf16_index_of(fuzzy_content, old_text, 0) {
        return FuzzyMatch {
            found: true,
            index,
            match_length: js_len(old_text),
            used_fuzzy: false,
        };
    }
    let fuzzy_old = normalize_for_fuzzy_match(old_text);
    if let Some(index) = utf16_index_of(fuzzy_content, &fuzzy_old, 0) {
        return FuzzyMatch {
            found: true,
            index,
            match_length: js_len(&fuzzy_old),
            used_fuzzy: true,
        };
    }
    FuzzyMatch {
        found: false,
        index: 0,
        match_length: 0,
        used_fuzzy: false,
    }
}

fn fuzzy_find_text(
    content: &str,
    fuzzy_content: &mut Option<String>,
    old_text: &str,
) -> FuzzyMatch {
    if let Some(index) = utf16_index_of(content, old_text, 0) {
        return FuzzyMatch {
            found: true,
            index,
            match_length: js_len(old_text),
            used_fuzzy: false,
        };
    }
    let normalized = fuzzy_content.get_or_insert_with(|| normalize_for_fuzzy_match(content));
    let fuzzy_old = normalize_for_fuzzy_match(old_text);
    if let Some(index) = utf16_index_of(normalized, &fuzzy_old, 0) {
        return FuzzyMatch {
            found: true,
            index,
            match_length: js_len(&fuzzy_old),
            used_fuzzy: true,
        };
    }
    FuzzyMatch {
        found: false,
        index: 0,
        match_length: 0,
        used_fuzzy: false,
    }
}

fn count_occurrences(fuzzy_content: &str, old_text: &str) -> usize {
    let fuzzy_old = normalize_for_fuzzy_match(old_text);
    if fuzzy_old.is_empty() {
        return js_len(fuzzy_content).saturating_sub(1);
    }
    fuzzy_content.split(&fuzzy_old).count().saturating_sub(1)
}

fn not_found_error(path: &str, index: usize, total: usize) -> String {
    if total == 1 {
        format!(
            "Could not find the exact text in {path}. The old text must match exactly including all whitespace and newlines."
        )
    } else {
        format!(
            "Could not find edits[{index}] in {path}. The oldText must match exactly including all whitespace and newlines."
        )
    }
}

fn duplicate_error(path: &str, index: usize, total: usize, occurrences: usize) -> String {
    if total == 1 {
        format!(
            "Found {occurrences} occurrences of the text in {path}. The text must be unique. Please provide more context to make it unique."
        )
    } else {
        format!(
            "Found {occurrences} occurrences of edits[{index}] in {path}. Each oldText must be unique. Please provide more context to make it unique."
        )
    }
}

fn apply_edits_to_normalized_content(
    normalized_content: &str,
    edits: &[Edit],
    path: &str,
) -> Result<AppliedEdits, String> {
    let normalized_edits = edits
        .iter()
        .map(|edit| Edit {
            old_text: normalize_to_lf(&edit.old_text),
            new_text: normalize_to_lf(&edit.new_text),
        })
        .collect::<Vec<_>>();
    for (index, edit) in normalized_edits.iter().enumerate() {
        if edit.old_text.is_empty() {
            return Err(if normalized_edits.len() == 1 {
                format!("oldText must not be empty in {path}.")
            } else {
                format!("edits[{index}].oldText must not be empty in {path}.")
            });
        }
    }

    let mut fuzzy_base: Option<String> = None;
    let initial = normalized_edits
        .iter()
        .map(|edit| fuzzy_find_text(normalized_content, &mut fuzzy_base, &edit.old_text))
        .collect::<Vec<_>>();
    let used_fuzzy = initial.iter().any(|result| result.used_fuzzy);

    let mut matched = Vec::new();
    for (index, (edit, init)) in normalized_edits.iter().zip(initial).enumerate() {
        let result = if used_fuzzy {
            let base =
                fuzzy_base.get_or_insert_with(|| normalize_for_fuzzy_match(normalized_content));
            fuzzy_find_in_normalized(base, &edit.old_text)
        } else {
            init
        };
        if !result.found {
            return Err(not_found_error(path, index, normalized_edits.len()));
        }
        let fuzzy = fuzzy_base.get_or_insert_with(|| normalize_for_fuzzy_match(normalized_content));
        let occurrences = count_occurrences(fuzzy, &edit.old_text);
        if occurrences > 1 {
            return Err(duplicate_error(
                path,
                index,
                normalized_edits.len(),
                occurrences,
            ));
        }
        matched.push((
            index,
            TextReplacement {
                edit_index: Some(index),
                match_index: result.index,
                match_length: result.match_length,
                new_text: edit.new_text.clone(),
            },
        ));
    }
    matched.sort_by_key(|(_, replacement)| replacement.match_index);
    for pair in matched.windows(2) {
        if let [previous, current] = pair
            && previous.1.match_index + previous.1.match_length > current.1.match_index
        {
            return Err(format!(
                "edits[{}] and edits[{}] overlap in {path}. Merge them into one edit or target disjoint regions.",
                previous.0, current.0
            ));
        }
    }
    let replacements_only = matched
        .into_iter()
        .map(|(_, replacement)| replacement)
        .collect::<Vec<_>>();
    let replacements = if used_fuzzy {
        let base = fuzzy_base.as_deref().unwrap_or(normalized_content);
        widen_replacements_to_lines(normalized_content, base, &replacements_only)?
    } else {
        replacements_only
    };
    let new_content = apply_replacements(normalized_content, &replacements, 0);
    if normalized_content == new_content {
        return Err(if normalized_edits.len() == 1 {
            format!(
                "No changes made to {path}. The replacement produced identical content. This might indicate an issue with special characters or the text not existing as expected."
            )
        } else {
            format!("No changes made to {path}. The replacements produced identical content.")
        });
    }
    Ok(AppliedEdits {
        new_content,
        replacements,
    })
}

pub(crate) fn apply_edits_with_diff(
    path: &str,
    content: &str,
    edits: &[Edit],
) -> Result<AppliedEditWithDiff, String> {
    let has_cr = content.contains('\r');
    let normalized = if has_cr {
        Cow::Owned(normalize_to_lf(content))
    } else {
        Cow::Borrowed(content)
    };
    let applied = apply_edits_to_normalized_content(&normalized, edits, path)?;
    let diff = generate_edit_diff(
        path,
        &normalized,
        &applied.new_content,
        &applied.replacements,
    );
    let new_content = if has_cr {
        apply_replacements_to_original(content, &applied.replacements)
    } else {
        applied.new_content
    };
    Ok(AppliedEditWithDiff { new_content, diff })
}

fn count_line_feeds_utf16(text: &str, start: usize, end: usize) -> usize {
    utf16_slice(text, start, end).matches('\n').count()
}

const DIFF_WINDOW_MARGIN_LINES: usize = 32;

#[derive(Clone, Copy, Debug)]
struct DiffWindow {
    old_start: usize,
    old_end: usize,
    old_line: usize,
    new_start: usize,
    new_end: usize,
    new_line: usize,
}

fn line_start_before(text: &str, offset: usize) -> usize {
    if offset == 0 {
        0
    } else {
        utf16_last_index_of(text, "\n", offset - 1).map_or(0, |index| index + 1)
    }
}

#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "replacement byte and line deltas are bounded by the finite edited input before signed conversion"
)]
fn diff_windows(base: &str, replacements: &[TextReplacement]) -> Vec<DiffWindow> {
    let mut windows = Vec::<DiffWindow>::new();
    let mut offset_delta = 0isize;
    let mut line_delta = 0isize;
    let mut cursor_offset = 0usize;
    let mut cursor_line = 0usize;
    for replacement in replacements {
        let match_end = replacement.match_index + replacement.match_length;
        let mut start = line_start_before(base, replacement.match_index);
        for _ in 0..DIFF_WINDOW_MARGIN_LINES {
            if start == 0 {
                break;
            }
            start = line_start_before(base, start - 1);
        }
        let mut end = match_end;
        for index in 0..=DIFF_WINDOW_MARGIN_LINES {
            if end >= js_len(base) {
                break;
            }
            let from = if index == 0 {
                match_end.saturating_sub(1).max(replacement.match_index)
            } else {
                end
            };
            end = utf16_index_of(base, "\n", from)
                .map_or_else(|| js_len(base), |line_feed| line_feed + 1);
        }
        let replacement_offset_delta =
            js_len(&replacement.new_text) as isize - replacement.match_length as isize;
        let replacement_line_delta =
            count_line_feeds_utf16(&replacement.new_text, 0, js_len(&replacement.new_text))
                as isize
                - count_line_feeds_utf16(base, replacement.match_index, match_end) as isize;
        if let Some(previous) = windows.last_mut()
            && start <= previous.old_end
        {
            previous.old_end = previous.old_end.max(end);
            previous.new_end = (previous.old_end as isize + offset_delta + replacement_offset_delta)
                .max(0) as usize;
        } else {
            cursor_line += count_line_feeds_utf16(base, cursor_offset, start);
            cursor_offset = start;
            windows.push(DiffWindow {
                old_start: start,
                old_end: end,
                old_line: cursor_line,
                new_start: (start as isize + offset_delta).max(0) as usize,
                new_end: (end as isize + offset_delta + replacement_offset_delta).max(0) as usize,
                new_line: (cursor_line as isize + line_delta).max(0) as usize,
            });
        }
        offset_delta += replacement_offset_delta;
        line_delta += replacement_line_delta;
    }
    windows
}

#[expect(
    clippy::cast_possible_wrap,
    reason = "line numbers and deltas are bounded by the base and replacement line counts"
)]
fn generate_edit_diff(
    path: &str,
    base_content: &str,
    new_content: &str,
    replacements: &[TextReplacement],
) -> EditDiff {
    let width = count_lines(base_content)
        .max(count_lines(new_content))
        .to_string()
        .len();
    let skip_marker = format!(" {} ...", " ".repeat(width));
    let mut output = Vec::<String>::new();
    let mut hunks = Vec::<Hunk>::new();
    let mut first_changed = None;
    for window in diff_windows(base_content, replacements) {
        let old_text = utf16_slice(base_content, window.old_start, window.old_end);
        let new_text = utf16_slice(new_content, window.new_start, window.new_end);
        let parts = diff_lines(old_text, new_text);
        let (mut shown, shown_first) =
            format_display_diff(&parts, window.old_line + 1, window.new_line + 1, width, 4);
        if first_changed.is_none() {
            first_changed = shown_first;
        }
        if output.last() == Some(&skip_marker) && shown.first() == Some(&skip_marker) {
            shown.remove(0);
        }
        output.extend(shown);
        let patch = structured_patch_from_diff(path, path, &parts, 4);
        for hunk in patch.hunks {
            hunks.push(Hunk {
                old_start: hunk.old_start + window.old_line as isize,
                new_start: hunk.new_start + window.new_line as isize,
                ..hunk
            });
        }
    }
    let patch = format_patch_file_headers_only(&Patch {
        old_file_name: path.to_owned(),
        new_file_name: path.to_owned(),
        hunks,
    });
    EditDiff {
        diff: output.join("\n"),
        patch,
        first_changed_line: first_changed,
    }
}

#[cfg(test)]
mod vector_tests {
    #![expect(
        clippy::needless_pass_by_value,
        clippy::disallowed_methods,
        clippy::panic,
        clippy::indexing_slicing,
        clippy::cast_possible_truncation,
        clippy::excessive_nesting,
        reason = "vector replay indexes fixed-shape frozen cases and prints diagnostics"
    )]

    use ovo_testkit::support::{js_value_eq, vector_cases};
    use serde_json::{Map, Value, json};

    use super::*;
    use crate::diff::{generate_diff_string, generate_unified_patch};

    fn diff_json(value: crate::diff::DiffString) -> Value {
        let mut object = Map::new();
        object.insert(String::from("diff"), json!(value.diff));
        if let Some(line) = value.first_changed_line {
            object.insert(String::from("firstChangedLine"), json!(line));
        }
        Value::Object(object)
    }

    fn edit_diff_json(value: EditDiff) -> Value {
        let mut object = Map::new();
        object.insert(String::from("diff"), json!(value.diff));
        object.insert(String::from("patch"), json!(value.patch));
        if let Some(line) = value.first_changed_line {
            object.insert(String::from("firstChangedLine"), json!(line));
        }
        Value::Object(object)
    }

    fn replacement_json(replacement: &TextReplacement) -> Value {
        let mut object = Map::new();
        if let Some(index) = replacement.edit_index {
            object.insert(String::from("editIndex"), json!(index));
        }
        object.insert(String::from("matchIndex"), json!(replacement.match_index));
        object.insert(String::from("matchLength"), json!(replacement.match_length));
        object.insert(String::from("newText"), json!(replacement.new_text));
        Value::Object(object)
    }

    fn replacements_json(replacements: &[TextReplacement]) -> Value {
        Value::Array(replacements.iter().map(replacement_json).collect())
    }

    fn parse_edits(input: &Value) -> Vec<Edit> {
        input["edits"]
            .as_array()
            .expect("edits")
            .iter()
            .map(|edit| Edit {
                old_text: edit["oldText"].as_str().expect("oldText").to_owned(),
                new_text: edit["newText"].as_str().expect("newText").to_owned(),
            })
            .collect()
    }

    fn applied_json(applied: &AppliedEdits) -> Value {
        json!({
            "newContent": applied.new_content,
            "replacements": replacements_json(&applied.replacements),
        })
    }

    fn apply_case(content: &str, edits: &[Edit]) -> Value {
        match apply_edits_to_normalized_content(content, edits, "f.txt") {
            Ok(applied) => {
                let mut object = Map::new();
                object.insert(String::from("newContent"), json!(applied.new_content));
                object.insert(
                    String::from("replacements"),
                    replacements_json(&applied.replacements),
                );
                object.insert(
                    String::from("editDiff"),
                    edit_diff_json(generate_edit_diff(
                        "f.txt",
                        content,
                        &applied.new_content,
                        &applied.replacements,
                    )),
                );
                object.insert(
                    String::from("diffString"),
                    diff_json(generate_diff_string(content, &applied.new_content, 4)),
                );
                object.insert(
                    String::from("patch"),
                    json!(generate_unified_patch(
                        "f.txt",
                        content,
                        &applied.new_content,
                        4
                    )),
                );
                Value::Object(object)
            }
            Err(error) => json!({"error": error}),
        }
    }

    fn assert_case(name: &str, actual: &Value, expected: &Value) {
        assert!(
            js_value_eq(actual, expected),
            "{name}\nactual:   {}\nexpected: {}",
            serde_json::to_string_pretty(actual).expect("actual json"),
            serde_json::to_string_pretty(expected).expect("expected json"),
        );
    }

    /// parity: TOOLS-EDIT-DIFF
    #[test]
    fn edit_diff_vectors() {
        for case in vector_cases("vectors/tools/edit-diff.json") {
            let name = case["name"].as_str().expect("name").to_owned();
            let input = &case["input"];
            let expected = &case["expected"];
            match input["fn"].as_str().expect("fn") {
                "diff" => {
                    let old = input["oldContent"].as_str().expect("old");
                    let new = input["newContent"].as_str().expect("new");
                    let path = input["path"].as_str().expect("path");
                    assert_case(
                        &name,
                        &json!({
                            "diffString": diff_json(generate_diff_string(old, new, 4)),
                            "diffString1": diff_json(generate_diff_string(old, new, 1)),
                            "patch": generate_unified_patch(path, old, new, 4),
                            "patch0": generate_unified_patch(path, old, new, 0),
                        }),
                        expected,
                    );
                }
                "applyEdits" => {
                    let actual = apply_case(
                        input["content"].as_str().expect("content"),
                        &parse_edits(input),
                    );
                    assert_case(&name, &actual, expected);
                }
                "lineEndings" => {
                    let original = input["original"].as_str().expect("original");
                    let normalized = normalize_to_lf(original);
                    let edits = [Edit {
                        old_text: input["oldText"].as_str().expect("oldText").to_owned(),
                        new_text: input["newText"].as_str().expect("newText").to_owned(),
                    }];
                    let actual =
                        match apply_edits_to_normalized_content(&normalized, &edits, "f.txt") {
                            Ok(applied) => {
                                let mut value = applied_json(&applied);
                                value["written"] = json!(apply_replacements_to_original(
                                    original,
                                    &applied.replacements
                                ));
                                value
                            }
                            Err(error) => json!({"error": error}),
                        };
                    assert_case(&name, &actual, expected);
                }
                "applyReplacementsToOriginal" => {
                    let replacements = input["replacements"]
                        .as_array()
                        .expect("replacements")
                        .iter()
                        .map(|item| TextReplacement {
                            edit_index: item
                                .get("editIndex")
                                .and_then(Value::as_u64)
                                .map(|v| v as usize),
                            match_index: item["matchIndex"].as_u64().expect("matchIndex") as usize,
                            match_length: item["matchLength"].as_u64().expect("matchLength")
                                as usize,
                            new_text: item["newText"].as_str().expect("newText").to_owned(),
                        })
                        .collect::<Vec<_>>();
                    assert_case(
                        &name,
                        &json!({"written": apply_replacements_to_original(input["original"].as_str().expect("original"), &replacements)}),
                        expected,
                    );
                }
                "normalizeForFuzzyMatch" => {
                    let texts = input["texts"]
                        .as_array()
                        .expect("texts")
                        .iter()
                        .map(|text| json!(normalize_for_fuzzy_match(text.as_str().expect("text"))))
                        .collect::<Vec<_>>();
                    assert_case(&name, &json!({"texts": texts}), expected);
                }
                other => panic!("unexpected edit-diff fn {other}"),
            }
        }
    }
}
