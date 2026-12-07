//! Port of the jsdiff 8.0.4 line diff and unified-patch formatting paths.

use std::collections::HashMap;
use std::rc::Rc;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Change {
    pub(crate) value: String,
    pub(crate) added: bool,
    pub(crate) removed: bool,
}

#[derive(Debug)]
struct Component {
    count: usize,
    added: bool,
    removed: bool,
    previous: Option<Rc<Self>>,
}

#[derive(Clone, Debug)]
struct PathNode {
    old_pos: isize,
    last: Option<Rc<Component>>,
}

fn add_to_path(path: &PathNode, added: bool, removed: bool, old_pos_inc: isize) -> PathNode {
    let last = path.last.as_ref().and_then(|last| {
        if last.added == added && last.removed == removed {
            Some(Rc::new(Component {
                count: last.count + 1,
                added,
                removed,
                previous: last.previous.clone(),
            }))
        } else {
            None
        }
    });
    let last = last.unwrap_or_else(|| {
        Rc::new(Component {
            count: 1,
            added,
            removed,
            previous: path.last.clone(),
        })
    });
    PathNode {
        old_pos: path.old_pos + old_pos_inc,
        last: Some(last),
    }
}

#[expect(
    clippy::cast_possible_wrap,
    reason = "token positions and diagonal indexes are bounded by the two token counts in the Myers walk"
)]
fn extract_common(
    base: &mut PathNode,
    new_tokens: &[String],
    old_tokens: &[String],
    diagonal: isize,
) -> isize {
    let new_len = new_tokens.len() as isize;
    let old_len = old_tokens.len() as isize;
    let mut old_pos = base.old_pos;
    let mut new_pos = old_pos - diagonal;
    let mut common_count = 0usize;
    while new_pos + 1 < new_len
        && old_pos + 1 < old_len
        && old_tokens.get(usize::try_from(old_pos + 1).unwrap_or(usize::MAX))
            == new_tokens.get(usize::try_from(new_pos + 1).unwrap_or(usize::MAX))
    {
        new_pos += 1;
        old_pos += 1;
        common_count += 1;
    }
    if common_count > 0 {
        base.last = Some(Rc::new(Component {
            count: common_count,
            added: false,
            removed: false,
            previous: base.last.clone(),
        }));
    }
    base.old_pos = old_pos;
    new_pos
}

fn build_values(
    last: Option<Rc<Component>>,
    new_tokens: &[String],
    old_tokens: &[String],
) -> Vec<Change> {
    let mut components = Vec::new();
    let mut cursor = last;
    while let Some(component) = cursor {
        let previous = component.previous.clone();
        components.push((component.count, component.added, component.removed));
        cursor = previous;
    }
    components.reverse();
    let mut out = Vec::new();
    let mut new_pos = 0usize;
    let mut old_pos = 0usize;
    for (count, added, removed) in components {
        if removed {
            let value = old_tokens
                .get(old_pos..old_pos.saturating_add(count))
                .unwrap_or(&[])
                .concat();
            out.push(Change {
                value,
                added,
                removed,
            });
            old_pos = old_pos.saturating_add(count);
        } else {
            let value = new_tokens
                .get(new_pos..new_pos.saturating_add(count))
                .unwrap_or(&[])
                .concat();
            out.push(Change {
                value,
                added,
                removed,
            });
            new_pos = new_pos.saturating_add(count);
            if !added {
                old_pos = old_pos.saturating_add(count);
            }
        }
    }
    out
}

fn tokenize_lines(value: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut start = 0usize;
    for (index, ch) in value.char_indices() {
        if ch == '\n' {
            tokens.push(value[start..=index].to_owned());
            start = index + 1;
        }
    }
    if start < value.len() {
        tokens.push(value[start..].to_owned());
    }
    tokens
        .into_iter()
        .filter(|token| !token.is_empty())
        .collect()
}

/// `Diff.diffLines` without options.
#[expect(
    clippy::cast_possible_wrap,
    reason = "token counts and edit distances are bounded by the two input line counts"
)]
pub(crate) fn diff_lines(old_text: &str, new_text: &str) -> Vec<Change> {
    let old_tokens = tokenize_lines(old_text);
    let new_tokens = tokenize_lines(new_text);
    let new_len = new_tokens.len() as isize;
    let old_len = old_tokens.len() as isize;
    let mut edit_length = 1isize;
    let max_edit_length = new_len + old_len;
    let mut best = HashMap::<isize, PathNode>::new();
    best.insert(
        0,
        PathNode {
            old_pos: -1,
            last: None,
        },
    );
    if let Some(initial) = best.get_mut(&0) {
        let new_pos = extract_common(initial, &new_tokens, &old_tokens, 0);
        if initial.old_pos + 1 >= old_len && new_pos + 1 >= new_len {
            return build_values(initial.last.clone(), &new_tokens, &old_tokens);
        }
    }

    let mut min_diagonal = isize::MIN / 4;
    let mut max_diagonal = isize::MAX / 4;
    while edit_length <= max_edit_length {
        let low = max_isize(min_diagonal, -edit_length);
        let high = min_isize(max_diagonal, edit_length);
        let mut diagonal = low;
        while diagonal <= high {
            let remove_path = best.remove(&(diagonal - 1));
            let add_path = best.get(&(diagonal + 1)).cloned();
            let can_add = add_path.as_ref().is_some_and(|path| {
                let new_pos = path.old_pos - diagonal;
                0 <= new_pos && new_pos < new_len
            });
            let can_remove = remove_path
                .as_ref()
                .is_some_and(|path| path.old_pos + 1 < old_len);
            if !can_add && !can_remove {
                best.remove(&diagonal);
                diagonal += 2;
                continue;
            }
            let mut base = if !can_remove
                || (can_add
                    && remove_path
                        .as_ref()
                        .zip(add_path.as_ref())
                        .is_some_and(|(remove, add)| remove.old_pos < add.old_pos))
            {
                add_to_path(
                    add_path.as_ref().unwrap_or(&PathNode {
                        old_pos: 0,
                        last: None,
                    }),
                    true,
                    false,
                    0,
                )
            } else {
                add_to_path(
                    remove_path.as_ref().unwrap_or(&PathNode {
                        old_pos: 0,
                        last: None,
                    }),
                    false,
                    true,
                    1,
                )
            };
            let new_pos = extract_common(&mut base, &new_tokens, &old_tokens, diagonal);
            if base.old_pos + 1 >= old_len && new_pos + 1 >= new_len {
                return build_values(base.last, &new_tokens, &old_tokens);
            }
            best.insert(diagonal, base.clone());
            if base.old_pos + 1 >= old_len {
                max_diagonal = min_isize(max_diagonal, diagonal - 1);
            }
            if new_pos + 1 >= new_len {
                min_diagonal = max_isize(min_diagonal, diagonal + 1);
            }
            diagonal += 2;
        }
        edit_length += 1;
    }
    Vec::new()
}

const fn max_isize(left: isize, right: isize) -> isize {
    if left > right { left } else { right }
}

const fn min_isize(left: isize, right: isize) -> isize {
    if left < right { left } else { right }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Hunk {
    pub(crate) old_start: isize,
    pub(crate) old_lines: usize,
    pub(crate) new_start: isize,
    pub(crate) new_lines: usize,
    pub(crate) lines: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Patch {
    pub(crate) old_file_name: String,
    pub(crate) new_file_name: String,
    pub(crate) hunks: Vec<Hunk>,
}

fn split_patch_lines(text: &str) -> Vec<String> {
    let has_trailing = text.ends_with('\n');
    let mut result = text
        .split('\n')
        .map(|line| format!("{line}\n"))
        .collect::<Vec<_>>();
    if has_trailing {
        result.pop();
    } else if let Some(last) = result.pop() {
        result.push(last.strip_suffix('\n').unwrap_or(&last).to_owned());
    }
    result
}

/// jsdiff `structuredPatch` with default line equality.
#[expect(
    clippy::cast_possible_wrap,
    reason = "hunk positions and line counts are bounded by the two input line counts"
)]
#[expect(
    clippy::excessive_nesting,
    reason = "hunk positions and line counts are bounded by the two input line counts"
)]
pub(crate) fn structured_patch(
    old_file_name: &str,
    new_file_name: &str,
    old_text: &str,
    new_text: &str,
    context: usize,
) -> Patch {
    let mut diff = diff_lines(old_text, new_text);
    diff.push(Change {
        value: String::new(),
        added: false,
        removed: false,
    });
    let mut hunks = Vec::new();
    let mut old_range_start = 0isize;
    let mut new_range_start = 0isize;
    let mut cur_range = Vec::<String>::new();
    let mut old_line = 1isize;
    let mut new_line = 1isize;
    let mut previous_lines = Vec::<String>::new();
    for (index, current) in diff.iter().enumerate() {
        let lines = if current.value.is_empty() {
            Vec::new()
        } else {
            split_patch_lines(&current.value)
        };
        if current.added || current.removed {
            if old_range_start == 0 {
                old_range_start = old_line;
                new_range_start = new_line;
                if index > 0 {
                    cur_range = if context > 0 {
                        previous_lines
                            .iter()
                            .skip(previous_lines.len().saturating_sub(context))
                            .map(|entry| format!(" {entry}"))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    old_range_start -= cur_range.len() as isize;
                    new_range_start -= cur_range.len() as isize;
                }
            }
            for line in &lines {
                cur_range.push(format!("{}{line}", if current.added { '+' } else { '-' }));
            }
            if current.added {
                new_line += lines.len() as isize;
            } else {
                old_line += lines.len() as isize;
            }
        } else {
            if old_range_start != 0 {
                if lines.len() <= context * 2 && index < diff.len().saturating_sub(2) {
                    for line in &lines {
                        cur_range.push(format!(" {line}"));
                    }
                } else {
                    let context_size = lines.len().min(context);
                    for line in lines.iter().take(context_size) {
                        cur_range.push(format!(" {line}"));
                    }
                    hunks.push(Hunk {
                        old_start: old_range_start,
                        old_lines: usize::try_from(old_line - old_range_start).unwrap_or(0)
                            + context_size,
                        new_start: new_range_start,
                        new_lines: usize::try_from(new_line - new_range_start).unwrap_or(0)
                            + context_size,
                        lines: std::mem::take(&mut cur_range),
                    });
                    old_range_start = 0;
                    new_range_start = 0;
                }
            }
            old_line += lines.len() as isize;
            new_line += lines.len() as isize;
        }
        previous_lines = lines;
    }

    for hunk in &mut hunks {
        let mut index = 0usize;
        while index < hunk.lines.len() {
            if hunk
                .lines
                .get(index)
                .is_some_and(|line| line.ends_with('\n'))
            {
                if let Some(line) = hunk.lines.get_mut(index) {
                    line.pop();
                }
            } else {
                hunk.lines
                    .insert(index + 1, String::from("\\ No newline at end of file"));
                index += 1;
            }
            index += 1;
        }
    }
    Patch {
        old_file_name: old_file_name.to_owned(),
        new_file_name: new_file_name.to_owned(),
        hunks,
    }
}

/// jsdiff `formatPatch(..., FILE_HEADERS_ONLY)`.
pub(crate) fn format_patch_file_headers_only(patch: &Patch) -> String {
    let mut out = vec![
        format!("--- {}", patch.old_file_name),
        format!("+++ {}", patch.new_file_name),
    ];
    for hunk in &patch.hunks {
        let old_start = if hunk.old_lines == 0 {
            hunk.old_start - 1
        } else {
            hunk.old_start
        };
        let new_start = if hunk.new_lines == 0 {
            hunk.new_start - 1
        } else {
            hunk.new_start
        };
        out.push(format!(
            "@@ -{},{} +{},{} @@",
            old_start, hunk.old_lines, new_start, hunk.new_lines
        ));
        out.extend(hunk.lines.iter().cloned());
    }
    format!("{}\n", out.join("\n"))
}

/// jsdiff `createTwoFilesPatch(..., FILE_HEADERS_ONLY)`.
pub(crate) fn create_two_files_patch(
    path: &str,
    old_text: &str,
    new_text: &str,
    context: usize,
) -> String {
    format_patch_file_headers_only(&structured_patch(path, path, old_text, new_text, context))
}
