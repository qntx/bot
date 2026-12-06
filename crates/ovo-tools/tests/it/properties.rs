//! Property tests for truncation, editing, and path resolution.

use std::sync::Arc;

use futures::StreamExt;
use ovo_agent::{AgentTool, ToolCallRequest, ToolRunEvent};
use ovo_tools::{
    EditTool, LocalExecutor, ToolContext, TruncatedBy, TruncationOptions, resolve_read_path,
    resolve_to_cwd, truncate_head, truncate_tail,
};
use proptest::prelude::*;
use proptest::strategy::{Strategy, ValueTree};
use serde_json::json;
use tokio_util::sync::CancellationToken;

fn options(max_lines: usize, max_bytes: usize) -> TruncationOptions {
    let mut options = TruncationOptions::default();
    options.max_lines = Some(max_lines);
    options.max_bytes = Some(max_bytes);
    options
}

fn split_count(content: &str) -> usize {
    if content.is_empty() {
        0
    } else {
        content.split('\n').count() - usize::from(content.ends_with('\n'))
    }
}

fn text_strategy() -> impl Strategy<Value = String> {
    proptest::collection::vec(
        prop_oneof![
            proptest::string::string_regex("[a-z]{0,8}").expect("regex"),
            proptest::string::string_regex("[é🙂]{0,4}").expect("regex"),
            Just(String::new()),
        ],
        0..10,
    )
    .prop_map(|parts| parts.join("\n"))
    .prop_flat_map(|text| {
        let suffix = if text.is_empty() { 0 } else { 3 };
        (Just(text), 0..=suffix)
    })
    .prop_map(|(mut text, ending)| {
        if ending == 1 {
            text.push('\n');
        } else if ending == 2 {
            text.push_str("\r\n");
        }
        text
    })
}

proptest! {
    /// Head truncation keeps complete lines, so retained bytes never exceed the byte cap.
    #[test]
    fn truncate_head_properties(
        text in text_strategy(),
        max_lines in 0usize..8,
        max_bytes in 0usize..80,
    ) {
        let result = truncate_head(&text, options(max_lines, max_bytes));
        prop_assert_eq!(result.output_bytes, result.content.len());
        prop_assert_eq!(result.total_bytes, text.len());
        prop_assert_eq!(result.total_lines, split_count(&text));
        prop_assert!(result.output_bytes <= max_bytes);
        prop_assert!(result.output_lines <= max_lines);
        prop_assert!(text.starts_with(&result.content) || result.content.is_empty());
        prop_assert_eq!(result.truncated, result.total_lines > max_lines || result.total_bytes > max_bytes);
        prop_assert_eq!(result.truncated_by.is_some(), result.truncated);
        if result.truncated_by == Some(TruncatedBy::Lines) {
            prop_assert!(
                result.output_lines == max_lines
                    || (text.ends_with('\n') && result.output_lines == result.total_lines)
            );
        }
    }

    /// Tail truncation may retain the end of one partial line. Even then the
    /// implementation accounts for separators, so retained bytes still never
    /// exceed the byte cap; the partial piece is a suffix of the input whose
    /// one trailing LF is ignored by upstream line counting.
    #[test]
    fn truncate_tail_properties(
        text in text_strategy(),
        max_lines in 0usize..8,
        max_bytes in 0usize..80,
    ) {
        let result = truncate_tail(&text, options(max_lines, max_bytes));
        prop_assert_eq!(result.output_bytes, result.content.len());
        prop_assert_eq!(result.total_bytes, text.len());
        prop_assert_eq!(result.total_lines, split_count(&text));
        prop_assert!(result.output_bytes <= max_bytes);
        prop_assert!(result.output_lines <= max_lines);
        if result.truncated {
            let stem = text.strip_suffix('\n').unwrap_or(&text);
            prop_assert!(stem.ends_with(&result.content) || result.content.is_empty());
        } else {
            prop_assert_eq!(&result.content, &text);
        }
        prop_assert_eq!(result.truncated, result.total_lines > max_lines || result.total_bytes > max_bytes);
        prop_assert_eq!(result.truncated_by.is_some(), result.truncated);
        if result.truncated_by == Some(TruncatedBy::Lines) {
            prop_assert!(
                result.output_lines == max_lines
                    || (text.ends_with('\n') && result.output_lines == result.total_lines)
            );
        }
    }

    /// Path resolution is total and every successful result is lexical,
    /// absolute, and normalized.
    #[test]
    fn path_resolution_properties(
        path in any::<String>(),
        cwd in any::<String>(),
    ) {
        let cwd = format!("/base/{cwd}");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        for resolved in [
            resolve_to_cwd(&path, &cwd, None),
            runtime.block_on(resolve_read_path(&path, &cwd, None)),
        ]
        .into_iter()
        .flatten()
        {
            prop_assert!(resolved.starts_with('/'));
            prop_assert!(!resolved.contains("//"));
            prop_assert!(!resolved.contains("/./"));
            prop_assert!(resolved == "/" || !resolved.ends_with('/'));
        }
    }
}

fn overlapping_count(text: &str, needle: &str) -> usize {
    if needle.is_empty() || text.len() < needle.len() {
        return 0;
    }
    (0..=text.len() - needle.len())
        .filter(|index| {
            text.get(*index..)
                .is_some_and(|rest| rest.starts_with(needle))
        })
        .count()
}

fn edit_case_strategy() -> impl Strategy<Value = (Vec<String>, usize, String)> {
    proptest::collection::vec(
        proptest::string::string_regex("[a-z]{1,8}").expect("regex"),
        1..12,
    )
    .prop_flat_map(|lines| {
        let len = lines.len();
        (
            Just(lines),
            0..len,
            proptest::string::string_regex("[A-Z]{1,8}").expect("regex"),
        )
    })
    .prop_map(|(lines, index, replacement)| {
        let lines = lines
            .into_iter()
            .enumerate()
            .map(|(line_index, line)| format!("@@@{line_index}::{line}"))
            .collect::<Vec<_>>();
        let replacement = format!("Z{index}Q{replacement}");
        (lines, index, replacement)
    })
    .prop_filter(
        "the edited and replacement strings must be unique",
        |(lines, index, replacement)| {
            let old = &lines[*index];
            let joined = lines.join("\n");
            overlapping_count(&joined, old) == 1
                && overlapping_count(&joined, replacement) == 0
                && overlapping_count(replacement, replacement) == 1
        },
    )
}

async fn run_edit(tool: &EditTool, path: &str, old: &str, new: &str) {
    let params = json!({
        "path": path,
        "edits": [{"oldText": old, "newText": new}],
    });
    let mut run = tool.execute(ToolCallRequest::new(
        "edit-property".to_owned(),
        params,
        CancellationToken::new(),
    ));
    while let Some(event) = run.next().await {
        if let ToolRunEvent::Finished(result) = event {
            if let Err(error) = result {
                panic!("edit failed for {old:?} -> {new:?}: {error}");
            }
            return;
        }
    }
    panic!("edit ended without Finished");
}

#[tokio::test(flavor = "multi_thread")]
async fn edit_then_inverse_restores_lf_and_crlf_files() {
    let mut runner = proptest::test_runner::TestRunner::default();
    let cases = (0..32)
        .map(|_| {
            edit_case_strategy()
                .new_tree(&mut runner)
                .expect("edit case")
                .current()
        })
        .collect::<Vec<_>>();
    for (lines, index, replacement) in cases {
        for ending in ["\n", "\r\n"] {
            let temp = tempfile::tempdir().expect("tempdir");
            let executor = Arc::new(LocalExecutor::new());
            let context = ToolContext::new(temp.path().to_path_buf(), executor).expect("context");
            let tool = EditTool::new(&context);
            let original = lines.join(ending);
            std::fs::write(temp.path().join("file.txt"), &original).expect("write original");
            run_edit(&tool, "file.txt", &lines[index], &replacement).await;
            run_edit(&tool, "file.txt", &replacement, &lines[index]).await;
            assert_eq!(
                std::fs::read(temp.path().join("file.txt")).expect("restored file"),
                original.as_bytes()
            );
        }
    }
}
