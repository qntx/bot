//! End-to-end coding tools through the low-level agent loop.

use std::sync::Arc;

use futures::StreamExt;
use ovo_agent::{AgentContext, AgentLoopConfig, AgentMessage, agent_loop};
use ovo_ai::options::SimpleStreamOptions;
use ovo_ai::transcript::TranscriptContext;
use ovo_ai::types::content::StopReason;
use ovo_ai::types::message::UserMessage;
use ovo_ai::types::model::Model;
use ovo_testkit::faux::{
    FauxMessageOptions, FauxProvider, FauxResponseStep, faux_assistant_message_with, faux_provider,
    faux_text, faux_tool_call,
};
use ovo_tools::{LocalExecutor, ToolContext, coding_tools};
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

fn args(entries: &[(&str, &str)]) -> Map<String, Value> {
    entries
        .iter()
        .map(|(key, value)| ((*key).to_owned(), json!(value)))
        .collect()
}

fn provider() -> FauxProvider {
    let faux = faux_provider(ovo_testkit::faux::FauxOptions::default()).expect("faux provider");
    let tool_options = FauxMessageOptions {
        stop_reason: Some(StopReason::ToolUse),
        ..FauxMessageOptions::default()
    };
    let responses = [
        ("read", args(&[("path", "input.txt")]), "read-1"),
        (
            "edit",
            args(&[
                ("path", "input.txt"),
                ("oldText", "alpha"),
                ("newText", "beta"),
            ]),
            "edit-1",
        ),
        ("bash", args(&[("command", "cat input.txt")]), "bash-1"),
    ]
    .into_iter()
    .map(|(name, arguments, id)| {
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            vec![faux_tool_call(name, arguments, Some(id))],
            &tool_options,
        )))
    })
    .chain(std::iter::once(FauxResponseStep::Message(Box::new(
        faux_assistant_message_with(
            vec![faux_text("The file now contains beta.")],
            &FauxMessageOptions::default(),
        ),
    ))))
    .collect();
    faux.set_responses(responses);
    faux
}

fn kind(value: &Value) -> String {
    let mut kind = value["type"].as_str().expect("event type").to_owned();
    if let Some(tool) = value.get("toolName").and_then(Value::as_str) {
        kind.push(':');
        kind.push_str(tool);
        kind.push(':');
        kind.push_str(value["toolCallId"].as_str().expect("tool call id"));
    }
    if matches!(kind.as_str(), "message_start" | "message_end") {
        kind.push(':');
        kind.push_str(
            value
                .pointer("/message/role")
                .and_then(Value::as_str)
                .expect("role"),
        );
    }
    kind
}

#[tokio::test(flavor = "current_thread")]
async fn coding_tools_complete_an_end_to_end_agent_loop() {
    let temp = tempfile::tempdir().expect("tempdir");
    std::fs::write(temp.path().join("input.txt"), "alpha\n").expect("write input");
    let executor = Arc::new(LocalExecutor::new());
    let context = ToolContext::new(temp.path().to_path_buf(), executor).expect("tool context");
    let tools = coding_tools(&context);
    let faux = provider();
    let model = faux.get_model().clone();
    let stream_provider = Arc::clone(&faux.provider);
    let stream_fn: Arc<dyn ovo_agent::StreamFn> = Arc::new(
        move |request_model: &Model,
              transcript: TranscriptContext,
              options: SimpleStreamOptions| {
            Ok(stream_provider.stream_simple(request_model, transcript, options))
        },
    );
    let mut events = agent_loop(
        vec![AgentMessage::User(UserMessage {
            content: ovo_ai::types::content::TextOrBlocksWithImages::Text(
                "read, edit, and inspect input.txt".to_owned(),
            ),
            timestamp: 1,
        })],
        AgentContext::new(Vec::new(), tools),
        AgentLoopConfig::new(model),
        CancellationToken::new(),
        stream_fn,
    );
    let mut transcript = Vec::new();
    while let Some(event) = events.next().await {
        transcript.push(serde_json::to_value(event).expect("event json"));
    }

    let expected_kinds = [
        "agent_start",
        "turn_start",
        "message_start:system",
        "message_end:system",
        "message_start:user",
        "message_end:user",
        "message_start:assistant",
        "message_update",
        "message_update",
        "message_update",
        "message_end:assistant",
        "tool_execution_start:read:read-1",
        "tool_execution_end:read:read-1",
        "message_start:toolResult",
        "message_end:toolResult",
        "turn_end",
        "turn_start",
        "message_start:assistant",
        "message_update",
        "message_update",
        "message_update",
        "message_update",
        "message_update",
        "message_update",
        "message_end:assistant",
        "tool_execution_start:edit:edit-1",
        "tool_execution_end:edit:edit-1",
        "message_start:toolResult",
        "message_end:toolResult",
        "turn_end",
        "turn_start",
        "message_start:assistant",
        "message_update",
        "message_update",
        "message_update",
        "message_update",
        "message_end:assistant",
        "tool_execution_start:bash:bash-1",
        "tool_execution_update:bash:bash-1",
        "tool_execution_update:bash:bash-1",
        "tool_execution_end:bash:bash-1",
        "message_start:toolResult",
        "message_end:toolResult",
        "turn_end",
        "turn_start",
        "message_start:assistant",
        "message_update",
        "message_update",
        "message_update",
        "message_update",
        "message_end:assistant",
        "turn_end",
        "agent_end",
    ];
    let mut actual_kinds = Vec::<String>::new();
    for event in &transcript {
        let kind = kind(event);
        if kind == "message_update"
            && actual_kinds
                .last()
                .is_some_and(|last| last == "message_update")
        {
            continue;
        }
        actual_kinds.push(kind);
    }
    let expected_kinds =
        expected_kinds
            .into_iter()
            .fold(Vec::<&str>::new(), |mut compressed, kind| {
                if kind != "message_update" || compressed.last() != Some(&"message_update") {
                    compressed.push(kind);
                }
                compressed
            });
    assert_eq!(actual_kinds, expected_kinds);

    let end_results = transcript
        .iter()
        .filter(|event| event["type"] == "tool_execution_end")
        .map(|event| {
            (
                event["toolCallId"].as_str().expect("id").to_owned(),
                event
                    .pointer("/result/content/0/text")
                    .and_then(Value::as_str)
                    .expect("result text")
                    .to_owned(),
            )
        })
        .collect::<std::collections::BTreeMap<_, _>>();
    assert_eq!(end_results["read-1"], "alpha\n");
    assert_eq!(
        end_results["edit-1"],
        "Successfully replaced 1 block(s) in input.txt."
    );
    assert_eq!(end_results["bash-1"], "beta\n");
    assert_eq!(
        std::fs::read(temp.path().join("input.txt")).expect("final file"),
        b"beta\n"
    );
}
