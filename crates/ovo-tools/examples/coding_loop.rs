//! Print every event of a scripted end-to-end coding-tools session as JSON lines.

#![allow(
    unused_crate_dependencies,
    reason = "an example only needs the direct dependencies used by this script"
)]
#![allow(
    clippy::print_stdout,
    clippy::expect_used,
    clippy::uninlined_format_args,
    reason = "the example prints the event transcript and treats its fixed script as an invariant"
)]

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
    let steps = [
        faux_tool_call("read", args(&[("path", "input.txt")]), Some("read-1")),
        faux_tool_call(
            "edit",
            args(&[
                ("path", "input.txt"),
                ("oldText", "alpha"),
                ("newText", "beta"),
            ]),
            Some("edit-1"),
        ),
        faux_tool_call(
            "bash",
            args(&[("command", "cat input.txt")]),
            Some("bash-1"),
        ),
    ];
    let responses = steps
        .into_iter()
        .map(|call| {
            FauxResponseStep::Message(Box::new(faux_assistant_message_with(
                vec![call],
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

#[tokio::main(flavor = "current_thread")]
async fn main() {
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
    while let Some(event) = events.next().await {
        println!("{}", ovo_ai::json::to_string(&event).expect("event json"));
    }
    let final_bytes = std::fs::read(temp.path().join("input.txt")).expect("read final");
    println!("final-file: {}", String::from_utf8_lossy(&final_bytes));
}
