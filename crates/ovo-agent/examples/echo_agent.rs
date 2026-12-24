//! Print every event of a scripted two-tool agent run as JSON lines.

#![allow(
    unused_crate_dependencies,
    reason = "an example only needs ovo-agent, ovo-ai, futures, serde_json and tokio"
)]
#![allow(
    clippy::print_stdout,
    clippy::expect_used,
    clippy::field_reassign_with_default,
    clippy::uninlined_format_args,
    reason = "the example prints the event transcript and treats its fixed script as an invariant"
)]

use std::sync::Arc;

use futures::future::FutureExt;
use futures::stream::{self, StreamExt};
use ovo_agent::{
    Agent, AgentInitialState, AgentMessage, AgentOptions, AgentTool, AgentToolResult,
    ToolCallRequest, ToolRun, ToolRunEvent,
};
use ovo_ai::options::SimpleStreamOptions;
use ovo_ai::transcript::TranscriptContext;
use ovo_ai::types::content::StopReason;
use ovo_ai::types::message::UserMessage;
use ovo_ai::types::model::Model;
use ovo_ai::types::tool::Tool;
use ovo_testkit::faux::{
    FauxMessageOptions, FauxOptions, FauxProvider, FauxResponseStep, faux_assistant_message_with,
    faux_provider, faux_text, faux_tool_call,
};
use serde_json::{Map, Value, json};

struct EchoTool {
    declaration: Tool,
    upper: bool,
}

impl AgentTool for EchoTool {
    fn tool(&self) -> &Tool {
        &self.declaration
    }
    fn label(&self) -> &str {
        &self.declaration.name
    }
    fn execute(&self, call: ToolCallRequest) -> ToolRun {
        let upper = self.upper;
        stream::once(async move {
            let text = call
                .params
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let text = if upper {
                text.to_uppercase()
            } else {
                text.to_owned()
            };
            ToolRunEvent::Finished(Ok(AgentToolResult::text(text)))
        })
        .boxed()
    }
}

fn declaration(name: &str) -> Tool {
    Tool {
        name: name.to_owned(),
        description: format!("{name} test tool"),
        parameters: serde_json::from_value(json!({
            "type":"object","properties":{"text":{"type":"string"}},"required":["text"]
        }))
        .expect("schema"),
        constrained_sampling: None,
    }
}

fn scripted_faux() -> FauxProvider {
    let faux = faux_provider(FauxOptions::default()).expect("faux provider");
    let mut first_options = FauxMessageOptions::default();
    first_options.stop_reason = Some(StopReason::ToolUse);
    let mut args: Map<String, Value> = Map::new();
    args.insert("text".to_owned(), json!("hello"));
    let first = faux_assistant_message_with(
        vec![
            faux_tool_call("echo", args.clone(), Some("echo-1")),
            faux_tool_call("upper", args, Some("upper-1")),
            faux_text("done"),
        ],
        &first_options,
    );
    let second = faux_assistant_message_with(
        vec![faux_text("The tools finished.")],
        &FauxMessageOptions::default(),
    );
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(first)),
        FauxResponseStep::Message(Box::new(second)),
    ]);
    faux
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let faux = scripted_faux();
    let provider = Arc::clone(&faux.provider);
    let stream_fn: Arc<dyn ovo_agent::StreamFn> = Arc::new(
        move |model: &Model,
              context: TranscriptContext,
              options: SimpleStreamOptions|
              -> Result<ovo_ai::stream::AssistantStream, ovo_agent::RunFailure> {
            Ok(provider.stream_simple(model, context, options))
        },
    );
    let echo = Arc::new(EchoTool {
        declaration: declaration("echo"),
        upper: false,
    });
    let upper = Arc::new(EchoTool {
        declaration: declaration("upper"),
        upper: true,
    });
    let mut options = AgentOptions::new(stream_fn);
    options.initial_state = AgentInitialState::new();
    options.initial_state.model = Some(faux.get_model().clone());
    options.initial_state.tools = vec![echo, upper];
    let agent = Agent::new(
        options,
        Arc::new(|task| {
            tokio::spawn(task);
        }),
    );
    let mut subscription = agent.subscribe(128);
    let handle = agent
        .prompt(vec![AgentMessage::User(UserMessage {
            content: ovo_ai::types::content::TextOrBlocksWithImages::Text(
                "run the tools".to_owned(),
            ),
            timestamp: 1,
        })])
        .expect("prompt");
    handle.await;
    while let Some(event) = subscription.next().now_or_never().flatten() {
        match event {
            Ok(event) => println!("{}", ovo_ai::json::to_string(&event).expect("event json")),
            Err(lagged) => println!("{}", lagged),
        }
    }
}
