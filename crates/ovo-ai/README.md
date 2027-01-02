# ovo-ai

`ovo-ai` is the Rust port of `pi-ai` 1.10.0, the unified multi-provider LLM
API used by the ovo agent harness. Use it when a Rust host needs direct model
access without the full agent runtime. It owns the provider wire protocols,
embedded model catalogs, credential resolution and normalized assistant-message
streams; byte-for-byte parity with the TypeScript package is checked by replay
vectors.

## First request

The request below needs `ovo-ai`'s `http` feature (enabled by default and
implying `runtime`), plus the `tokio` (`macros` and `rt`) and `futures`
crates. The `host` feature is not needed for this environment-key path. Run
inside a Tokio runtime, inject `ProcessEnv` and set the provider's credential
in the environment (`ANTHROPIC_API_KEY` here):

```rust,no_run
use std::sync::Arc;

use futures::StreamExt;
use ovo_ai::auth::ProcessEnv;
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::models::CreateModelsOptions;
use ovo_ai::providers::builtin_models;
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::types::content::TextOrBlocksWithImages;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::{Message, UserMessage};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
    let mut options = CreateModelsOptions::default();
    options.env = Some(Arc::new(ProcessEnv));
    let models = builtin_models(options, &http)?;
    let model = models
        .get_model("anthropic", "claude-fable-5")
        .ok_or("anthropic/claude-fable-5 not in catalog")?;
    let context = Context {
        messages: vec![Message::User(UserMessage {
            content: TextOrBlocksWithImages::Text(String::from("Say hi in one word.")),
            timestamp: 0,
        })],
        ..Context::default()
    };
    let mut stream = models.stream(&model, &context, None);
    while let Some(event) = stream.next().await {
        if let AssistantMessageEvent::TextDelta { delta, .. } = event {
            print!("{delta}");
        }
    }
    let message = stream.result().await;
    if let Some(error) = message.error_message {
        return Err(std::io::Error::other(error).into());
    }
    Ok(())
}
```

Credential files and `!command` values use separate injected capabilities.
The `host` feature provides their process implementations.

API keys and OAuth tokens are stored as `SecretString`s with redacted `Debug`
output. Prepared requests can carry those credentials in plain header maps,
so keep prepared headers out of logs.

[`examples/stream.rs`](examples/stream.rs) is the supported end-to-end example.
It declares one tool, handles `StopReason::ToolUse`, appends the tool result
and streams the follow-up. From a checkout of this repository, run:

```sh
cargo run -p ovo-ai --example stream -- anthropic claude-fable-5 "what time is it?"
```

## Reference map

From a repository checkout, generate the API reference with
`cargo doc -p ovo-ai --all-features --no-deps`. In the repository and package,
the same documentation lives at the source of each public surface:

- Feature flags: [`src/lib.rs`](src/lib.rs) documents the `runtime`,
  `http`, `host` and optional `bedrock` surfaces and constraints.
- Providers and models: [`src/providers.rs`](src/providers.rs) registers the
  built-in providers (including dynamic [`providers::radius`](src/providers/radius.rs)
  configured via `RadiusOptions` and fetched through
  `HttpClient::get_bounded`); [`src/catalog/mod.rs`](src/catalog/mod.rs) owns
  the embedded model catalogs, remote `pi.dev` catalog overlays
  (`with_remote_catalog`, `RemoteCatalogOptions`), and OpenRouter
  `/models/user` personalization (`with_personalized_catalog`,
  `personalize_openrouter_catalog`, `openrouter_cost`). Provider-specific
  request preparation and options live in
  the adapter modules listed by [`src/api.rs`](src/api.rs). Anthropic
  workload identity federation is enabled via
  `AnthropicMessagesApi::with_federation` using `FileRead::open_file`.
- Amazon Bedrock: enable `bedrock` for `providers::amazon_bedrock` and
  [ConverseStream](src/api/bedrock_converse_stream/mod.rs). Bearer tokens and
  SigV4 keys use the injected environment. For AWS profiles, SSO or roles,
  explicitly supply an [`SdkAwsCredentialChain`](src/auth/bedrock.rs) with
  the host's Smithy HTTP client.
- Streams and failures: [`src/stream.rs`](src/stream.rs) explains how events
  fold into the final message; [`src/stream/event.rs`](src/stream/event.rs)
  names the wire events and terminal reasons. [`src/options.rs`](src/options.rs)
  owns shared request options, including cancellation, retries, response
  hooks and cache retention.
- Host capabilities and cache policy: [`src/auth.rs`](src/auth.rs) owns the
  injected environment, filesystem and command capabilities plus redacted
  credential types; [`src/auth/oauth/mod.rs`](src/auth/oauth/mod.rs) owns the
  interactive browser/device OAuth login flows (including opt-in
  `GoogleAiUltraClient` / `providers::google_ai_ultra` with ES256 DPoP),
  driven through `Models::login` and `AuthInteraction`.
  [`src/cache_warming.rs`](src/cache_warming.rs) owns the
  deterministic cache-warming calculations while hosts own timers,
  cancellation and replay decisions.
- Deferred responses: [`src/options.rs`](src/options.rs) defines
  `DeferredRequest`; [`src/types/deferred.rs`](src/types/deferred.rs) defines
  the durable handle; [`src/models/dispatch.rs`](src/models/dispatch.rs)
  implements `Models::stream_deferred`, `fetch_deferred` and
  `cancel_deferred`. With `http`,
  [`src/agent_proxy.rs`](src/agent_proxy.rs) provides `stream_proxy` and
  `ProxyStreamOptions` for bearer-authenticated proxy streams over
  `<proxyUrl>/api/stream`. [`src/provider.rs`](src/provider.rs) is the
  extension point for providers and chat APIs.

Live smoke-test setup is with the tests in
[`tests/e2e/main.rs`](tests/e2e/main.rs).

## License

MIT OR Apache-2.0
