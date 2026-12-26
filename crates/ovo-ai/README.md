# ovo-ai

`ovo-ai` is the Rust port of `pi-ai` 1.10.0, the unified multi-provider LLM
API used by the ovo agent harness. It speaks the provider wire protocols,
streams normalized assistant-message events, and resolves credentials —
byte-for-byte parity with the TypeScript package is checked by replay
vectors.

## Features

| Feature   | Default | Effect                                                                                                                                                                                                                                                                                    |
| --------- | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `runtime` | yes     | Everything that needs an async runtime (tokio, futures): streams, providers, models registry, auth resolution, retries, HTTP. Without it only the runtime-free half remains: `types`, `json`, `text`, `transcript`, `cost`, `estimate`, `hash`, `identity`, `models_error`.               |
| `http`    | yes     | Implies `runtime`. HTTP adapters and the built-in providers (`reqwest`). Without it the crate keeps the non-network surface: models registry, auth, streaming fold, JSON, catalogs.                                                                                                       |
| `host`    | yes     | Implies `runtime`. Host-side capabilities: `ProcessFileExists`/`FileRead` for credential files and `ProcessCommandRunner` for `!command` config values. Without it there is no process filesystem or command implementation — `!command` values resolve exactly as a failed command does. |
| `bedrock` | no      | Implies `http`. Adds Amazon Bedrock `ConverseStream` request preparation, bearer-token and SigV4 streaming, and standard AWS retries. No AWS crate is enabled by default.                                                                                                                 |

## Providers and protocols

The crate ships 39 built-in providers — `ant-ling`, `anthropic`,
`azure`, `baseten`, `cerebras`, `cloudflare-ai-gateway`,
`cloudflare-workers-ai`, `deepseek`, `fireworks`, `github-copilot`, `google`,
`google-vertex`, `groq`, `huggingface`, `kimi-coding`, `meta`, `minimax`,
`minimax-cn`, `mistral`, `moonshotai`, `moonshotai-cn`, `nvidia`, `openai`,
`opencode`, `opencode-go`, `openrouter`, `qwen-token-plan`,
`qwen-token-plan-cn`, `qwen-token-plan-individual`,
`qwen-token-plan-individual-cn`, `together`, `vercel-ai-gateway`, `xai`,
`xiaomi`, `xiaomi-token-plan-ams`, `xiaomi-token-plan-cn`,
`xiaomi-token-plan-sgp`, `zai` and `zai-coding-cn` — over seven streaming API
families: `anthropic-messages`, `azure-openai-responses`,
`openai-completions`, `openai-responses`, `google-generative-ai`,
`google-vertex` and `mistral-conversations`. Model catalogs for every provider
are embedded at `catalog/<provider>.json`.

GitHub Copilot chat models use `COPILOT_GITHUB_TOKEN` and dispatch the
Anthropic Messages, OpenAI Completions and OpenAI Responses protocols. The
adapters send Copilot's per-request initiator, intent and vision headers on
each protocol; on Anthropic the Copilot bearer-token branch runs before
Claude OAuth handling, so Claude identity headers and tool renaming stay off.

The Cloudflare providers resolve `CLOUDFLARE_API_KEY`,
`CLOUDFLARE_ACCOUNT_ID` and, for AI Gateway only, `CLOUDFLARE_GATEWAY_ID`
independently from a stored credential first and the injected environment
second. Workers AI sends the resolved key as ordinary bearer auth. AI Gateway
sends `cf-aig-authorization` while suppressing the protocol's default
`Authorization` and `x-api-key` headers unless the caller explicitly overrides
them. Request dispatch materializes account and gateway placeholders in each
catalog URL from the effective request environment without mutating the
catalog model.

The `mistral` provider resolves the request key, stored credential or
`MISTRAL_API_KEY` in that order. It streams text, thinking, interleaved tool
calls and usage with cache-adjusted costs. The native adapter
`api::mistral_conversations::MistralConversationsApi` exposes `prepare` for
offline inspection and `stream_with` for Mistral-specific options. It sends
one POST, reports redirects as errors to keep credentials on the original
host, and applies `timeout_ms` (default 60 seconds) to response headers only.
The shared idle timeout and cancellation signal also cover the response body.

Custom providers can select `api::pi_messages::PiMessagesApi` through
`ApiDispatch::Single` for gateways such as Radius. The adapter sends one POST
with Fetch ByteString headers, the model ID, normalized transcript and
forwarded options. It validates content indexes and uses the final tool call
in place of streamed argument fragments. The first terminal record must fit
within 16 MiB of response body bytes, including SSE framing and heartbeats.

For HTTP errors, the adapter selects the original `error.message` and
`error.code` before redacting credentials in diagnostic keys and text.
It withholds a string as `<redacted>` if decoding JSON escapes reveals a
credential or if the text still changes after eight levels, even with no
credential headers. Incomplete bodies are transport failures. Once more
than 64 KiB arrive, the adapter reports `response body exceeded 65536 bytes`.

With the `bedrock` feature, `api::bedrock_converse_stream::prepare_payload`
builds a Bedrock `ConverseStream` path and body offline, including transcript
conversion, reasoning controls, cache points, tool configuration and the
payload hook. Request metadata is an insertion-ordered string map validated
against pi's documented limits.

`api::bedrock_converse_stream::BedrockConverseStreamApi` sends that payload
through the shared HTTP/1.1 client with its injected proxy and no-proxy
policy. Authentication is resolved on every call. `AWS_BEDROCK_SKIP_AUTH=1`
signs with dummy keys only. Otherwise, `BedrockOptions::bearer_token`, the
resolved API key and `AWS_BEARER_TOKEN_BEDROCK` take precedence in that order.
Without a bearer, the adapter signs the final escaped path, headers and body
on every attempt with `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and optional
`AWS_SESSION_TOKEN`. Scoped values precede the injected environment. An explicit
profile or scoped `AWS_PROFILE` selects profile lookup ahead of keys. Ambient
`AWS_PROFILE` does not displace complete keys. Profile discovery is unsupported,
so unresolved credentials fail before dispatch.

The signing region comes from the model ARN, region option, `AWS_REGION`,
`AWS_DEFAULT_REGION`, pinned runtime endpoint or `us-east-1`, in order.
A configured region or ambient profile replaces standard runtime and FIPS
endpoints with the regional endpoint. Private endpoints and custom base
paths are retained. Model and request headers merge case-insensitively with
null deletion. The default user agent is `ovo/version`, with short and custom
identity modes. Caller overrides of `host`, `authorization` and `x-amz-*` are
ignored. Redirects are refused.

Smithy standard retries apply before streaming, with three total attempts
by default or `AWS_MAX_ATTEMPTS`. Delays honor `retry-after` in seconds or
as an HTTP date and `x-amz-retry-after` in milliseconds. When a GMT date
and a delay share one header, the trailing seconds take precedence. For
clock correction, signed requests prefer a valid ISO `ServerTime` over
the response date and ignore cached responses. Each HTTP result awaits
the response hook. A connection reset before headers has no response hook.
Retries reuse the signed command’s payload before any strict fallback.
Only a final strict-limit `ValidationException` can trigger one rebuild and payload
hook rerun, recorded as `bedrock_strict_tools_fallback`. Required tools stay
strict. Bedrock and Anthropic remember the last 10,000 distinct rejected
sessions in insertion order for the lifetime of their shared `HttpClient`.
Calls without a session remember nothing. Started streams are never replayed.
Errors and diagnostics redact signing, bearer and gateway credentials.
Response hooks receive raw headers, which the metadata debug format omits.
The shared HTTP client withholds incomplete and oversized error bodies to
protect credential fragments. A body read failure preserves the HTTP status
and any rejected retry delay. Cancellation still aborts the call.

The adapter decodes AWS EventStream frames incrementally with checksum validation
and rejects an advertised frame over 16 MiB of payload plus 128 KiB of headers
and 16 framing bytes. The provider hook receives modeled events before
the adapter folds them, with canonical padded base64 for binary members.
Images, tool results and traces reach the hook without creating assistant
blocks. Unknown events are skipped. A union with only one unknown member
uses the SDK's `$unknown` representation. Multiple unknowns alone yield `{}`.

Text, tool calls and reasoning can interleave across up to 1024 open blocks.
Signed reasoning and opaque redacted reasoning share a 16 MiB response limit,
counted in UTF-8 and decoded bytes respectively, including closed blocks.
Signatures become available at block stop or stream settlement. Cancellation
interrupts pending hooks and reads, retains accepted partials and ends with
`aborted`. Only failures can carry a `bedrock_response_failure` diagnostic.
The adapter reads cache-aware usage even after the raw stop reason arrives.

For the live, fixed-time signature comparison, install the pinned Node
dependencies and run `OVO_REQUIRE_NODE=1 cargo test -p ovo-ai --all-features bedrock`.
The test sends only synthetic inputs to the local Smithy signer through
standard input and checks its exit status. The frozen replay vectors contain
sanitized loopback outcomes and retry delays.

For offline Codex requests, configure a provider with only
`auth::resolve::openai_codex_oauth()`. Each `Models::get_auth` reads the current
stored credential. An empty access token or five minutes or less of remaining
validity returns an OAuth error without attempting refresh. `check_auth` checks
presence only. Pass the resolved `auth.api_key` to the base stream options of
`api::openai_codex_responses::OpenAiCodexResponsesOptions`. Its optional
`CodexReasoningSummary`, `CodexTextVerbosity` and `CodexToolChoice` enums
restrict each setting to the values Codex accepts. With `http` enabled,
`OpenAiCodexResponsesApi::prepare` returns the URL, sensitive SSE headers,
uncompressed JSON bytes, grammar map and current provider effort. The token
claim selects the account for routing only. Preparation performs no login,
network request or credential write.

## Prompt cache warming policy

With `runtime` enabled, `cache_warming` ports pi's cache-refresh policy:
retention resolution, refresh delay, replay safety, one-token replay options
and the warm-or-stop economics. The crate owns only these deterministic
calculations; hosts own timers, cancellation and whether a replay is sent.
Anthropic message-thread continuation is suppressed when the replay options
set `disableContinuation`, so a warm request cannot continue the visible
conversation.

## Quick start

```rust,no_run
use std::sync::Arc;

use futures::StreamExt;
use ovo_ai::auth::ProcessEnv;
use ovo_ai::auth::file_exists::ProcessFileExists;
use ovo_ai::http::client::{HttpClient, HttpClientConfig};
use ovo_ai::models::CreateModelsOptions;
use ovo_ai::providers::builtin_models;
use ovo_ai::stream::AssistantMessageEvent;
use ovo_ai::types::content::TextOrBlocksWithImages;
use ovo_ai::types::context::Context;
use ovo_ai::types::message::{Message, UserMessage};

# async fn run() -> Result<(), Box<dyn std::error::Error>> {
let http = Arc::new(HttpClient::new(HttpClientConfig::default()));
let models = builtin_models(
    {
        let mut options = CreateModelsOptions::default();
        options.env = Some(Arc::new(ProcessEnv));
        options.file_exists = Some(Arc::new(ProcessFileExists));
        options.file_read = Some(Arc::new(ProcessFileExists));
        options
    },
    &http,
)?;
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
#     Ok(())
# }
```

`ProcessEnv` reads API keys from the process environment
(`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, …). `ProcessFileExists` is the
process filesystem capability: auth resolution uses it for file-existence
checks and the Vertex ADC path uses its `FileRead` implementation to read
the credentials file. Library code does not touch the process environment
or filesystem without one of these injected capabilities.

## Tool calling

Declare tools on the context:

```rust,ignore
context.tools = Some(vec![Tool {
    name: "get_time".into(),
    description: "Return the current time.".into(),
    parameters: json_schema_map,
    constrained_sampling: None,
}]);
```

When the reply's `stop_reason` is `toolUse`, each
`AssistantContentBlock::ToolCall` in `message.content` is one call: read
`arguments`, run the tool, append a `Message::ToolResult` and stream the
follow-up. `examples/stream.rs` runs a complete single-round loop.

## Parity

Every adapter, the models registry, auth and the stream fold are verified
against the published `@earendil-works/pi-ai` dist: `bun run vectors`
regenerates `vectors/ai/*.json` under Node (pi's own runtime semantics),
`parity.json` maps each capability to its vector file and the Rust replay
test, and `bun run lint` validates the mapping. Vectors are byte-frozen;
regenerate only when upstream or Node changes.

## License

MIT OR Apache-2.0

## Live smoke tests

`tests/e2e` runs real requests against Anthropic, OpenAI and
OpenRouter. Every test is `#[ignore]`d and skips when its key is
missing; model ids default to reasoning-capable catalog ids and can be
overridden:

```bash
cargo test -p ovo-ai --test e2e -- --ignored
```

Keys come from `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` /
`OPENROUTER_API_KEY`; models from `OVO_E2E_<PROVIDER>_MODEL`.
