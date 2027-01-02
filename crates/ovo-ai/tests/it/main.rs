//! Integration tests for `ovo-ai`, kept in a single binary.

// Test binaries do not reference every dependency of the library they
// exercise.
#![allow(
    unused_crate_dependencies,
    reason = "test binaries only use part of the dependency set"
)]
#![allow(clippy::panic, reason = "integration tests fail by panicking")]
#![allow(
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::unnecessary_cast,
    clippy::option_if_let_else,
    clippy::excessive_nesting,
    reason = "vector replays index fixed-shape case tables"
)]
#![allow(
    clippy::tests_outside_test_module,
    reason = "integration test files are test modules"
)]

#[cfg(feature = "http")]
mod agent_proxy;
mod ai_utils;
mod anthropic;
#[cfg(feature = "http")]
mod anthropic_stream;
mod auth;
#[cfg(feature = "http")]
mod azure;
#[cfg(feature = "http")]
mod azure_stream;
#[cfg(feature = "bedrock")]
mod bedrock;
#[cfg(feature = "bedrock")]
mod bedrock_credentials;
#[cfg(feature = "bedrock")]
mod bedrock_signing;
#[cfg(feature = "bedrock")]
mod bedrock_stream;
mod cache_warming;
mod catalog;
#[cfg(feature = "http")]
mod codex;
#[cfg(feature = "http")]
mod codex_sessions;
#[cfg(feature = "http")]
mod codex_stream;
#[cfg(feature = "http")]
mod codex_websocket;
mod constrained_sampling;
mod construct;
mod google;
#[cfg(feature = "http")]
mod google_interactions;
#[cfg(feature = "http")]
mod google_stream;
mod http_client;
mod http_policy;
mod http_sse;
mod json;
#[cfg(feature = "http")]
mod mistral;
#[cfg(feature = "http")]
mod mistral_stream;
mod models;
#[cfg(feature = "http")]
mod oauth;
mod openai_completions;
#[cfg(feature = "http")]
mod openai_completions_stream;
mod openai_responses;
#[cfg(feature = "http")]
mod openai_responses_stream;
#[cfg(feature = "http")]
mod pi_messages;
mod pi_messages_stream;
#[cfg(feature = "http")]
mod provider_retry;
mod providers;
mod proxy_env;
mod raw_http;
mod redaction;
mod stream;
mod stream_forward;
mod streaming_json;
mod support;
mod transcript;
mod types;
mod vertex;
#[cfg(feature = "http")]
mod vertex_stream;
#[cfg(feature = "http")]
mod ws_loopback;
