//! `ovo-ai` is the Rust port of `pi-ai` 1.10.0, the unified multi-provider
//! LLM API used by the ovo agent harness. Behaviour is verified against the
//! published TypeScript package with replay vectors (`parity.json`).
//!
//! # Entry points
//!
//! - [`providers::builtin_models`] builds a [`models::Models`] registry with
//!   the built-in providers wired to the embedded [`catalog`].
//!   [`models::Models::stream`], [`models::Models::stream_simple`] and
//!   [`models::Models::complete`] run requests; [`models::Models::get_model`]
//!   looks a model up by provider and id.
//! - [`stream::AssistantStream`] yields [`stream::AssistantMessageEvent`]s and
//!   resolves to the final message through `result()`.
//! - [`types`] holds the wire shapes: [`types::context::Context`],
//!   [`types::tool::Tool`] and the [`types::message`] transcript types.
//! - [`auth`] resolves credentials; [`auth::ProcessEnv`] is the ambient
//!   environment the host injects and the only place the process environment
//!   is read.
//! - [`json`] is the JSON layer every wire format goes through, so emitted
//!   bytes match `JSON.stringify` exactly.
//!
//! # Features
//!
//! - `runtime` (default) — everything that needs an async runtime (tokio,
//!   futures): streams, providers, the models registry, auth resolution,
//!   retries and the HTTP layer. Without it the crate is pi-ai's
//!   runtime-free half: [`types`], [`json`], [`text`], [`transcript`],
//!   [`cost`], [`estimate`], [`hash`], [`identity`] and [`models_error`].
//! - `http` (default, implies `runtime`) — the HTTP adapters and built-in providers
//!   (`anthropic-messages`, `azure-openai-responses`, `openai-completions`,
//!   `openai-responses`, `openai-codex-responses`, `google-generative-ai`,
//!   `google-vertex`, `mistral-conversations`).
//! - `host` (default, implies `runtime`) — host process integration:
//!   `ProcessFileExists`/`FileRead` for credential files and
//!   `ProcessCommandRunner` for `!command` config values. Without it
//!   `!command` values resolve exactly as a failed command does.
//!
/// Compiles the README's quick start as a doctest under the http+host
/// features — the example imports `http`/`providers` and the process
/// filesystem capability.
#[cfg(all(doctest, feature = "http", feature = "host"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctest;

#[cfg(test)]
use ovo_testkit as _;
#[cfg(test)]
use tempfile as _;
#[cfg(test)]
use wiremock as _;

#[cfg(feature = "runtime")]
pub mod api;
pub mod auth;
#[cfg(feature = "runtime")]
pub mod cache_warming;
#[cfg(feature = "runtime")]
pub mod catalog;
pub mod cost;
pub mod estimate;
pub mod hash;
#[cfg(feature = "runtime")]
pub mod http;
pub mod identity;
pub mod json;
#[cfg(feature = "runtime")]
pub mod models;
pub mod models_error;
#[cfg(feature = "runtime")]
pub mod options;
#[cfg(feature = "runtime")]
pub mod overflow;
#[cfg(feature = "runtime")]
pub mod provider;
#[cfg(feature = "http")]
pub mod providers;
#[cfg(feature = "runtime")]
pub mod retry;
#[cfg(feature = "runtime")]
pub mod simple_options;
#[cfg(feature = "runtime")]
pub mod stream;
pub mod text;
pub mod transcript;
#[cfg(feature = "runtime")]
pub mod transform;
pub mod types;
