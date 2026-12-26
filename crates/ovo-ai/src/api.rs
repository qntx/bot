//! Protocol adapter layer — one module per upstream `api/*.ts`
//! implementation. Each adapter implements `ChatApi` (and image/classifier
//! traits where upstream does) so `create_provider` can dispatch by api.

/// `anthropic-messages` — the Anthropic Messages API adapter.
pub mod anthropic_messages;
/// `azure-openai-responses` — the Azure OpenAI Responses API adapter.
#[cfg(feature = "http")]
pub mod azure_openai_responses;
/// `bedrock-converse-stream` — the Amazon Bedrock ConverseStream adapter.
#[cfg(feature = "bedrock")]
pub mod bedrock_converse_stream;
pub mod constrained_sampling;
pub mod github_copilot;
/// `google-generative-ai` — the Gemini Developer API adapter.
pub mod google_generative_ai;
/// `google-interactions` — the Google AI Ultra Interactions API adapter.
#[cfg(feature = "http")]
pub mod google_interactions;
#[cfg(feature = "http")]
mod google_interactions_error_scan;
pub mod google_shared;
/// `google-vertex` — the Vertex AI adapter.
pub mod google_vertex;
/// `mistral-conversations` — the Mistral Chat Completions API adapter.
#[cfg(feature = "http")]
pub mod mistral_conversations;
#[cfg(feature = "http")]
pub mod openai_codex_responses;
/// `openai-completions` — the OpenAI Chat Completions API adapter.
pub mod openai_completions;
pub mod openai_prompt_cache;
/// `openai-responses` — the OpenAI Responses API adapter.
pub mod openai_responses;
pub(crate) mod openai_sdk;
/// `pi-messages` — the Radius/pi message protocol adapter.
#[cfg(feature = "http")]
pub mod pi_messages;
#[cfg(feature = "http")]
mod stream_support;
