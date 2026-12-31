//! HTTP policy layer — upstream `utils/provider-retry.ts`,
//! `utils/error-body.ts`, `utils/headers.ts`, and `utils/node-http-proxy.ts`.
//!
//! The retry/delay decisions, error normalization, header merging, proxy
//! selection, SSE decoding and (feature `http`) the pooled transport.

#[cfg(feature = "http")]
pub mod client;
pub mod error_body;
pub mod headers;
pub mod proxy;
pub mod retry;
pub mod sse;
pub(crate) mod url;

pub use url::public_endpoint;
