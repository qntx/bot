//! Credential store and API-key resolution (`auth/` port).
//!
//! The store boundary owns secrets: `Credential` keys serialize to
//! auth.json plaintext only through the file store; `Debug` redacts
//! via `secrecy`. The host supplies [`env::Env`] for variable lookups
//! and separate [`file_exists`] and [`file_read`] capabilities for
//! credential paths.

#[cfg(feature = "bedrock")]
pub(crate) mod bedrock;
#[cfg(feature = "bedrock")]
pub use bedrock::{AwsCredentialChain, AwsCredentialError, SdkAwsCredentialChain};
pub mod config_value;
pub mod env;
#[cfg(feature = "http")]
pub(crate) mod federation;
pub mod file_exists;
pub mod file_read;
pub mod gcp;
#[cfg(feature = "http")]
pub mod oauth;
pub(crate) mod redact;
#[cfg(feature = "runtime")]
pub mod resolve;
#[cfg(feature = "runtime")]
pub mod store;
pub mod types;

pub use config_value::*;
pub use env::*;
pub use file_read::*;
#[cfg(feature = "runtime")]
pub use resolve::*;
#[cfg(feature = "runtime")]
pub use store::*;
pub use types::*;

/// Credential-bearing headers must stay out of public catalogs and provider diagnostics.
#[must_use]
pub fn is_credential_header(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with("authorization")
        || lower.ends_with("cookie")
        || lower.ends_with("api-key")
        || lower.ends_with("apikey")
        || lower.contains("token")
        || lower.contains("secret")
}
