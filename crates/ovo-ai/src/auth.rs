//! Credential store and API-key resolution (`auth/` port).
//!
//! The store boundary owns secrets: `Credential` keys serialize to
//! auth.json plaintext only through the file store; `Debug` redacts
//! via `secrecy`. Library code never reads `std::env` directly —
//! env access goes through the injected [`env::Env`] (only
//! [`env::ProcessEnv`] touches the process environment, and the host
//! constructs it).

pub mod config_value;
pub mod env;
pub mod file_exists;
pub mod file_read;
pub mod gcp;
pub(crate) mod redact;
#[cfg(feature = "runtime")]
pub mod resolve;
#[cfg(feature = "runtime")]
pub mod store;
pub mod types;

/// Whether a header name is credential-bearing under the shared ovo classification.
///
/// The classifier is deliberately conservative: it covers authorization and
/// cookie headers, API-key spellings, and names carrying a token or secret,
/// independent of case.
#[must_use]
pub fn credential_header(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with("authorization")
        || lower.ends_with("cookie")
        || lower.ends_with("api-key")
        || lower.ends_with("apikey")
        || lower.contains("token")
        || lower.contains("secret")
}

pub use config_value::*;
pub use env::*;
pub use file_read::*;
#[cfg(feature = "runtime")]
pub use resolve::*;
#[cfg(feature = "runtime")]
pub use store::*;
pub use types::*;
