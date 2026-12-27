//! Credential store and API-key resolution (`auth/` port).
//!
//! The store boundary owns secrets: `Credential` keys serialize to
//! auth.json plaintext only through the file store; `Debug` redacts
//! via `secrecy`. The host supplies [`env::Env`] for variable lookups
//! and separate [`file_exists`] and [`file_read`] capabilities for
//! credential paths.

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

pub use config_value::*;
pub use env::*;
pub use file_read::*;
#[cfg(feature = "runtime")]
pub use resolve::*;
#[cfg(feature = "runtime")]
pub use store::*;
pub use types::*;
