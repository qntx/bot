//! `ovo-config` is the blocking, runtime-free port of pi's configuration
//! storage. It owns the pi-compatible agent-directory layout, path rules,
//! atomic file replacement, lock directories, and the persisted configuration
//! formats shared with pi.
//!
//! The public surface covers:
//!
//! - [`AgentDir`]: agent/session/project layout resolution and read-only
//!   legacy-layout detection. ovo reports legacy layout items but never
//!   migrates or otherwise changes the tree.
//! - [`SettingsManager`]: layered global and project settings with typed
//!   accessors and unknown-key-preserving writes.
//! - [`AuthStore`] and the [`auth`] resolution types: `auth.json` credentials,
//!   OAuth state, API-key resolution, and models.json/environment fallback.
//! - [`CatalogStore`]: provider-keyed `models-store.json` catalog persistence.
//! - [`ModelsConfig`] and [`models`]: JSONC-tolerant `models.json` loading,
//!   schema diagnostics, and catalog composition over a provider's base
//!   models.
//! - [`TrustStore`] and the [`trust`] prompt/decision helpers: project trust
//!   lookup, canonical path keys, and atomic trust updates.
//! - [`LockError`]: typed lock contention, cancellation, loss, and I/O failure
//!   shared by the stores.
//! - [`keybindings`]: platform-dependent default keybinding definitions and
//!   non-migrating keybindings-file loading.
//!
//! The crate performs synchronous `std::fs` I/O on the calling thread. It
//! never starts a process and never reads the process environment; callers
//! pass home directories, environment values, and working directories
//! explicitly. It is runtime-free and sits below the async agent crates in
//! the workspace layering.
//!
//! Behavior mirrors pi 1.10.0 at upstream commit `23b38e60`. ovo preserves
//! unknown object keys so independent pi and ovo writers can share a config
//! tree. Legacy keys and layout items are reported, never renamed, migrated,
//! or rewritten.

#![forbid(unsafe_code)]

#[cfg(test)]
use tempfile as _;

pub mod auth;
pub mod catalog;
mod dir;
#[cfg(feature = "fuzzing")]
pub mod fuzzing;
pub mod keybindings;
pub mod mcp;
pub mod models;
pub mod paths;
pub mod settings;
mod storage;
pub mod trust;

pub use auth::AuthStore;
pub use catalog::CatalogStore;
pub use dir::{
    APP_NAME, AgentDir, CONFIG_DIR_NAME, ENV_AGENT_DIR, ENV_SESSION_DIR, LegacyItem,
    LegacyLayoutError, project_config_dir,
};
pub use models::ModelsConfig;
pub use settings::SettingsManager;
pub use storage::LockError;
pub use trust::TrustStore;
