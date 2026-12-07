//! `ovo-config` is the blocking, runtime-free port of pi's configuration
//! storage: pi-compatible paths, atomic file replacement, proper-lockfile
//! lock directories, the agent-directory layout, the settings manager,
//! auth.json credential storage, and models.json catalog composition.
//!
//! The crate performs synchronous `std::fs` I/O on the calling thread. It
//! never starts a process and never reads the process environment; callers
//! pass home directories, environment values, and working directories
//! explicitly. Behavior mirrors `packages/coding-agent/src/config.ts`,
//! `utils/paths.ts`, `utils/text.ts`, `migrations.ts`, and
//! `core/settings-manager.ts`, `core/auth-storage.ts`, and `core/model-config.ts` at upstream commit
//! fc505649 unless an item
//! documents a deviation.

#![forbid(unsafe_code)]

#[cfg(test)]
use tempfile as _;

pub mod auth;
mod dir;
pub mod keybindings;
pub mod models;
mod paths;
pub mod settings;
mod storage;
pub mod trust;

pub use auth::AuthStore;
pub use dir::{
    APP_NAME, AgentDir, CONFIG_DIR_NAME, ENV_AGENT_DIR, ENV_SESSION_DIR, LegacyItem,
    LegacyLayoutError, project_config_dir,
};
pub use models::ModelsConfig;
pub use settings::SettingsManager;
pub use trust::TrustStore;
