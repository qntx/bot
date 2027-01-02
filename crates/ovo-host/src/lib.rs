//! Host session assembly for ovo front ends.
//!
//! The crate combines process state, credentials, settings, trust, model
//! resolution, resources, and session selection into one typed start path.
//! It never writes to standard output or standard error: startup
//! diagnostics go to the caller's report callback.

#![forbid(unsafe_code)]

mod error;
mod options;
mod paths;
mod sessions;
mod settings;
mod start;

pub use error::HostError;
pub use options::{
    HostOptions, ModelSelection, ProviderRegistration, ResourceSelection, SessionMode,
    SessionOptions, ToolSelection,
};
pub use ovo_ext::Mode;
pub use paths::{custom_session_dir, home_dir, package_dir, resolve_agent_dir};
pub use sessions::{ResolvedSession, resolve_session_arg};
pub use settings::{StartupSettings, load_startup_settings};
pub use start::{AuthModels, AuthPurpose, build_auth_models, refresh_model_catalogs, start};
