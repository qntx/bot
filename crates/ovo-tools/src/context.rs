//! Shared execution context for the built-in tools.

use std::path::PathBuf;
use std::sync::Arc;

use ovo_ai::types::model::{Model, ModelImageResizeOptions};

use crate::{EnvBase, Executor, FileMutationQueue};

/// Per-run context shared by the built-in tools.
#[derive(Clone)]
#[non_exhaustive]
pub struct ToolContext {
    /// Absolute working directory.
    pub cwd: PathBuf,
    /// Home directory used for `~` expansion.
    pub home_dir: Option<PathBuf>,
    /// Temporary directory used for tool-owned files.
    pub temp_dir: PathBuf,
    /// Agent binary directory prepended to shell `PATH`.
    pub bin_dir: Option<PathBuf>,
    /// Base process environment.
    pub env_base: EnvBase,
    /// Process executor.
    pub executor: Arc<dyn Executor>,
    /// File mutation queue shared by write and edit.
    pub mutation_queue: FileMutationQueue,
    /// Optional session metadata.
    pub session: Option<Arc<dyn SessionContext>>,
    /// Image processing options.
    pub images: ImageOptions,
}

impl std::fmt::Debug for ToolContext {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ToolContext")
            .field("cwd", &self.cwd)
            .field("home_dir", &self.home_dir)
            .field("temp_dir", &self.temp_dir)
            .field("bin_dir", &self.bin_dir)
            .field("mutation_queue", &self.mutation_queue)
            .field("images", &self.images)
            .finish_non_exhaustive()
    }
}

/// Context construction failure.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ToolContextError {
    /// The working directory must be absolute.
    #[error("Tool context cwd must be absolute: {cwd:?}")]
    RelativeCwd {
        /// Rejected working directory.
        cwd: PathBuf,
    },
}

impl ToolContext {
    /// Construct a context with default filesystem locations and processing options.
    ///
    /// # Errors
    /// Returns [`ToolContextError::RelativeCwd`] when `cwd` is relative.
    pub fn new(cwd: PathBuf, executor: Arc<dyn Executor>) -> Result<Self, ToolContextError> {
        if !cwd.is_absolute() {
            return Err(ToolContextError::RelativeCwd { cwd });
        }
        Ok(Self {
            cwd,
            home_dir: None,
            temp_dir: std::env::temp_dir(),
            bin_dir: None,
            env_base: EnvBase::Inherit,
            executor,
            mutation_queue: FileMutationQueue::new(),
            session: None,
            images: ImageOptions::default(),
        })
    }

    /// Set the home directory.
    #[must_use]
    pub fn with_home_dir(mut self, home_dir: Option<PathBuf>) -> Self {
        self.home_dir = home_dir;
        self
    }

    /// Set the temporary directory.
    #[must_use]
    pub fn with_temp_dir(mut self, temp_dir: PathBuf) -> Self {
        self.temp_dir = temp_dir;
        self
    }

    /// Set the agent binary directory.
    #[must_use]
    pub fn with_bin_dir(mut self, bin_dir: Option<PathBuf>) -> Self {
        self.bin_dir = bin_dir;
        self
    }

    /// Set the base process environment.
    #[must_use]
    pub fn with_env_base(mut self, env_base: EnvBase) -> Self {
        self.env_base = env_base;
        self
    }

    /// Set the mutation queue.
    #[must_use]
    pub fn with_mutation_queue(mut self, mutation_queue: FileMutationQueue) -> Self {
        self.mutation_queue = mutation_queue;
        self
    }

    /// Set session metadata.
    #[must_use]
    pub fn with_session(mut self, session: Option<Arc<dyn SessionContext>>) -> Self {
        self.session = session;
        self
    }

    /// Set image processing options.
    #[must_use]
    pub const fn with_images(mut self, images: ImageOptions) -> Self {
        self.images = images;
        self
    }
}

/// Session fields the built-in tools read.
pub trait SessionContext: Send + Sync {
    /// Current session identifier.
    fn session_id(&self) -> String;
    /// Current session file, when persisted.
    fn session_file(&self) -> Option<PathBuf> {
        None
    }
    /// Current model, when selected.
    fn model(&self) -> Option<Model> {
        None
    }
    /// Current thinking level.
    fn thinking_level(&self) -> Option<String> {
        None
    }
}

/// Image processing options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ImageOptions {
    /// Whether images are constrained to inline provider limits.
    pub auto_resize: bool,
    /// Fallback resize profile.
    pub resize: Option<ModelImageResizeOptions>,
}

impl ImageOptions {
    /// Construct default options (`auto_resize: true`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            auto_resize: true,
            resize: None,
        }
    }
}

impl Default for ImageOptions {
    fn default() -> Self {
        Self::new()
    }
}
