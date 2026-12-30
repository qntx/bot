//! Built-in coding tools for the ovo agent harness.

#![forbid(unsafe_code)]

#[cfg(test)]
use proptest as _;
#[cfg(test)]
use tempfile as _;
#[cfg(test)]
use tokio as _;

mod ansi;
mod async_file;
mod collate;
mod context;
mod diff;
mod edit_diff;
mod exec;
mod fs_access;
#[cfg(feature = "fuzzing")]
pub mod fuzzing;
mod image;
mod jsdiff;
mod node_error;
mod output;
mod path;
mod queue;
mod text;
mod tools;
mod truncate;
mod userbash;

pub use ansi::{sanitize_binary_output, split_incomplete_ansi_suffix, strip_ansi};
pub use collate::locale_compare;
pub use context::{ImageOptions, SessionContext, ToolContext, ToolContextError};
pub use diff::{DiffString, generate_diff_string, generate_unified_patch};
pub use exec::{
    CommandTransport, EnvBase, ExecCommand, ExecEnv, ExecError, ExecEvent, ExecExit, ExecPolicy,
    ExecRequest, ExecRun, Executor, KillPolicy, LocalExecutor, OutputPolicy, SandboxPolicy, Shell,
    ShellConfig, ShellError, ShellExit, StdioRun, resolve_shell_config,
};
pub use image::{
    ProcessedImage, detect_supported_image_mime_type, detect_supported_image_mime_type_from_file,
    process_image,
};
pub use node_error::fs_error_with_path;
pub use path::{PathError, resolve_read_path, resolve_to_cwd};
pub use queue::{FileMutationQueue, QueueError};
pub use tools::{
    BashOptions, BashTool, EditTool, FindTool, GrepTool, LsTool, PowerShellTool, ReadTool,
    WriteTool, all_tools, coding_tools,
};
pub use truncate::{
    DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES, GREP_MAX_LINE_LENGTH, TruncatedBy, TruncationOptions,
    TruncationResult, format_size, slice_head_units, truncate_head, truncate_line, truncate_tail,
};
pub use userbash::{UserBashError, UserBashResult, execute_user_bash};
