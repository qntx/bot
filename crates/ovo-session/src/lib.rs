//! `ovo-session` is the Rust port of pi's session manager: append-only
//! JSONL session files holding a tree of entries, an in-memory session
//! model, the compaction-aware projection that produces model context, and
//! blocking filesystem storage with discovery and listing.
//!
//! All behavior mirrors `packages/coding-agent/src/core/session-manager.ts`
//! at upstream commit 23b38e60 unless a method documents a deviation.
//! Wire format reads and writes go through `ovo_ai::json`, so bytes match
//! `JSON.stringify`/`JSON.parse` exactly.

#![forbid(unsafe_code)]

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctest;

#[cfg(test)]
use proptest as _;
#[cfg(test)]
use tempfile as _;

#[cfg(test)]
mod test_support;

mod entry;
mod js;
mod lines;
mod list;
mod messages;
mod paths;
mod projection;
mod session;
mod session_cwd;
mod session_import;
mod sources;
mod storage;
mod tree;

#[cfg(test)]
mod session_tests;

#[cfg(test)]
mod storage_tests;

pub use entry::{Entry, EntryError, EntryKind, SessionHeader};
pub use js::to_iso_string;
pub use lines::{open_session_reader, parse_session_lines, session_header_id};
pub use list::{ListProgress, ListProgressFn, SessionInfo};
pub use messages::{
    BashExecutionMessage, BranchSummaryMessage, CompactionSummaryMessage, CustomRoleMessage,
    SessionMessage, SessionMessageError,
};
pub use paths::paths_equal;
pub use projection::{
    ContextMessage, LeafSelector, ModelSelection, ProjectedEntry, SessionContext,
    SessionProjection, build_context_entries, build_session_context, build_session_projection,
    entry_context_messages, latest_compaction, project_context_entry,
};
pub use session::{
    AppendError, BranchError, BranchExportError, InvalidTrailingEntry, LoadError, NewEntry,
    NewSessionError, NewSessionOptions, Session, is_valid_session_id,
};
pub use session_cwd::{MissingSessionCwd, assert_session_cwd_exists};
pub use session_import::retarget_parent_session;
pub use sources::{Sources, SystemSources};
pub use storage::{
    CreateBranchedSessionError, CreateError, CreateOptions, ForkError, ForkOptions, ListError,
    OpenCwd, OpenError, OpenOptions, PathError, SessionManager, SessionStore,
};
pub use tree::{SessionTree, TreeNode};
