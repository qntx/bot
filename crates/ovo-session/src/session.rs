// Ported from earendil-works/pi packages/coding-agent/src/core/session-export.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/core/session-manager.ts (MIT).
//! The in-memory session model: lines, index, labels, and the leaf pointer.

#![expect(
    clippy::excessive_nesting,
    reason = "append branches mirror the upstream per-entry-type construction"
)]
#![expect(
    clippy::too_many_lines,
    reason = "append handles every entry type in one match, as upstream"
)]
#![expect(
    clippy::collapsible_if,
    reason = "validation steps mirror upstream sequencing"
)]
#![expect(
    clippy::option_if_let_else,
    reason = "branch structure mirrors upstream object construction"
)]

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use ovo_agent::AgentMessage;
use ovo_ai::json::{self, JsonError};
use ovo_ai::text::js_trim;
use ovo_ai::transcript::get_current_system_message_raw;
use ovo_ai::types::content::TextOrBlocksWithImages;
use ovo_ai::types::message::AssistantMessage;
use ovo_ai::types::usage::Usage;
use serde_json::{Map, Value};

use crate::entry::{Entry, EntryError, SessionHeader};
use crate::js;
use crate::lines::is_header;
use crate::paths;
use crate::projection::{
    ContextMessage, LeafSelector, SessionContext, SessionProjection, build_context_entries,
    build_session_projection,
};
use crate::sources::Sources;
use crate::tree::SessionTree;

/// Insertion-ordered string map with JS `Map` semantics: `set` on an
/// existing key keeps its position, delete shifts later entries down
/// (`shift_remove`).
#[derive(Clone, Debug, Default)]
struct OrderedMap<V> {
    entries: Vec<(String, V)>,
}

impl<V> OrderedMap<V> {
    fn set(&mut self, key: &str, value: V) {
        if let Some(entry) = self.entries.iter_mut().find(|(k, _)| k == key) {
            entry.1 = value;
        } else {
            self.entries.push((key.to_owned(), value));
        }
    }

    fn delete(&mut self, key: &str) {
        if let Some(position) = self.entries.iter().position(|(k, _)| k == key) {
            self.entries.remove(position);
        }
    }

    fn get(&self, key: &str) -> Option<&V> {
        self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
}

/// Options for a new session.
#[derive(Default, Clone, Debug)]
#[non_exhaustive]
pub struct NewSessionOptions {
    /// Explicit session id; must match `^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$`.
    pub id: Option<String>,
    /// Parent session path recorded in the header.
    pub parent_session: Option<String>,
}

impl NewSessionOptions {
    /// Set an explicit session id.
    #[must_use]
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Set the parent session path.
    #[must_use]
    pub fn with_parent_session(mut self, parent: impl Into<String>) -> Self {
        self.parent_session = Some(parent.into());
        self
    }
}

/// `assertValidSessionId`: alphanumeric start and end, inner alphanumerics
/// plus `-`, `_`, `.` (ASCII).
#[must_use]
pub fn is_valid_session_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    let (first, last) = (bytes.first(), bytes.last());
    let (Some(first), Some(last)) = (first, last) else {
        return false;
    };
    let inner = |byte: u8| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-');
    first.is_ascii_alphanumeric()
        && last.is_ascii_alphanumeric()
        && bytes.iter().all(|byte| inner(*byte))
}

/// Generate a unique short id: up to 100 tries of the first 8 characters of
/// a random UUID not in `has`, else a full random UUID (`sm.ts` L276–284).
fn generate_id(sources: &Arc<dyn Sources>, has: &dyn Fn(&str) -> bool) -> String {
    for _ in 0..100 {
        let uuid = sources.random_uuid();
        let id: String = uuid.chars().take(8).collect();
        if !has(&id) {
            return id;
        }
    }
    sources.random_uuid()
}

/// A new entry appended to a session. `Option<Value>` fields map to JS
/// `undefined` when `None` (key omitted) and to JSON `null` when
/// `Some(Value::Null)`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum NewEntry {
    /// A message entry; compaction and branch summaries are entries of their
    /// own and cannot be appended as messages.
    Message(AgentMessage),
    /// An answer completed after a model switch. Its attribution must not
    /// change the model selected on the branch.
    LateAssistant(Box<AssistantMessage>),
    /// A thinking level change.
    ThinkingLevelChange {
        /// The new thinking level.
        thinking_level: String,
    },
    /// A model change.
    ModelChange {
        /// The provider id.
        provider: String,
        /// The model id.
        model_id: String,
    },
    /// Model-attributed usage outside LLM context.
    Usage {
        /// Arbitrary usage category, such as `cache_warm`.
        kind: String,
        /// The provider id.
        provider: String,
        /// The model id.
        model: String,
        /// The usage record.
        usage: Usage,
        /// Optional human-readable qualifier; empty strings are dropped.
        note: Option<String>,
    },
    /// A compaction boundary.
    Compaction {
        /// The summary text.
        summary: String,
        /// First kept entry; `None` uses the compaction's own id.
        first_kept_entry_id: Option<String>,
        /// Context tokens before compaction.
        tokens_before: u64,
        /// Extension-specific data.
        details: Option<Value>,
        /// True when generated by an extension.
        from_hook: Option<bool>,
        /// Usage of the summarizing LLM call.
        usage: Option<Usage>,
    },
    /// Extension state entry, invisible to LLM context.
    Custom {
        /// Extension-defined type discriminator.
        custom_type: String,
        /// Extension-specific data.
        data: Option<Value>,
    },
    /// Session metadata (display name).
    SessionInfo {
        /// The display name; line breaks collapse to spaces and the result is trimmed.
        name: String,
    },
    /// Extension message entry, visible in LLM context.
    CustomMessage {
        /// Extension-defined type discriminator.
        custom_type: String,
        /// The message content.
        content: TextOrBlocksWithImages,
        /// Whether the TUI renders the message.
        display: bool,
        /// Extension-specific data.
        details: Option<Value>,
    },
    /// An append-only context edit of an earlier entry.
    ContextEdit {
        /// The edited entry.
        target_id: String,
        /// The replacement content (string or array), or `None` to omit the
        /// target from model context (stored as JSON `null`).
        replacement: Option<Value>,
    },
    /// A label change; `None` or the empty string clears the label.
    Label {
        /// The labelled entry.
        target_id: String,
        /// The label.
        label: Option<String>,
    },
    /// A branch summary; moves the leaf to `branch_from_id` first.
    BranchSummary {
        /// Entry the new branch starts from; `None` is the root.
        branch_from_id: Option<String>,
        /// The summary text.
        summary: String,
        /// Extension-specific data.
        details: Option<Value>,
        /// True when generated by an extension.
        from_hook: Option<bool>,
        /// Usage of the summarizing LLM call.
        usage: Option<Usage>,
    },
}

/// Why an append failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum AppendError {
    /// The target entry does not exist.
    #[error("Entry {0} not found")]
    EntryNotFound(String),
    /// The context edit target is not on the active branch.
    #[error("Entry {0} is not on the active branch")]
    NotOnActiveBranch(String),
    /// The context edit target contributes no editable model content.
    #[error("Entry {0} does not contribute editable model content")]
    NotEditable(String),
    /// The replacement is neither `null` nor string/array content.
    #[error("Context edit replacement must be null or contain string/array content")]
    InvalidReplacement,
    /// Serializing the entry line failed.
    #[error("failed to serialize entry")]
    Serialize(#[source] JsonError),
    /// Writing the entry to the session file failed (storage only).
    #[error("failed to write session file {}", path.display())]
    Write {
        /// The session file.
        path: PathBuf,
        /// The I/O error.
        #[source]
        source: std::io::Error,
    },
}

/// Why a branch failed.
#[derive(Clone, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum BranchError {
    /// The entry does not exist.
    #[error("Entry {0} not found")]
    EntryNotFound(String),
}

/// Why a trailing export entry is invalid.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum InvalidTrailingEntry {
    /// Session headers belong only at the start of the export.
    #[error("session headers cannot be trailing entries")]
    SessionHeader,
    /// Every entry needs a non-empty string id.
    #[error("id must be a non-empty string")]
    MissingId,
    /// Every entry needs a string timestamp.
    #[error("timestamp must be a string")]
    MissingTimestamp,
    /// The id already occurs in the exported branch or trailing entries.
    #[error("duplicate id")]
    DuplicateId,
    /// The entry does not continue the exported branch.
    #[error("parentId must continue the exported branch")]
    WrongParent,
    /// The entry is missing its type or has a malformed field. The underlying
    /// JSON diagnostic is omitted because it can quote private content.
    #[error("entry does not match its type: {0}")]
    Malformed(#[source] EntryError),
}

/// Why a branch export failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum BranchExportError {
    /// A trailing entry does not continue the exported branch as a valid entry.
    #[error("invalid trailing entry {index}: {reason}")]
    InvalidEntry {
        /// Zero-based trailing entry index.
        index: usize,
        /// What is invalid.
        #[source]
        reason: InvalidTrailingEntry,
    },
    /// The paths alias or one file would occupy a directory required by the other.
    #[error("export destination {} conflicts with source session file {}", output.display(), source_file.display())]
    SourceConflict {
        /// The resolved output path.
        output: PathBuf,
        /// The source session file.
        source_file: PathBuf,
    },
    /// An output record could not be encoded or read back as JSON.
    #[error("failed to round-trip a branch export record")]
    Json(#[source] JsonError),
    /// Checking the source, preparing directories or publishing the export failed.
    #[error("failed to export session branch to {}", path.display())]
    Io {
        /// The resolved output path.
        path: PathBuf,
        /// The I/O error.
        #[source]
        source: std::io::Error,
    },
}

/// Why a new session could not be started.
#[derive(Clone, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum NewSessionError {
    /// The explicit session id is invalid.
    #[error(
        "Session id must be non-empty, contain only alphanumeric characters, '-', '_', and '.', and start and end with an alphanumeric character"
    )]
    InvalidSessionId,
    /// The working directory is not an absolute path.
    #[error("cwd must be an absolute path: {0}")]
    RelativeCwd(String),
}

/// Why records could not be loaded as a session.
#[derive(Clone, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LoadError {
    /// The header declares an unsupported session version.
    #[error("session version {version} is not supported; ovo reads version 3 session files")]
    UnsupportedVersion {
        /// The version as JSON text (`1 (no version field)` when absent).
        version: String,
    },
    /// The explicit session id is invalid.
    #[error(
        "Session id must be non-empty, contain only alphanumeric characters, '-', '_', and '.', and start and end with an alphanumeric character"
    )]
    InvalidSessionId,
    /// The working directory is not an absolute path.
    #[error("cwd must be an absolute path: {0}")]
    RelativeCwd(String),
}

impl From<NewSessionError> for LoadError {
    fn from(error: NewSessionError) -> Self {
        match error {
            NewSessionError::InvalidSessionId => Self::InvalidSessionId,
            NewSessionError::RelativeCwd(cwd) => Self::RelativeCwd(cwd),
        }
    }
}

pub(crate) struct LabelsSnapshot(OrderedMap<(String, Option<String>)>);

pub(crate) struct BranchSerialization {
    pub(crate) jsonl: String,
    pub(crate) timestamp: String,
}

fn session_header(
    id: &str,
    timestamp: &str,
    cwd: &str,
    parent_session: Option<&str>,
) -> Map<String, Value> {
    let mut header = Map::new();
    header.insert("type".to_owned(), Value::String("session".to_owned()));
    header.insert("version".to_owned(), Value::Number(3.into()));
    header.insert("id".to_owned(), Value::String(id.to_owned()));
    header.insert("timestamp".to_owned(), Value::String(timestamp.to_owned()));
    header.insert("cwd".to_owned(), Value::String(cwd.to_owned()));
    if let Some(parent) = parent_session {
        header.insert("parentSession".to_owned(), Value::String(parent.to_owned()));
    }
    header
}

fn push_jsonl_record<T: ?Sized + serde::Serialize>(
    out: &mut String,
    record: &T,
) -> Result<(), JsonError> {
    out.push_str(&json::to_string(record)?);
    out.push('\n');
    Ok(())
}

struct EntryWithParent<'a> {
    map: &'a Map<String, Value>,
    parent_id: Option<&'a str>,
}

impl serde::Serialize for EntryWithParent<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;

        let has_parent = self.map.contains_key("parentId");
        let len = self.map.len() + usize::from(!has_parent);
        let mut map = serializer.serialize_map(Some(len))?;
        for (key, value) in self.map {
            if key == "parentId" {
                map.serialize_entry(key, &self.parent_id)?;
            } else {
                map.serialize_entry(key, value)?;
            }
        }
        if !has_parent {
            map.serialize_entry("parentId", &self.parent_id)?;
        }
        map.end()
    }
}

// `serde::de::IgnoredAny` uses `serde_json`'s iterative `ignore_value`,
// which skips the recursion limit; `deserialize_any` enforces the same
// depth limit as `Value` without allocating a tree.
struct ReadableJson;

impl<'de> serde::Deserialize<'de> for ReadableJson {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(Self)
    }
}

impl<'de> serde::de::Visitor<'de> for ReadableJson {
    type Value = Self;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("any valid JSON value")
    }

    fn visit_bool<E>(self, _value: bool) -> Result<Self::Value, E> {
        Ok(Self)
    }

    fn visit_i64<E>(self, _value: i64) -> Result<Self::Value, E> {
        Ok(Self)
    }

    fn visit_u64<E>(self, _value: u64) -> Result<Self::Value, E> {
        Ok(Self)
    }

    fn visit_f64<E>(self, _value: f64) -> Result<Self::Value, E> {
        Ok(Self)
    }

    fn visit_str<E>(self, _value: &str) -> Result<Self::Value, E> {
        Ok(Self)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(Self)
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<Self>()?.is_some() {}
        Ok(Self)
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<Self, Self>()?.is_some() {}
        Ok(Self)
    }
}

/// The in-memory session: header, lines in original order (including the
/// header's position and any extra `"session"`-typed objects), the id index,
/// resolved labels, and the leaf pointer.
pub struct Session {
    lines: Vec<Entry>,
    /// Latest name entry in file order, independent of the selected branch.
    last_info: Option<usize>,
    header: SessionHeader,
    /// Id to line index; the last occurrence wins, like `Map.set`.
    index: HashMap<String, usize>,
    /// First-insertion order of ids, for `children`'s `byId.values()` order.
    order: Vec<String>,
    /// Target to (label, entry timestamp when a string).
    labels: OrderedMap<(String, Option<String>)>,
    leaf: Option<String>,
    cwd: String,
    sources: Arc<dyn Sources>,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("session_id", &self.session_id())
            .field("cwd", &self.cwd)
            .field("leaf", &self.leaf)
            .field("lines", &self.lines.len())
            .finish_non_exhaustive()
    }
}

impl Session {
    /// A new in-memory session (`inMemory()`).
    ///
    /// # Errors
    /// Returns [`NewSessionError`] when `cwd` is not absolute or the
    /// explicit id is invalid.
    pub fn new(
        cwd: &str,
        options: NewSessionOptions,
        sources: Arc<dyn Sources>,
    ) -> Result<Self, NewSessionError> {
        let cwd = normalize_cwd(cwd).map_err(|()| NewSessionError::RelativeCwd(cwd.to_owned()))?;
        let mut session = Self {
            lines: Vec::new(),
            last_info: None,
            header: SessionHeader::from_map_unchecked(Map::new()),
            index: HashMap::new(),
            order: Vec::new(),
            labels: OrderedMap::default(),
            leaf: None,
            cwd,
            sources,
        };
        session.new_session(options)?;
        Ok(session)
    }

    /// Adopt parsed records (`inMemory(cwd, options, entries)` /
    /// `_loadEntries`). Records that are not objects are dropped — a
    /// deviation from upstream, which indexes them under the id `undefined`.
    ///
    /// With a header the records are adopted as they are and the version is
    /// checked (no migration); without one a new current-version header is
    /// prepended.
    ///
    /// # Errors
    /// Returns [`LoadError::UnsupportedVersion`] when the header version is
    /// not a JSON number ≥ 3, and the `NewSessionError` variants when no
    /// header exists and the options or cwd are invalid.
    pub fn from_records(
        cwd: &str,
        options: NewSessionOptions,
        records: Vec<Value>,
        sources: Arc<dyn Sources>,
    ) -> Result<Self, LoadError> {
        let cwd = normalize_cwd(cwd).map_err(|()| LoadError::RelativeCwd(cwd.to_owned()))?;
        let objects: Vec<Map<String, Value>> = records
            .into_iter()
            .filter_map(|value| match value {
                Value::Object(map) => Some(map),
                _ => None,
            })
            .collect();
        let header_position = objects
            .iter()
            .position(|map| is_header(&Value::Object(map.clone())));

        let mut session = Self {
            lines: Vec::new(),
            last_info: None,
            header: SessionHeader::from_map_unchecked(Map::new()),
            index: HashMap::new(),
            order: Vec::new(),
            labels: OrderedMap::default(),
            leaf: None,
            cwd,
            sources,
        };

        if let Some(position) = header_position {
            let Some(header) = objects.get(position) else {
                return Err(LoadError::UnsupportedVersion {
                    version: "unknown".to_owned(),
                });
            };
            check_version(header.get("version"))?;
            session.header = SessionHeader::from_map_unchecked(header.clone());
            session.lines = objects.into_iter().map(Entry::from_map).collect();
        } else {
            session.new_session(options)?;
            session
                .lines
                .extend(objects.into_iter().map(Entry::from_map));
        }
        session.rebuild_index();
        Ok(session)
    }

    /// Start a new session in place: new header, cleared lines and index.
    ///
    /// # Errors
    /// Returns [`NewSessionError::InvalidSessionId`] for an invalid explicit id.
    pub fn new_session(&mut self, options: NewSessionOptions) -> Result<(), NewSessionError> {
        if let Some(id) = &options.id {
            if !is_valid_session_id(id) {
                return Err(NewSessionError::InvalidSessionId);
            }
        }
        // The id is generated before the timestamp, as upstream.
        let id = options.id.unwrap_or_else(|| self.sources.uuid_v7());
        let timestamp = js::to_iso_string(self.sources.now_ms());
        let header = session_header(
            &id,
            &timestamp,
            &self.cwd,
            options.parent_session.as_deref(),
        );
        self.header = SessionHeader::from_map_unchecked(header.clone());
        self.lines = vec![Entry::from_map(header)];
        self.last_info = None;
        self.index.clear();
        self.order.clear();
        self.labels = OrderedMap::default();
        self.leaf = None;
        Ok(())
    }

    fn rebuild_index(&mut self) {
        self.last_info = None;
        self.index.clear();
        self.order.clear();
        self.labels = OrderedMap::default();
        self.leaf = None;
        for (position, entry) in self.lines.iter().enumerate() {
            if entry.entry_type() == Some("session") {
                continue;
            }
            if let Some(id) = entry.id() {
                if !self.index.contains_key(id) {
                    self.order.push(id.to_owned());
                }
                self.index.insert(id.to_owned(), position);
                self.leaf = Some(id.to_owned());
            }
            if entry.entry_type() == Some("session_info") {
                self.last_info = Some(position);
            }
            if entry.entry_type() == Some("label") {
                let Some(target) = entry.as_map().get("targetId").and_then(Value::as_str) else {
                    continue;
                };
                let target = target.to_owned();
                let label = entry.as_map().get("label");
                match label {
                    Some(Value::String(text)) if json::is_truthy(&Value::String(text.clone())) => {
                        let timestamp = entry.timestamp().map(str::to_owned);
                        self.labels.set(&target, (text.clone(), timestamp));
                    }
                    Some(value) if json::is_truthy(value) => {
                        // Truthy non-string labels are ignored (deviation:
                        // upstream stores the raw value).
                    }
                    _ => {
                        self.labels.delete(&target);
                    }
                }
            }
        }
    }

    /// The session header.
    #[must_use]
    pub const fn header(&self) -> &SessionHeader {
        &self.header
    }

    /// The session id.
    #[must_use]
    pub fn session_id(&self) -> &str {
        self.header.id()
    }

    /// The lexically normalised working directory.
    #[must_use]
    pub fn cwd(&self) -> &str {
        &self.cwd
    }

    /// The leaf entry id.
    #[must_use]
    pub fn leaf_id(&self) -> Option<&str> {
        self.leaf.as_deref()
    }

    /// The leaf entry.
    #[must_use]
    pub fn leaf_entry(&self) -> Option<&Entry> {
        self.leaf.as_deref().and_then(|id| self.entry(id))
    }

    /// Look up an entry by id.
    #[must_use]
    pub fn entry(&self, id: &str) -> Option<&Entry> {
        self.index
            .get(id)
            .and_then(|position| self.lines.get(*position))
    }

    /// Every non-`"session"` object in file order.
    pub fn entries(&self) -> impl Iterator<Item = &Entry> {
        self.lines
            .iter()
            .filter(|entry| entry.entry_type() != Some("session"))
    }

    /// Number of distinct string ids (`byId.size`).
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.index.len()
    }

    /// Direct children of an entry, in `byId.values()` insertion order.
    #[must_use]
    pub fn children(&self, parent_id: &str) -> Vec<&Entry> {
        self.order
            .iter()
            .filter_map(|id| self.index.get(id))
            .filter_map(|position| self.lines.get(*position))
            .filter(|entry| entry.parent_id() == Some(parent_id))
            .collect()
    }

    /// The resolved label of an entry.
    #[must_use]
    pub fn label(&self, id: &str) -> Option<&str> {
        self.labels.get(id).map(|(label, _)| label.as_str())
    }

    /// Timestamp of the latest label change for an entry, when a string.
    #[must_use]
    pub(crate) fn label_timestamp(&self, id: &str) -> Option<&str> {
        self.labels
            .get(id)
            .and_then(|(_, timestamp)| timestamp.as_deref())
    }

    /// Walk from `from` (or the leaf) to the root, in root-to-leaf order.
    ///
    /// Only non-empty string parents are followed. Deviation: the walk stops
    /// at the first repeated entry where upstream loops forever on
    /// self-parents and cycles.
    #[must_use]
    pub fn branch_path(&self, from: Option<&str>) -> Vec<&Entry> {
        let start = from.or(self.leaf.as_deref());
        let entries: Vec<&Entry> = self.entries().collect();
        crate::projection::walk_path(&entries, start)
    }

    /// The session as a tree; orphaned entries are roots.
    #[must_use]
    pub fn tree(&self) -> SessionTree<'_> {
        SessionTree::build(self)
    }

    /// The latest session name: trimmed, empty cleared. Deviation: a
    /// non-string `name` reads as `None` where upstream throws.
    #[must_use]
    pub fn session_name(&self) -> Option<String> {
        let entry = self.lines.get(self.last_info?)?;
        let name = js_trim(entry.as_map().get("name")?.as_str()?);
        (!name.is_empty()).then(|| name.to_owned())
    }

    /// The compaction-aware context entry list for the active branch.
    #[must_use]
    pub fn build_context_entries(&self) -> Vec<&Entry> {
        let entries: Vec<&Entry> = self.entries().collect();
        build_context_entries(&entries, self.selector())
    }

    /// The provenance-preserving projection of the active branch.
    #[must_use]
    pub fn build_session_projection(&self) -> SessionProjection<'_> {
        let entries: Vec<&Entry> = self.entries().collect();
        build_session_projection(&entries, self.selector())
    }

    /// The finalized model context of the active branch.
    #[must_use]
    pub fn build_session_context(&self) -> SessionContext {
        let entries: Vec<&Entry> = self.entries().collect();
        crate::projection::build_session_context(&entries, self.selector())
    }

    fn selector(&self) -> LeafSelector<'_> {
        match self.leaf.as_deref() {
            Some(id) => LeafSelector::Id(id),
            // A `None` leaf means "before any entries": the empty projection.
            None => LeafSelector::Root,
        }
    }

    fn base_object(&self, entry_type: &str, id: &str) -> Map<String, Value> {
        let mut map = Map::new();
        map.insert("type".to_owned(), Value::String(entry_type.to_owned()));
        map.insert("id".to_owned(), Value::String(id.to_owned()));
        let parent = match &self.leaf {
            Some(leaf) => Value::String(leaf.clone()),
            None => Value::Null,
        };
        map.insert("parentId".to_owned(), parent);
        map.insert(
            "timestamp".to_owned(),
            Value::String(js::to_iso_string(self.sources.now_ms())),
        );
        map
    }

    fn mint_id(&self) -> String {
        generate_id(&self.sources, &|id| self.index.contains_key(id))
    }

    fn finish_append(&mut self, entry: Entry) -> String {
        let id = entry.id().unwrap_or_default().to_owned();
        if !self.index.contains_key(&id) {
            self.order.push(id.clone());
        }
        self.index.insert(id.clone(), self.lines.len());
        if entry.entry_type() == Some("session_info") {
            self.last_info = Some(self.lines.len());
        }
        self.lines.push(entry);
        self.leaf = Some(id.clone());
        id
    }

    fn append_message(
        &mut self,
        message: AgentMessage,
        preserve_model: bool,
    ) -> Result<String, AppendError> {
        let id = self.mint_id();
        let mut map = self.base_object("message", &id);
        let value =
            json::from_str::<Value>(&json::to_string(&message).map_err(AppendError::Serialize)?)
                .map_err(AppendError::Serialize)?;
        map.insert("message".to_owned(), value);
        if preserve_model {
            // Keep this in the same durable record, outside the provider message.
            map.insert("preserveModel".to_owned(), Value::Bool(true));
        }
        let mut record = Entry::from_map(map);
        if let AgentMessage::Assistant(assistant) = message {
            record.error_classification = assistant.error_classification;
        }
        Ok(self.finish_append(record))
    }

    /// Append an entry as a child of the current leaf and advance the leaf.
    /// Never fails for I/O; persistence is the storage layer's concern.
    ///
    /// # Errors
    /// Returns [`AppendError`] for invalid context edits, missing label or
    /// branch targets, and serialization failures.
    pub fn append(&mut self, entry: NewEntry) -> Result<String, AppendError> {
        match entry {
            NewEntry::Message(message) => self.append_message(message, false),
            NewEntry::LateAssistant(answer) => {
                self.append_message(AgentMessage::Assistant(answer), true)
            }
            NewEntry::ThinkingLevelChange { thinking_level } => {
                let id = self.mint_id();
                let mut map = self.base_object("thinking_level_change", &id);
                map.insert("thinkingLevel".to_owned(), Value::String(thinking_level));
                Ok(self.finish_append(Entry::from_map(map)))
            }
            NewEntry::ModelChange { provider, model_id } => {
                let id = self.mint_id();
                let mut map = self.base_object("model_change", &id);
                map.insert("provider".to_owned(), Value::String(provider));
                map.insert("modelId".to_owned(), Value::String(model_id));
                Ok(self.finish_append(Entry::from_map(map)))
            }
            NewEntry::Usage {
                kind,
                provider,
                model,
                usage,
                note,
            } => {
                let id = self.mint_id();
                let mut map = self.base_object("usage", &id);
                map.insert("kind".to_owned(), Value::String(kind));
                map.insert("provider".to_owned(), Value::String(provider));
                map.insert("model".to_owned(), Value::String(model));
                let usage_value = json::from_str::<Value>(
                    &json::to_string(&usage).map_err(AppendError::Serialize)?,
                )
                .map_err(AppendError::Serialize)?;
                map.insert("usage".to_owned(), usage_value);
                if let Some(note) = note {
                    if !note.is_empty() {
                        map.insert("note".to_owned(), Value::String(note));
                    }
                }
                Ok(self.finish_append(Entry::from_map(map)))
            }
            NewEntry::Compaction {
                summary,
                first_kept_entry_id,
                tokens_before,
                details,
                from_hook,
                usage,
            } => self.append_compaction(
                summary,
                first_kept_entry_id,
                tokens_before,
                details,
                usage,
                from_hook,
            ),
            NewEntry::Custom { custom_type, data } => {
                let id = self.mint_id();
                // `type,customType,data?,id,parentId,timestamp` — custom fields first.
                let mut map = Map::new();
                map.insert("type".to_owned(), Value::String("custom".to_owned()));
                map.insert("customType".to_owned(), Value::String(custom_type));
                if let Some(data) = data {
                    map.insert("data".to_owned(), data);
                }
                map.insert("id".to_owned(), Value::String(id));
                let parent = match &self.leaf {
                    Some(leaf) => Value::String(leaf.clone()),
                    None => Value::Null,
                };
                map.insert("parentId".to_owned(), parent);
                map.insert(
                    "timestamp".to_owned(),
                    Value::String(js::to_iso_string(self.sources.now_ms())),
                );
                Ok(self.finish_append(Entry::from_map(map)))
            }
            NewEntry::SessionInfo { name } => {
                let mut sanitized = String::new();
                let mut in_run = false;
                for c in name.chars() {
                    if matches!(c, '\r' | '\n') {
                        if !in_run {
                            sanitized.push(' ');
                        }
                        in_run = true;
                    } else {
                        in_run = false;
                        sanitized.push(c);
                    }
                }
                let sanitized = js_trim(&sanitized).to_owned();
                let id = self.mint_id();
                let mut map = self.base_object("session_info", &id);
                map.insert("name".to_owned(), Value::String(sanitized));
                Ok(self.finish_append(Entry::from_map(map)))
            }
            NewEntry::CustomMessage {
                custom_type,
                content,
                display,
                details,
            } => {
                let id = self.mint_id();
                let mut map = Map::new();
                map.insert(
                    "type".to_owned(),
                    Value::String("custom_message".to_owned()),
                );
                map.insert("customType".to_owned(), Value::String(custom_type));
                let content_value = json::from_str::<Value>(
                    &json::to_string(&content).map_err(AppendError::Serialize)?,
                )
                .map_err(AppendError::Serialize)?;
                map.insert("content".to_owned(), content_value);
                map.insert("display".to_owned(), Value::Bool(display));
                if let Some(details) = details {
                    map.insert("details".to_owned(), details);
                }
                map.insert("id".to_owned(), Value::String(id));
                let parent = match &self.leaf {
                    Some(leaf) => Value::String(leaf.clone()),
                    None => Value::Null,
                };
                map.insert("parentId".to_owned(), parent);
                map.insert(
                    "timestamp".to_owned(),
                    Value::String(js::to_iso_string(self.sources.now_ms())),
                );
                Ok(self.finish_append(Entry::from_map(map)))
            }
            NewEntry::ContextEdit {
                target_id,
                replacement,
            } => self.append_context_edit(&target_id, replacement),
            NewEntry::Label { target_id, label } => self.append_label(&target_id, label),
            NewEntry::BranchSummary {
                branch_from_id,
                summary,
                details,
                from_hook,
                usage,
            } => {
                if let Some(branch_from) = &branch_from_id {
                    if !self.index.contains_key(branch_from.as_str()) {
                        return Err(AppendError::EntryNotFound(branch_from.clone()));
                    }
                }
                let from_id = self.leaf.clone().unwrap_or_else(|| "root".to_owned());
                let id = self.mint_id();
                let mut map = Map::new();
                map.insert(
                    "type".to_owned(),
                    Value::String("branch_summary".to_owned()),
                );
                map.insert("id".to_owned(), Value::String(id));
                let parent = match &branch_from_id {
                    Some(branch_from) => Value::String(branch_from.clone()),
                    None => Value::Null,
                };
                map.insert("parentId".to_owned(), parent);
                map.insert(
                    "timestamp".to_owned(),
                    Value::String(js::to_iso_string(self.sources.now_ms())),
                );
                map.insert("fromId".to_owned(), Value::String(from_id));
                map.insert("summary".to_owned(), Value::String(summary));
                if let Some(details) = details {
                    map.insert("details".to_owned(), details);
                }
                if let Some(usage) = usage {
                    let usage_value = json::from_str::<Value>(
                        &json::to_string(&usage).map_err(AppendError::Serialize)?,
                    )
                    .map_err(AppendError::Serialize)?;
                    map.insert("usage".to_owned(), usage_value);
                }
                if let Some(from_hook) = from_hook {
                    map.insert("fromHook".to_owned(), Value::Bool(from_hook));
                }
                Ok(self.finish_append(Entry::from_map(map)))
            }
        }
    }

    fn append_compaction(
        &mut self,
        summary: String,
        first_kept_entry_id: Option<String>,
        tokens_before: u64,
        details: Option<Value>,
        usage: Option<Usage>,
        from_hook: Option<bool>,
    ) -> Result<String, AppendError> {
        // The timestamp is fixed first, then the system message is captured
        // from the projection BEFORE the new id exists (`sm.ts` L1340–1358).
        let timestamp_ms = self.sources.now_ms();
        let timestamp = js::to_iso_string(timestamp_ms);
        let system_message = {
            let entries: Vec<&Entry> = self.entries().collect();
            let projection = build_session_projection(&entries, self.selector());
            get_current_system_message_raw(projection.messages.iter().map(ContextMessage::as_map))
        };
        let id = self.mint_id();
        let mut map = Map::new();
        map.insert("type".to_owned(), Value::String("compaction".to_owned()));
        map.insert("id".to_owned(), Value::String(id.clone()));
        let parent = match &self.leaf {
            Some(leaf) => Value::String(leaf.clone()),
            None => Value::Null,
        };
        map.insert("parentId".to_owned(), parent);
        map.insert("timestamp".to_owned(), Value::String(timestamp.clone()));
        map.insert("summary".to_owned(), Value::String(summary));
        let first_kept = first_kept_entry_id.unwrap_or_else(|| id.clone());
        map.insert("firstKeptEntryId".to_owned(), Value::String(first_kept));
        map.insert(
            "tokensBefore".to_owned(),
            json::from_str::<Value>(
                &json::to_string(&tokens_before).map_err(AppendError::Serialize)?,
            )
            .map_err(AppendError::Serialize)?,
        );
        if let Some(details) = details {
            map.insert("details".to_owned(), details);
        }
        if let Some(usage) = usage {
            let usage_value =
                json::from_str::<Value>(&json::to_string(&usage).map_err(AppendError::Serialize)?)
                    .map_err(AppendError::Serialize)?;
            map.insert("usage".to_owned(), usage_value);
        }
        if let Some(from_hook) = from_hook {
            map.insert("fromHook".to_owned(), Value::Bool(from_hook));
        }
        if let Some(mut system_message) = system_message {
            if let Some(ms) = js::date_value(&Value::String(timestamp)) {
                // The key already exists in the replayed message, so its
                // position is kept.
                system_message.insert("timestamp".to_owned(), Value::Number(ms.into()));
            }
            map.insert("systemMessage".to_owned(), Value::Object(system_message));
        }
        Ok(self.finish_append(Entry::from_map(map)))
    }

    fn append_context_edit(
        &mut self,
        target_id: &str,
        replacement: Option<Value>,
    ) -> Result<String, AppendError> {
        if let Some(content) = &replacement {
            if !content.is_string() && !content.is_array() {
                return Err(AppendError::InvalidReplacement);
            }
        }
        if !self.index.contains_key(target_id) {
            return Err(AppendError::EntryNotFound(target_id.to_owned()));
        }
        let on_branch = self
            .branch_path(None)
            .iter()
            .any(|entry| entry.id() == Some(target_id));
        if !on_branch {
            return Err(AppendError::NotOnActiveBranch(target_id.to_owned()));
        }
        let target = self
            .index
            .get(target_id)
            .and_then(|position| self.lines.get(*position));
        let Some(target) = target else {
            return Err(AppendError::EntryNotFound(target_id.to_owned()));
        };
        let message_role = if target.entry_type() == Some("message") {
            target
                .as_map()
                .get("message")
                .and_then(|message| message.get("role"))
                .and_then(Value::as_str)
        } else {
            None
        };
        let editable = target.entry_type() == Some("custom_message")
            || matches!(message_role, Some("user" | "assistant" | "toolResult"));
        if !editable {
            return Err(AppendError::NotEditable(target_id.to_owned()));
        }
        let target_role = match target.entry_type() {
            Some("message") => message_role,
            _ => Some("custom"),
        };
        let normalized = match (replacement, target_role) {
            (Some(Value::String(text)), Some("assistant" | "toolResult")) => {
                let mut block = Map::new();
                block.insert("type".to_owned(), Value::String("text".to_owned()));
                block.insert("text".to_owned(), Value::String(text));
                Some(Value::Array(vec![Value::Object(block)]))
            }
            (other, _) => other,
        };
        let id = self.mint_id();
        let mut map = self.base_object("context_edit", &id);
        map.insert("targetId".to_owned(), Value::String(target_id.to_owned()));
        let replacement_value = match normalized {
            Some(content) => {
                let mut wrapper = Map::new();
                wrapper.insert("content".to_owned(), content);
                Value::Object(wrapper)
            }
            None => Value::Null,
        };
        map.insert("replacement".to_owned(), replacement_value);
        Ok(self.finish_append(Entry::from_map(map)))
    }

    fn append_label(
        &mut self,
        target_id: &str,
        label: Option<String>,
    ) -> Result<String, AppendError> {
        if !self.index.contains_key(target_id) {
            return Err(AppendError::EntryNotFound(target_id.to_owned()));
        }
        let id = self.mint_id();
        let mut map = self.base_object("label", &id);
        map.insert("targetId".to_owned(), Value::String(target_id.to_owned()));
        if let Some(label) = &label {
            map.insert("label".to_owned(), Value::String(label.clone()));
        }
        let timestamp = map
            .get("timestamp")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let result = self.finish_append(Entry::from_map(map));
        match label {
            Some(text) if !text.is_empty() => {
                self.labels.set(target_id, (text, timestamp));
            }
            _ => {
                self.labels.delete(target_id);
            }
        }
        Ok(result)
    }

    /// Move the leaf pointer to an earlier entry.
    ///
    /// # Errors
    /// Returns [`BranchError::EntryNotFound`] when the id is unknown.
    pub fn branch(&mut self, id: &str) -> Result<(), BranchError> {
        if !self.index.contains_key(id) {
            return Err(BranchError::EntryNotFound(id.to_owned()));
        }
        self.leaf = Some(id.to_owned());
        Ok(())
    }

    /// Reset the leaf pointer to before any entries; the next append creates
    /// a new root.
    pub fn reset_leaf(&mut self) {
        self.leaf = None;
    }

    /// Replace this session with the root-to-leaf path of `leaf_id`
    /// (`createBranchedSession`, in-memory variant: no parent session path).
    ///
    /// Label entries on the path are dropped and recreated after it, chained
    /// from the last kept entry; entries parented to a removed label are
    /// re-chained to the entry the label preceded.
    ///
    /// # Errors
    /// Returns [`BranchError::EntryNotFound`] when the path is empty.
    pub fn create_branched_session(&mut self, leaf_id: &str) -> Result<(), BranchError> {
        *self = self.branched_session(leaf_id, None)?;
        Ok(())
    }

    pub(crate) fn branched_session(
        &self,
        leaf_id: &str,
        parent_session: Option<String>,
    ) -> Result<Self, BranchError> {
        let path = self.branch_path(Some(leaf_id));
        if path.is_empty() {
            return Err(BranchError::EntryNotFound(leaf_id.to_owned()));
        }

        let mut kept: Vec<Map<String, Value>> = Vec::new();
        let mut replacement_by_label: HashMap<String, String> = HashMap::new();
        let mut pending_labels: Vec<String> = Vec::new();
        let mut path_parent: Option<String> = None;
        for entry in &path {
            let entry_id = entry.id().unwrap_or_default().to_owned();
            if entry.entry_type() == Some("label") {
                pending_labels.push(entry_id);
                continue;
            }
            for label_id in std::mem::take(&mut pending_labels) {
                replacement_by_label.insert(label_id, entry_id.clone());
            }
            let mut copy = entry.as_map().clone();
            match &path_parent {
                Some(parent) => {
                    copy.insert("parentId".to_owned(), Value::String(parent.clone()));
                }
                None => {
                    copy.insert("parentId".to_owned(), Value::Null);
                }
            }
            if entry.entry_type() == Some("compaction") {
                if let Some(first_kept) = copy.get("firstKeptEntryId").and_then(Value::as_str) {
                    if first_kept != entry_id {
                        if let Some(replacement) = replacement_by_label.get(first_kept) {
                            let replacement = replacement.clone();
                            copy.insert("firstKeptEntryId".to_owned(), Value::String(replacement));
                        }
                    }
                }
            }
            path_parent = Some(entry_id);
            kept.push(copy);
        }

        let kept_ids: Vec<String> = kept
            .iter()
            .filter_map(|map| map.get("id").and_then(Value::as_str).map(str::to_owned))
            .collect();
        let mut branch = Self::new(
            &self.cwd,
            NewSessionOptions {
                id: None,
                parent_session,
            },
            Arc::clone(&self.sources),
        )
        .map_err(|_| BranchError::EntryNotFound(leaf_id.to_owned()))?;
        branch.lines.extend(kept.into_iter().map(Entry::from_map));
        let mut used = kept_ids.clone();
        let mut parent_id = kept_ids.last().cloned();
        for (target, (label, timestamp)) in &self.labels.entries {
            if !kept_ids.contains(target) {
                continue;
            }
            let id = generate_id(&self.sources, &|id| {
                used.iter().any(|used_id| used_id == id)
            });
            used.push(id.clone());
            let mut map = Map::new();
            map.insert("type".to_owned(), Value::String("label".to_owned()));
            map.insert("id".to_owned(), Value::String(id.clone()));
            match &parent_id {
                Some(parent) => {
                    map.insert("parentId".to_owned(), Value::String(parent.clone()));
                }
                None => {
                    map.insert("parentId".to_owned(), Value::Null);
                }
            }
            map.insert(
                "timestamp".to_owned(),
                timestamp.clone().map_or(Value::Null, Value::String),
            );
            map.insert("targetId".to_owned(), Value::String(target.clone()));
            map.insert("label".to_owned(), Value::String(label.clone()));
            parent_id = Some(id);
            branch.lines.push(Entry::from_map(map));
        }
        branch.rebuild_index();
        Ok(branch)
    }

    /// Serialize the active branch as version 3 JSONL without changing the session.
    ///
    /// A fresh header keeps the session ID and cwd and uses the current UTC
    /// timestamp. Entries follow from root to leaf, preserving every field
    /// except `parentId`. The first parent is null and each subsequent parent
    /// is the previous exported ID. Each compact record ends with one LF.
    ///
    /// `trailing` receives the leaf ID (or `None` for an empty branch) and
    /// the header timestamp. Its export-only entries must continue the chain
    /// in order, with valid entry shapes, string timestamps (not parsed as
    /// dates) and nonempty IDs unique across the entire export. A leaf with
    /// an empty ID cannot be continued because the reader treats an empty
    /// parent ID as the end of the chain.
    ///
    /// # Errors
    /// Returns [`BranchExportError::InvalidEntry`] with the zero-based tail
    /// index and reason, without quoting entry values, or [`BranchExportError::Json`]
    /// if a record cannot be encoded or read back.
    pub fn serialize_branch(
        &self,
        trailing: impl FnOnce(Option<&str>, &str) -> Vec<Entry>,
    ) -> Result<String, BranchExportError> {
        self.serialize_branch_with_timestamp(trailing)
            .map(|serialization| serialization.jsonl)
    }

    pub(crate) fn serialize_branch_with_timestamp(
        &self,
        trailing: impl FnOnce(Option<&str>, &str) -> Vec<Entry>,
    ) -> Result<BranchSerialization, BranchExportError> {
        let timestamp = js::to_iso_string(self.sources.now_ms());
        let mut out = String::new();
        push_jsonl_record(
            &mut out,
            &session_header(self.session_id(), &timestamp, &self.cwd, None),
        )
        .map_err(BranchExportError::Json)?;

        let mut parent_id: Option<&str> = None;
        let mut exported_ids = HashSet::new();
        for entry in self.branch_path(None) {
            push_jsonl_record(
                &mut out,
                &EntryWithParent {
                    map: entry.as_map(),
                    parent_id,
                },
            )
            .map_err(BranchExportError::Json)?;
            parent_id = entry.id();
            exported_ids.extend(parent_id);
        }

        let trailing_entries = trailing(parent_id, &timestamp);
        for (index, entry) in trailing_entries.iter().enumerate() {
            let invalid = |reason| BranchExportError::InvalidEntry { index, reason };
            if entry.entry_type() == Some("session") {
                return Err(invalid(InvalidTrailingEntry::SessionHeader));
            }
            let Some(id) = entry.id().filter(|id| !id.is_empty()) else {
                return Err(invalid(InvalidTrailingEntry::MissingId));
            };
            if entry.timestamp().is_none() {
                return Err(invalid(InvalidTrailingEntry::MissingTimestamp));
            }
            let parent_matches = match (entry.as_map().get("parentId"), parent_id) {
                (Some(Value::Null), None) => true,
                (Some(Value::String(actual)), Some(expected)) => {
                    !expected.is_empty() && actual == expected
                }
                _ => false,
            };
            if !parent_matches {
                return Err(invalid(InvalidTrailingEntry::WrongParent));
            }
            if let Err(mut error) = entry.kind() {
                if let EntryError::MalformedField { source, .. } = &mut error {
                    *source = None;
                }
                return Err(invalid(InvalidTrailingEntry::Malformed(error)));
            }
            if !exported_ids.insert(id) {
                return Err(invalid(InvalidTrailingEntry::DuplicateId));
            }
            parent_id = Some(id);
            push_jsonl_record(&mut out, entry.as_map()).map_err(BranchExportError::Json)?;
        }

        // The loader skips parse failures. In compact JSON a reserved first
        // key at any depth can trigger serde_json's feature-dependent Value
        // decoding (RawValue or Number), not ordinary map traversal.
        for line in out.lines() {
            if line.contains(r#"{"$serde_json::private::"#) {
                json::from_str::<Value>(line).map_err(BranchExportError::Json)?;
            } else {
                json::from_str::<ReadableJson>(line).map_err(BranchExportError::Json)?;
            }
        }
        Ok(BranchSerialization {
            jsonl: out,
            timestamp,
        })
    }

    /// Every line serialized compactly plus `"\n"`, in original order.
    ///
    /// # Errors
    /// Returns the `serde_json` error when serialization fails.
    pub fn to_jsonl(&self) -> Result<String, JsonError> {
        let mut out = String::new();
        for line in &self.lines {
            push_jsonl_record(&mut out, line.as_map())?;
        }
        Ok(out)
    }

    /// Roll back the append of `id` after a persistence failure: drop the
    /// line and index entry, restore the previous leaf, and restore the
    /// label map snapshot when present (`sm.ts` `_appendEntry`, issue #10166).
    pub(crate) fn rollback_append(
        &mut self,
        id: &str,
        previous_leaf: Option<String>,
        labels_snapshot: Option<LabelsSnapshot>,
    ) {
        if self.lines.last().and_then(Entry::id) == Some(id) {
            self.lines.pop();
        } else if let Some(position) = self.index.get(id).copied() {
            self.lines.remove(position);
        }
        self.last_info = self
            .lines
            .iter()
            .rposition(|entry| entry.entry_type() == Some("session_info"));
        self.index.remove(id);
        if let Some(position) = self.order.iter().position(|known| known == id) {
            self.order.remove(position);
        }
        self.leaf = previous_leaf;
        if let Some(LabelsSnapshot(labels)) = labels_snapshot {
            self.labels = labels;
        }
    }

    /// Snapshot of the ordered label map for rollback.
    pub(crate) fn labels_snapshot(&self) -> LabelsSnapshot {
        LabelsSnapshot(self.labels.clone())
    }

    /// True when any line is a user or assistant message entry.
    pub(crate) fn has_conversation(&self) -> bool {
        self.lines.iter().any(|entry| {
            entry.entry_type() == Some("message")
                && matches!(
                    entry
                        .as_map()
                        .get("message")
                        .and_then(|message| message.get("role"))
                        .and_then(Value::as_str),
                    Some("user" | "assistant")
                )
        })
    }
}

/// The version check of `_loadEntries`: `version` must be a JSON number
/// ≥ 3; absent or null reads as v1, anything else is its JSON text.
pub(crate) fn check_version(version: Option<&Value>) -> Result<(), LoadError> {
    let ok =
        matches!(version, Some(Value::Number(number)) if number.as_f64().is_some_and(|v| v >= 3.0));
    if ok {
        return Ok(());
    }
    let version_text = match version {
        None | Some(Value::Null) => "1 (no version field)".to_owned(),
        Some(value) => json::to_string(value).unwrap_or_else(|_| "unknown".to_owned()),
    };
    Err(LoadError::UnsupportedVersion {
        version: version_text,
    })
}

fn normalize_cwd(cwd: &str) -> Result<String, ()> {
    let resolved = paths::resolve(cwd).map_err(|_| ())?;
    Ok(resolved.to_string_lossy().into_owned())
}
