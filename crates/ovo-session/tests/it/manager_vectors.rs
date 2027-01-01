//! `SESSION-MANAGER` vector replay: drives the declarative scenarios of
//! the manager vectors through `ovo-session` and compares every step
//! result against the upstream recording. See
//! `scripts/parity/generate-session.ts` for the scenario semantics.

#![cfg(unix)]
// parity: SESSION-MANAGER
// parity: SESSION-CONTEXT-EDIT
// parity: SESSION-JS-DATE

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ovo_ai::types::usage::Usage;
use ovo_session::{
    AppendError, CreateBranchedSessionError, CreateOptions, Entry, ForkError, ForkOptions,
    LeafSelector, NewEntry, NewSessionOptions, OpenError, OpenOptions, Session, SessionManager,
    SessionStore, Sources,
};
use serde_json::{Map, Value, json};

use crate::support::{encoded_root, first_diff, js_value_eq, substitute, vector_cases};

pub(crate) struct ReplaySources {
    pub(crate) now: AtomicI64,
    pub(crate) uuids: Mutex<VecDeque<String>>,
    pub(crate) counter: AtomicU64,
    pub(crate) uuidv7: Mutex<VecDeque<String>>,
}

impl ReplaySources {
    pub(crate) fn new(uuids: Vec<String>) -> Self {
        Self {
            now: AtomicI64::new(0),
            uuids: Mutex::new(uuids.into()),
            counter: AtomicU64::new(0),
            uuidv7: Mutex::new(VecDeque::new()),
        }
    }
}

impl Sources for ReplaySources {
    fn now_ms(&self) -> i64 {
        self.now.load(Ordering::SeqCst)
    }

    fn random_uuid(&self) -> String {
        if let Some(queued) = self.uuids.lock().unwrap().pop_front() {
            return queued;
        }
        let n = self.counter.fetch_add(1, Ordering::SeqCst) + 1;
        format!("{n:08x}-0000-4000-8000-{n:012x}")
    }

    fn uuid_v7(&self) -> String {
        match self.uuidv7.lock().unwrap().pop_front() {
            Some(id) => id,
            None => panic!("uuid_v7 consumed beyond the step's recorded queue"),
        }
    }
}

#[derive(Debug)]
pub(crate) struct StepError {
    pub(crate) message: String,
    pub(crate) io: bool,
    pub(crate) unsupported_version: bool,
}

pub(crate) type Outcome = Result<Value, StepError>;

fn err<E: std::fmt::Display>(error: &E, io: bool) -> StepError {
    StepError {
        message: error.to_string(),
        io,
        unsupported_version: false,
    }
}

pub(crate) struct Ctx {
    pub(crate) root: PathBuf,
    pub(crate) root_text: String,
    pub(crate) encoded: String,
    pub(crate) sources: Arc<ReplaySources>,
    pub(crate) store: SessionStore,
    pub(crate) managers: HashMap<String, SessionManager>,
    pub(crate) refs: HashMap<String, String>,
    /// Bytes each path was last written with, per writeFile/appendFile.
    pub(crate) written: HashMap<String, String>,
}

impl Ctx {
    pub(crate) fn manager(&self, name: &str) -> &SessionManager {
        self.managers
            .get(name)
            .unwrap_or_else(|| panic!("unknown manager {name}"))
    }

    pub(crate) fn manager_mut(&mut self, name: &str) -> &mut SessionManager {
        self.managers
            .get_mut(name)
            .unwrap_or_else(|| panic!("unknown manager {name}"))
    }
}

pub(crate) fn path_string(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

// Placeholder resolution in inputs (`$ROOT`, `$ref`, `$file`, `$entries`,
// `$header`, `$repeat`), mirroring the generator's `resolve`.

pub(crate) fn resolve(value: &Value, ctx: &Ctx) -> Value {
    match value {
        Value::String(text) => Value::String(
            text.replace("$ENCODED_ROOT", &ctx.encoded)
                .replace("$ROOT", &ctx.root_text),
        ),
        Value::Array(items) => Value::Array(items.iter().map(|item| resolve(item, ctx)).collect()),
        Value::Object(map) => {
            if let Some(reference) = map.get("$ref").and_then(Value::as_str) {
                return Value::String(
                    ctx.refs
                        .get(reference)
                        .unwrap_or_else(|| panic!("unknown ref {reference}"))
                        .clone(),
                );
            }
            if let Some(name) = map.get("$file").and_then(Value::as_str) {
                return ctx
                    .manager(name)
                    .session_file()
                    .map(|path| Value::String(path_string(path)))
                    .unwrap_or(Value::Null);
            }
            if let Some(name) = map.get("$entries").and_then(Value::as_str) {
                return Value::Array(
                    ctx.manager(name)
                        .session()
                        .entries()
                        .map(|entry| Value::Object(entry.as_map().clone()))
                        .collect(),
                );
            }
            if let Some(name) = map.get("$header").and_then(Value::as_str) {
                return Value::Object(ctx.manager(name).session().header().as_map().clone());
            }
            if let (Some(repeat), Some(count)) = (
                map.get("$repeat").and_then(Value::as_str),
                map.get("count").and_then(Value::as_u64),
            ) {
                return Value::String(repeat.repeat(count as usize));
            }
            Value::Object(
                map.iter()
                    .map(|(key, child)| (key.clone(), resolve(child, ctx)))
                    .collect(),
            )
        }
        _ => value.clone(),
    }
}

pub(crate) fn opt_string(value: Option<&Value>) -> Option<String> {
    value.and_then(Value::as_str).map(str::to_owned)
}

pub(crate) fn required_string(value: &Value, field: &str) -> String {
    value
        .as_str()
        .unwrap_or_else(|| panic!("expected a string for {field}"))
        .to_owned()
}

/// File content: a string, or an array of parts concatenated.
pub(crate) fn content_of(value: &Value, ctx: &Ctx) -> String {
    let resolved = resolve(value, ctx);
    match resolved {
        Value::String(text) => text,
        Value::Array(parts) => parts
            .iter()
            .map(|part| part.as_str().unwrap_or_default().to_owned())
            .collect(),
        _ => panic!("file content must be a string or an array of parts"),
    }
}

pub(crate) fn leaf_selector(step: &Map<String, Value>, ctx: &Ctx) -> LeafSelector<'static> {
    if !step.contains_key("leafId") {
        return LeafSelector::Last;
    }
    match resolve(&step["leafId"], ctx) {
        Value::Null => LeafSelector::Root,
        Value::String(id) => LeafSelector::Id(Box::leak(id.into_boxed_str())),
        other => panic!("leafId must be a string or null, got {other}"),
    }
}

pub(crate) fn entries_arg(value: &Value, ctx: &Ctx) -> Vec<Entry> {
    let resolved = resolve(value, ctx);
    resolved
        .as_array()
        .expect("entries must be an array")
        .iter()
        .filter_map(|entry| entry.as_object().cloned())
        .map(Entry::from_map)
        .collect()
}

// Snapshot: exactly the generator's object shape.

pub(crate) fn messages_json(messages: &[ovo_session::ContextMessage]) -> Value {
    Value::Array(
        messages
            .iter()
            .map(|m| Value::Object(m.as_map().clone()))
            .collect(),
    )
}

pub(crate) fn tree_json(manager: &SessionManager) -> Value {
    let tree = manager.session().tree();
    fn node_json(tree: &ovo_session::SessionTree<'_>, index: usize) -> Value {
        let node = tree.node(index).expect("arena index");
        let mut map = Map::new();
        map.insert(
            "id".to_owned(),
            Value::String(node.entry.id().unwrap_or_default().to_owned()),
        );
        let children: Vec<Value> = node
            .children
            .iter()
            .map(|child| node_json(tree, *child))
            .collect();
        map.insert("children".to_owned(), Value::Array(children));
        if let Some(label) = node.label {
            map.insert("label".to_owned(), Value::String(label.to_owned()));
        }
        if let Some(timestamp) = node.label_timestamp {
            map.insert(
                "labelTimestamp".to_owned(),
                Value::String(timestamp.to_owned()),
            );
        }
        Value::Object(map)
    }
    Value::Array(
        tree.roots()
            .iter()
            .map(|root| node_json(&tree, *root))
            .collect(),
    )
}

pub(crate) fn snapshot(manager: &SessionManager) -> Value {
    let session = manager.session();
    let mut out = Map::new();
    out.insert(
        "sessionId".to_owned(),
        Value::String(session.session_id().to_owned()),
    );
    out.insert("cwd".to_owned(), Value::String(session.cwd().to_owned()));
    out.insert(
        "header".to_owned(),
        Value::Object(session.header().as_map().clone()),
    );
    out.insert(
        "isPersisted".to_owned(),
        Value::Bool(manager.is_persisted()),
    );
    let file_path = manager.session_file().map(path_string);
    out.insert(
        "sessionFile".to_owned(),
        file_path.clone().map(Value::String).unwrap_or(Value::Null),
    );
    let file_text = match &file_path {
        Some(path) if Path::new(path).exists() => {
            Value::String(fs::read_to_string(path).expect("read session file"))
        }
        _ => Value::Null,
    };
    out.insert("file".to_owned(), file_text);
    out.insert(
        "leafId".to_owned(),
        session
            .leaf_id()
            .map(|id| Value::String(id.to_owned()))
            .unwrap_or(Value::Null),
    );
    out.insert("entryCount".to_owned(), json!(session.entry_count()));
    let entries: Vec<Value> = session
        .entries()
        .map(|entry| Value::Object(entry.as_map().clone()))
        .collect();
    out.insert("entries".to_owned(), Value::Array(entries));
    out.insert("tree".to_owned(), tree_json(manager));
    let mut labels = Map::new();
    let mut children = Map::new();
    for entry in session.entries() {
        let Some(id) = entry.id() else { continue };
        if let Some(label) = session.label(id) {
            labels.insert(id.to_owned(), Value::String(label.to_owned()));
        }
        children.insert(
            id.to_owned(),
            Value::Array(
                session
                    .children(id)
                    .iter()
                    .map(|child| Value::String(child.id().unwrap_or_default().to_owned()))
                    .collect(),
            ),
        );
    }
    out.insert("labels".to_owned(), Value::Object(labels));
    out.insert("children".to_owned(), Value::Object(children));
    out.insert(
        "sessionName".to_owned(),
        session
            .session_name()
            .map(Value::String)
            .unwrap_or(Value::Null),
    );
    out.insert(
        "branch".to_owned(),
        Value::Array(
            session
                .branch_path(None)
                .iter()
                .map(|entry| Value::String(entry.id().unwrap_or_default().to_owned()))
                .collect(),
        ),
    );
    out.insert(
        "contextEntries".to_owned(),
        Value::Array(
            session
                .build_context_entries()
                .iter()
                .map(|entry| Value::String(entry.id().unwrap_or_default().to_owned()))
                .collect(),
        ),
    );
    let projection = session.build_session_projection();
    out.insert(
        "projection".to_owned(),
        Value::Array(
            projection
                .entries
                .iter()
                .map(|projected| {
                    let mut map = Map::new();
                    if let Some(id) = projected.source.id() {
                        map.insert("entry".to_owned(), Value::String(id.to_owned()));
                    }
                    map.insert("messages".to_owned(), messages_json(&projected.messages));
                    Value::Object(map)
                })
                .collect(),
        ),
    );
    let context = session.build_session_context();
    let mut context_map = Map::new();
    context_map.insert("messages".to_owned(), messages_json(&context.messages));
    context_map.insert(
        "thinkingLevel".to_owned(),
        Value::String(context.thinking_level.clone()),
    );
    context_map.insert(
        "model".to_owned(),
        match &context.model {
            Some(model) => json!({ "provider": model.provider, "modelId": model.model_id }),
            None => Value::Null,
        },
    );
    out.insert("context".to_owned(), Value::Object(context_map));
    Value::Object(out)
}

pub(crate) fn info_json(info: &ovo_session::SessionInfo) -> Value {
    json!({
        "path": path_string(&info.path),
        "id": info.id,
        "cwd": info.cwd,
        "name": info.name.clone().map_or(Value::Null, Value::String),
        "parentSessionPath": info.parent_session_path.clone().map_or(Value::Null, Value::String),
        "created": info.created.map_or(Value::Null, |ms| json!(ms)),
        "modified": info.modified,
        "messageCount": info.message_count,
        "firstMessage": info.first_message,
        "allMessagesText": info.all_messages_text,
    })
}

pub(crate) struct Track {
    progress: Vec<(usize, usize, bool)>,
    last_partial: Option<Vec<String>>,
}

impl Track {
    pub(crate) fn new() -> Self {
        Self {
            progress: Vec::new(),
            last_partial: None,
        }
    }

    pub(crate) fn callback(
        &mut self,
    ) -> impl FnMut(ovo_session::ListProgress<'_>) -> ControlFlow<()> + '_ {
        |progress| {
            self.progress
                .push((progress.loaded, progress.total, progress.partial.is_some()));
            if let Some(partial) = progress.partial {
                if progress.loaded == progress.total {
                    self.last_partial =
                        Some(partial.iter().map(|info| path_string(&info.path)).collect());
                }
            }
            ControlFlow::Continue(())
        }
    }

    pub(crate) fn finish(&self, sessions: &[ovo_session::SessionInfo], all: bool) -> Value {
        let progress: Vec<Value> = self
            .progress
            .iter()
            .map(|(loaded, total, partial)| {
                // listAll publishes partials by candidate index, which is
                // completion-order dependent: the generator records the flag
                // as `loaded == total` there.
                let flag = if all { loaded == total } else { *partial };
                json!({ "loaded": loaded, "total": total, "partial": flag })
            })
            .collect();
        json!({
            "sessions": sessions.iter().map(info_json).collect::<Vec<Value>>(),
            "progress": progress,
            "finalPartial": self.last_partial.clone().map_or(Value::Null, |paths| json!(paths)),
        })
    }
}

pub(crate) fn decode<T: serde::de::DeserializeOwned>(value: &Value, what: &str) -> T {
    let text = ovo_ai::json::to_string(value).expect("serialize");
    ovo_ai::json::from_str(&text).unwrap_or_else(|error| panic!("decode {what}: {error}"))
}

pub(crate) fn usage_opt(value: Option<&Value>) -> Option<Usage> {
    value.filter(|v| !v.is_null()).map(|v| decode(v, "usage"))
}

pub(crate) fn run_step(step: &Map<String, Value>, ctx: &mut Ctx) -> Outcome {
    let resolved = resolve(&Value::Object(step.clone()), ctx);
    let a = resolved.as_object().expect("step object");
    let op = step.get("op").and_then(Value::as_str).expect("op");
    let on_name = step
        .get("on")
        .and_then(Value::as_str)
        .unwrap_or("s")
        .to_owned();
    let keep = |ctx: &mut Ctx, id: String| -> Value {
        if let Some(reference) = step.get("ref").and_then(Value::as_str) {
            ctx.refs.insert(reference.to_owned(), id.clone());
        }
        Value::String(id)
    };
    let session_dir = opt_string(a.get("sessionDir")).map(PathBuf::from);
    match op {
        "inMemory" => {
            let cwd = required_string(a.get("cwd").expect("cwd"), "cwd");
            let options = new_session_options(a.get("options"));
            let result = match a.get("entries") {
                Some(entries) if !entries.is_null() => {
                    let records = entries.as_array().expect("entries array").clone();
                    Session::from_records(&cwd, options, records, ctx.sources.clone())
                }
                _ => Session::new(&cwd, options, ctx.sources.clone()).map_err(Into::into),
            };
            match result {
                Ok(session) => {
                    let name = required_string(a.get("as").expect("as"), "as");
                    ctx.managers
                        .insert(name, SessionManager::in_memory(session));
                    Ok(Value::Null)
                }
                Err(load) => {
                    let unsupported_version =
                        matches!(load, ovo_session::LoadError::UnsupportedVersion { .. });
                    let mut error = err(&load, false);
                    error.unsupported_version = unsupported_version;
                    Err(error)
                }
            }
        }
        "create" => {
            let cwd = required_string(a.get("cwd").expect("cwd"), "cwd");
            let mut options = create_options(a.get("options"));
            options.session_dir = session_dir.clone();
            match ctx.store.create(&cwd, options) {
                Ok(manager) => {
                    let name = required_string(a.get("as").expect("as"), "as");
                    ctx.managers.insert(name, manager);
                    Ok(Value::Null)
                }
                Err(error) => Err(err(&error, false)),
            }
        }
        "open" => {
            let path = required_string(a.get("path").expect("path"), "path");
            let mut options = OpenOptions::default();
            options.session_dir = session_dir;
            options.cwd = opt_string(a.get("cwd"))
                .map_or(ovo_session::OpenCwd::Header, ovo_session::OpenCwd::Override);
            match ctx.store.open(Path::new(&path), options) {
                Ok(manager) => {
                    let name = required_string(a.get("as").expect("as"), "as");
                    ctx.managers.insert(name, manager);
                    Ok(Value::Null)
                }
                Err(error) => Err(open_error(&error)),
            }
        }
        "continueRecent" => {
            let cwd = required_string(a.get("cwd").expect("cwd"), "cwd");
            match ctx.store.continue_recent(&cwd, session_dir.as_deref()) {
                Ok(manager) => {
                    let name = required_string(a.get("as").expect("as"), "as");
                    ctx.managers.insert(name, manager);
                    Ok(Value::Null)
                }
                Err(error) => Err(open_error(&error)),
            }
        }
        "forkFrom" => {
            let source = required_string(a.get("source").expect("source"), "source");
            let target = required_string(a.get("targetCwd").expect("targetCwd"), "targetCwd");
            let mut options = ForkOptions::default();
            options.session_dir = session_dir;
            options.id = a
                .get("options")
                .and_then(|o| o.get("id"))
                .and_then(Value::as_str)
                .map(str::to_owned);
            match ctx.store.fork_from(Path::new(&source), &target, options) {
                Ok(manager) => {
                    let name = required_string(a.get("as").expect("as"), "as");
                    ctx.managers.insert(name, manager);
                    Ok(Value::Null)
                }
                Err(error) => Err(fork_error(&error)),
            }
        }
        "findById" => {
            let cwd = required_string(a.get("cwd").expect("cwd"), "cwd");
            let id = required_string(a.get("id").expect("id"), "id");
            Ok(ctx
                .store
                .find_by_id(&cwd, &id, session_dir.as_deref())
                .map(|path| Value::String(path_string(&path)))
                .unwrap_or(Value::Null))
        }
        "list" => {
            let cwd = required_string(a.get("cwd").expect("cwd"), "cwd");
            let mut track = Track::new();
            let result = {
                let mut callback = track.callback();
                ctx.store
                    .list(&cwd, session_dir.as_deref(), Some(&mut callback))
            };
            match result {
                Ok(sessions) => Ok(track.finish(&sessions, false)),
                Err(error) => Err(err(&error, false)),
            }
        }
        "listAll" => {
            let mut track = Track::new();
            let result = {
                let mut callback = track.callback();
                ctx.store
                    .list_all(session_dir.as_deref(), Some(&mut callback))
            };
            match result {
                Ok(sessions) => Ok(track.finish(&sessions, true)),
                Err(error) => Err(err(&error, false)),
            }
        }
        "appendMessage" => {
            let message: ovo_agent::AgentMessage =
                decode(a.get("message").expect("message"), "message");
            append(ctx, &on_name, NewEntry::Message(message)).map(|id| keep(ctx, id))
        }
        "appendThinkingLevelChange" => append(
            ctx,
            &on_name,
            NewEntry::ThinkingLevelChange {
                thinking_level: required_string(
                    a.get("thinkingLevel").expect("thinkingLevel"),
                    "thinkingLevel",
                ),
            },
        )
        .map(|id| keep(ctx, id)),
        "appendModelChange" => append(
            ctx,
            &on_name,
            NewEntry::ModelChange {
                provider: required_string(a.get("provider").expect("provider"), "provider"),
                model_id: required_string(a.get("modelId").expect("modelId"), "modelId"),
            },
        )
        .map(|id| keep(ctx, id)),
        "appendUsage" => append(
            ctx,
            &on_name,
            NewEntry::Usage {
                kind: required_string(a.get("kind").expect("kind"), "kind"),
                provider: required_string(a.get("provider").expect("provider"), "provider"),
                model: required_string(a.get("model").expect("model"), "model"),
                usage: decode(a.get("usage").expect("usage"), "usage"),
                note: opt_string(a.get("note")),
            },
        )
        .map(|id| keep(ctx, id)),
        "appendCompaction" => append(
            ctx,
            &on_name,
            NewEntry::Compaction {
                summary: required_string(a.get("summary").expect("summary"), "summary"),
                first_kept_entry_id: opt_string(a.get("firstKeptEntryId")),
                tokens_before: a
                    .get("tokensBefore")
                    .and_then(Value::as_u64)
                    .expect("tokensBefore"),
                details: a.get("details").cloned(),
                from_hook: a.get("fromHook").and_then(Value::as_bool),
                usage: usage_opt(a.get("usage")),
            },
        )
        .map(|id| keep(ctx, id)),
        "appendCustomEntry" => append(
            ctx,
            &on_name,
            NewEntry::Custom {
                custom_type: required_string(
                    a.get("customType").expect("customType"),
                    "customType",
                ),
                data: a.get("data").cloned(),
            },
        )
        .map(|id| keep(ctx, id)),
        "appendSessionInfo" => append(
            ctx,
            &on_name,
            NewEntry::SessionInfo {
                name: required_string(a.get("name").expect("name"), "name"),
            },
        )
        .map(|id| keep(ctx, id)),
        "appendCustomMessageEntry" => append(
            ctx,
            &on_name,
            NewEntry::CustomMessage {
                custom_type: required_string(
                    a.get("customType").expect("customType"),
                    "customType",
                ),
                content: decode(a.get("content").expect("content"), "content"),
                display: a.get("display").and_then(Value::as_bool).expect("display"),
                details: a.get("details").cloned(),
            },
        )
        .map(|id| keep(ctx, id)),
        "appendContextEdit" => {
            let replacement = match a.get("replacement") {
                None => None,
                Some(Value::Null) => None,
                Some(Value::Object(map)) => match map.get("content") {
                    Some(content) if content.is_string() || content.is_array() => {
                        Some(content.clone())
                    }
                    _ => Some(Value::Null),
                },
                Some(_) => Some(Value::Null),
            };
            append(
                ctx,
                &on_name,
                NewEntry::ContextEdit {
                    target_id: required_string(a.get("targetId").expect("targetId"), "targetId"),
                    replacement,
                },
            )
            .map(|id| keep(ctx, id))
        }
        "appendLabelChange" => append(
            ctx,
            &on_name,
            NewEntry::Label {
                target_id: required_string(a.get("targetId").expect("targetId"), "targetId"),
                label: opt_string(a.get("label")),
            },
        )
        .map(|id| keep(ctx, id)),
        "branch" => {
            let id = required_string(a.get("id").expect("id"), "id");
            match ctx.manager_mut(&on_name).branch(&id) {
                Ok(()) => Ok(Value::Null),
                Err(error) => Err(err(&error, false)),
            }
        }
        "resetLeaf" => {
            ctx.manager_mut(&on_name).reset_leaf();
            Ok(Value::Null)
        }
        "branchWithSummary" => append(
            ctx,
            &on_name,
            NewEntry::BranchSummary {
                branch_from_id: opt_string(a.get("branchFromId")),
                summary: required_string(a.get("summary").expect("summary"), "summary"),
                details: a.get("details").cloned(),
                from_hook: a.get("fromHook").and_then(Value::as_bool),
                usage: usage_opt(a.get("usage")),
            },
        )
        .map(|id| keep(ctx, id)),
        "createBranchedSession" => {
            let leaf = required_string(a.get("leafId").expect("leafId"), "leafId");
            match ctx.manager_mut(&on_name).create_branched_session(&leaf) {
                Ok(path) => Ok(path
                    .map(|p| Value::String(path_string(&p)))
                    .unwrap_or(Value::Null)),
                Err(error) => Err(err(
                    &error,
                    matches!(error, CreateBranchedSessionError::Write { .. }),
                )),
            }
        }
        "newSession" => {
            let options = new_session_options(a.get("options"));
            match ctx.manager_mut(&on_name).new_session(options) {
                Ok(path) => Ok(path
                    .map(|p| Value::String(path_string(&p)))
                    .unwrap_or(Value::Null)),
                Err(error) => Err(err(&error, false)),
            }
        }
        "getSessionDir" => Ok(ctx
            .manager(&on_name)
            .session_dir()
            .map_or(Value::Null, |dir| Value::String(path_string(dir)))),
        "getCustomSessionDir" => Ok(ctx
            .manager(&on_name)
            .custom_session_dir()
            .map_or(Value::Null, |dir| Value::String(path_string(dir)))),
        "usesDefaultSessionDir" => Ok(Value::Bool(
            ctx.manager(&on_name).uses_default_session_dir(),
        )),
        "snapshot" => Ok(snapshot(ctx.manager(&on_name))),
        "identity" => {
            let session = ctx.manager(&on_name).session();
            let id = session.session_id();
            Ok(json!({
                "cwd": session.cwd(),
                "sessionIdLength": id.chars().count(),
                "sessionIdStart": id.chars().take(16).collect::<String>(),
                "entryCount": session.entry_count(),
                "leafId": session.leaf_id().map_or(Value::Null, |l| Value::String(l.to_owned())),
            }))
        }
        "buildSessionContext" => {
            let entries = entries_arg(a.get("entries").expect("entries"), ctx);
            let refs: Vec<&Entry> = entries.iter().collect();
            let context = ovo_session::build_session_context(&refs, leaf_selector(step, ctx));
            let mut map = Map::new();
            map.insert("messages".to_owned(), messages_json(&context.messages));
            map.insert(
                "thinkingLevel".to_owned(),
                Value::String(context.thinking_level.clone()),
            );
            map.insert(
                "model".to_owned(),
                match &context.model {
                    Some(model) => json!({ "provider": model.provider, "modelId": model.model_id }),
                    None => Value::Null,
                },
            );
            Ok(Value::Object(map))
        }
        "buildContextEntries" => {
            let entries = entries_arg(a.get("entries").expect("entries"), ctx);
            let refs: Vec<&Entry> = entries.iter().collect();
            let built = ovo_session::build_context_entries(&refs, leaf_selector(step, ctx));
            Ok(Value::Array(
                built
                    .iter()
                    .map(|entry| Value::String(entry.id().unwrap_or_default().to_owned()))
                    .collect(),
            ))
        }
        "buildSessionProjection" => {
            let entries = entries_arg(a.get("entries").expect("entries"), ctx);
            let refs: Vec<&Entry> = entries.iter().collect();
            let projection = ovo_session::build_session_projection(&refs, leaf_selector(step, ctx));
            let mut map = Map::new();
            map.insert(
                "entries".to_owned(),
                Value::Array(
                    projection
                        .entries
                        .iter()
                        .map(|projected| {
                            let mut item = Map::new();
                            if let Some(id) = projected.source.id() {
                                item.insert("entry".to_owned(), Value::String(id.to_owned()));
                            }
                            item.insert("messages".to_owned(), messages_json(&projected.messages));
                            Value::Object(item)
                        })
                        .collect(),
                ),
            );
            map.insert("messages".to_owned(), messages_json(&projection.messages));
            map.insert(
                "thinkingLevel".to_owned(),
                Value::String(projection.thinking_level.clone()),
            );
            map.insert(
                "model".to_owned(),
                match &projection.model {
                    Some(model) => json!({ "provider": model.provider, "modelId": model.model_id }),
                    None => Value::Null,
                },
            );
            Ok(Value::Object(map))
        }
        "writeFile" => {
            let path = required_string(a.get("path").expect("path"), "path");
            if let Some(parent) = Path::new(&path).parent() {
                fs::create_dir_all(parent).expect("writeFile mkdir");
            }
            let content = content_of(
                step.get("content").unwrap_or(&Value::String(String::new())),
                ctx,
            );
            fs::write(&path, &content).expect("writeFile");
            ctx.written.insert(path, content);
            Ok(Value::Null)
        }
        "appendFile" => {
            let path = required_string(a.get("path").expect("path"), "path");
            use std::io::Write as _;
            let mut file = fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .expect("appendFile open");
            let content = content_of(
                step.get("content").unwrap_or(&Value::String(String::new())),
                ctx,
            );
            file.write_all(content.as_bytes()).expect("appendFile");
            ctx.written.entry(path).or_default().push_str(&content);
            Ok(Value::Null)
        }
        "readFile" => {
            let path = required_string(a.get("path").expect("path"), "path");
            Ok(if Path::new(&path).exists() {
                Value::String(fs::read_to_string(&path).expect("readFile"))
            } else {
                Value::Null
            })
        }
        "exists" => {
            let path = required_string(a.get("path").expect("path"), "path");
            Ok(Value::Bool(Path::new(&path).exists()))
        }
        "mkdir" => {
            let path = required_string(a.get("path").expect("path"), "path");
            fs::create_dir_all(&path).expect("mkdir");
            Ok(Value::Null)
        }
        "rm" => {
            let path = required_string(a.get("path").expect("path"), "path");
            let _ = fs::remove_dir_all(&path);
            let _ = fs::remove_file(&path);
            Ok(Value::Null)
        }
        "symlink" => {
            let target = required_string(a.get("target").expect("target"), "target");
            let path = required_string(a.get("path").expect("path"), "path");
            std::os::unix::fs::symlink(&target, &path).expect("symlink");
            Ok(Value::Null)
        }
        "utimes" => {
            let path = required_string(a.get("path").expect("path"), "path");
            let ms = a.get("ms").and_then(Value::as_i64).expect("ms");
            let time =
                std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_millis(ms as u64);
            let times = std::fs::FileTimes::new()
                .set_accessed(time)
                .set_modified(time);
            fs::set_times(&path, times).expect("utimes");
            Ok(Value::Null)
        }
        "chmod" => {
            let path = required_string(a.get("path").expect("path"), "path");
            let mode = a.get("mode").and_then(Value::as_u64).expect("mode") as u32;
            use std::os::unix::fs::PermissionsExt as _;
            fs::set_permissions(&path, fs::Permissions::from_mode(mode)).expect("chmod");
            Ok(Value::Null)
        }
        other => panic!("unknown op {other}"),
    }
}

pub(crate) fn append(ctx: &mut Ctx, on: &str, entry: NewEntry) -> Result<String, StepError> {
    ctx.manager_mut(on)
        .append(entry)
        .map_err(|error| err(&error, matches!(error, AppendError::Write { .. })))
}

pub(crate) fn open_error(error: &OpenError) -> StepError {
    StepError {
        message: error.to_string(),
        io: matches!(error, OpenError::Read { .. } | OpenError::Write { .. }),
        unsupported_version: matches!(error, OpenError::UnsupportedVersion { .. }),
    }
}

pub(crate) fn fork_error(error: &ForkError) -> StepError {
    StepError {
        message: error.to_string(),
        io: matches!(
            error,
            ForkError::Read { .. }
                | ForkError::Write { .. }
                | ForkError::CreateDir { .. }
                | ForkError::Open(_)
        ),
        unsupported_version: matches!(error, ForkError::UnsupportedVersion { .. }),
    }
}

pub(crate) fn new_session_options(value: Option<&Value>) -> NewSessionOptions {
    let mut options = NewSessionOptions::default();
    if let Some(object) = value {
        if let Some(id) = object.get("id").and_then(Value::as_str) {
            options = options.with_id(id);
        }
        if let Some(parent) = object.get("parentSession").and_then(Value::as_str) {
            options = options.with_parent_session(parent);
        }
    }
    options
}

pub(crate) fn create_options(value: Option<&Value>) -> CreateOptions {
    let mut options = CreateOptions::default();
    if let Some(object) = value {
        if let Some(id) = object.get("id").and_then(Value::as_str) {
            options.id = Some(id.to_owned());
        }
        if let Some(parent) = object.get("parentSession").and_then(Value::as_str) {
            options.parent_session = Some(parent.to_owned());
        }
    }
    options
}

fn replay(case: &Value) {
    let name = case.get("name").and_then(Value::as_str).expect("case name");
    replay_inner(case, name);
}

fn replay_inner(case: &Value, name: &str) {
    let input = case.get("input").and_then(Value::as_object).expect("input");
    let expected_steps = case
        .get("expected")
        .and_then(|e| e.get("steps"))
        .and_then(Value::as_array)
        .expect("expected steps");
    let temp = tempfile::tempdir().expect("tempdir");
    let root = temp.path().canonicalize().expect("canonicalize");
    let root_text = path_string(&root);
    let encoded = encoded_root(&root_text);
    let uuids = input
        .get("uuids")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|u| u.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    let sources = Arc::new(ReplaySources::new(uuids));
    let store = SessionStore::new(root.join("agent"), sources.clone());
    let steps = input.get("steps").and_then(Value::as_array).expect("steps");
    let mut ctx = Ctx {
        root: root.clone(),
        root_text,
        encoded,
        sources: sources.clone(),
        store,
        managers: HashMap::new(),
        refs: HashMap::new(),
        written: HashMap::new(),
    };
    assert_eq!(steps.len(), expected_steps.len(), "{name}: step count");
    for (index, (step, expected)) in steps.iter().zip(expected_steps).enumerate() {
        let step = step.as_object().expect("step object");
        let at = step.get("at").and_then(Value::as_i64).expect("step at");
        sources.now.store(at, Ordering::SeqCst);
        // Fill the uuidv7 queue from the step's recording.
        {
            let mut queue = sources.uuidv7.lock().unwrap();
            queue.clear();
            if let Some(ids) = expected.get("uuidv7").and_then(Value::as_array) {
                for id in ids {
                    queue.push_back(id.as_str().expect("uuidv7 string").to_owned());
                }
            }
        }
        let outcome = run_step(step, &mut ctx);
        let deviation = step.get("deviation").and_then(Value::as_str);
        if let Some(deviation) = deviation {
            let op = step.get("op").and_then(Value::as_str).unwrap_or("?");
            if deviation == "no-migrations" && op == "readFile" {
                // Upstream migrated the file and rewrote it as v3 when the
                // earlier open succeeded; ovo rejects the version, so the
                // bytes on disk must be exactly what the scenario wrote.
                let resolved = resolve(&Value::Object(step.clone()), &ctx);
                let path = required_string(
                    resolved
                        .as_object()
                        .expect("step")
                        .get("path")
                        .expect("path"),
                    "path",
                );
                let content = match &outcome {
                    Ok(Value::String(text)) => text.clone(),
                    other => panic!(
                        "{name} step {index}: no-migrations readFile must succeed, got {other:?}"
                    ),
                };
                let written = ctx.written.get(&path).unwrap_or_else(|| {
                    panic!("{name} step {index}: no writeFile/appendFile recorded for {path}")
                });
                assert_eq!(
                    &content, written,
                    "{name} step {index}: ovo must leave the unsupported-version file untouched"
                );
                sources.uuidv7.lock().unwrap().clear();
                continue;
            }
            let error = match &outcome {
                Err(error) => error,
                Ok(_) => {
                    panic!("{name} step {index}: deviation {deviation} but the step succeeded")
                }
            };
            match deviation {
                "no-migrations" => assert!(
                    error.unsupported_version,
                    "{name} step {index}: expected the unsupported-version error, got: {}",
                    error.message
                ),
                "missing-cwd" => assert!(
                    error.message.contains("has no cwd"),
                    "{name} step {index}: expected the missing-cwd error, got: {}",
                    error.message
                ),
                other => panic!("{name} step {index}: unknown deviation {other}"),
            }
            // A step upstream succeeded at may have consumed a uuidv7 that the
            // documented ovo rejection never mints: drain the recording.
            sources.uuidv7.lock().unwrap().clear();
            continue;
        }
        let expected_object = expected.as_object().expect("expected object");
        match (expected_object.get("ok"), expected_object.get("error")) {
            (Some(expected_ok), None) => {
                let actual = match outcome {
                    Ok(value) => value,
                    Err(error) => panic!(
                        "{name} step {index} ({}): unexpected error: {}",
                        step.get("op").and_then(Value::as_str).unwrap_or("?"),
                        error.message
                    ),
                };
                let expected_ok = substitute(expected_ok, &ctx.root_text, &ctx.encoded);
                if !js_value_eq(&actual, &expected_ok) {
                    panic!(
                        "{name} step {index} ({}): {}",
                        step.get("op").and_then(Value::as_str).unwrap_or("?"),
                        first_diff(&actual, &expected_ok, "result")
                            .unwrap_or_else(|| "diff".to_owned())
                    );
                }
            }
            (None, Some(expected_error)) => {
                let error = match outcome {
                    Err(error) => error,
                    Ok(_) => panic!(
                        "{name} step {index} ({}): expected an error, step succeeded",
                        step.get("op").and_then(Value::as_str).unwrap_or("?")
                    ),
                };
                let expected_text = expected_error
                    .as_str()
                    .expect("error string")
                    .replace("$ENCODED_ROOT", &ctx.encoded)
                    .replace("$ROOT", &ctx.root_text)
                    .replace(" pi session", " ovo session");
                let is_io_recorded = {
                    let bytes = expected_text.as_bytes();
                    bytes.len() > 2
                        && bytes[0] == b'E'
                        && bytes[1].is_ascii_uppercase()
                        && expected_text.contains(": ")
                        && expected_text[..expected_text.find(": ").unwrap()]
                            .bytes()
                            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
                };
                if is_io_recorded {
                    // Node I/O error text: only require an I/O error in Rust.
                    assert!(
                        error.io,
                        "{name} step {index}: expected an I/O error, got: {}",
                        error.message
                    );
                } else {
                    assert_eq!(
                        error.message, expected_text,
                        "{name} step {index}: error text"
                    );
                }
            }
            _ => panic!("{name} step {index}: malformed expected result"),
        }
        assert!(
            sources.uuidv7.lock().unwrap().is_empty(),
            "{name} step {index}: uuidv7 consumed too few times"
        );
    }
}

fn validate_upstream_tests(case: &Value) -> Result<(), String> {
    let tests = case
        .get("input")
        .and_then(|input| input.get("upstreamTests"))
        .and_then(Value::as_array)
        .ok_or_else(|| String::from("missing upstreamTests array"))?;
    for entry in tests {
        if !entry.is_string() {
            return Err(format!("upstreamTests entries are strings: {entry}"));
        }
    }
    Ok(())
}

#[test]
fn manager_vectors() {
    assert!(
        validate_upstream_tests(&json!({"input": {"upstreamTests": [1]}})).is_err(),
        "non-string upstreamTests entry must be rejected"
    );
    let cases = vector_cases("vectors/session/manager.json");
    for case in &cases {
        if let Err(message) = validate_upstream_tests(case) {
            panic!("{message}");
        }
        replay(case);
    }
}

fn check_local_datetime_listing_for_tz(tz: &str) {
    let (winter_expected, summer_expected): (i64, i64) = match tz {
        // 2025-01-15T10:00:00 and 2025-07-15T10:00:00
        "UTC" => (1_736_935_200_000, 1_752_573_600_000),
        "America/New_York" => (1_736_953_200_000, 1_752_588_000_000),
        "Asia/Tokyo" => (1_736_902_800_000, 1_752_541_200_000),
        other => panic!("unexpected TZ {other}"),
    };
    let date_only_expected = 1_736_899_200_000_i64; // 2025-01-15 UTC
    let explicit_utc_expected = 1_736_935_200_000_i64; // 2025-01-15T10:00:00Z

    let temp = tempfile::tempdir().expect("tempdir");
    let root = temp.path().canonicalize().expect("canonicalize");
    let cwd = root.join("project");
    let session_dir = root.join("sessions");
    fs::create_dir_all(&cwd).expect("mkdir cwd");
    fs::create_dir_all(&session_dir).expect("mkdir sessions");
    let cwd_text = path_string(&cwd);

    let mut cases = vec![
        ("winter-local", "2025-01-15T10:00:00", winter_expected),
        ("summer-local", "2025-07-15T10:00:00", summer_expected),
        ("date-only", "2025-01-15", date_only_expected),
        (
            "explicit-utc",
            "2025-01-15T10:00:00Z",
            explicit_utc_expected,
        ),
    ];
    if tz == "America/New_York" {
        // Node resolves 02:30 in the gap to 03:30, later than 03:00.
        cases.extend([
            ("gap", "9999-03-14T02:30:00", 253_377_012_600_000),
            ("after-gap", "9999-03-14T03:00:00", 253_377_010_800_000),
            ("year-local", "2025T00:00:00", 1_735_707_600_000),
            ("month-local", "2025-07T12:00:00", 1_751_385_600_000),
        ]);
    }
    for (id, timestamp, _) in &cases {
        let lines = format!(
            "{}\n{}\n",
            json!({
                "type": "session",
                "version": 3,
                "id": id,
                "timestamp": timestamp,
                "cwd": cwd_text,
            }),
            json!({
                "type": "message",
                "id": "m1",
                "parentId": null,
                "timestamp": timestamp,
                "message": { "role": "user", "content": id },
            }),
        );
        fs::write(session_dir.join(format!("{id}.jsonl")), lines).expect("write session");
    }

    let store = SessionStore::new(root.join("agent"), Arc::new(ReplaySources::new(Vec::new())));
    let listed = store
        .list(&cwd_text, Some(&session_dir), None)
        .expect("list sessions");
    let by_id: HashMap<&str, _> = listed.iter().map(|info| (info.id.as_str(), info)).collect();

    for (id, _, expected) in cases {
        let info = by_id.get(id).expect("listed session");
        assert_eq!(info.created, Some(expected), "TZ={tz} {id} created");
        assert_eq!(info.modified, expected, "TZ={tz} {id} modified");
        let mut options = OpenOptions::default();
        options.session_dir = Some(session_dir.clone());
        let opened = store.open(&info.path, options).expect("open session");
        let entry = opened.session().entries().next().expect("message entry");
        assert_eq!(
            entry.timestamp_ms(),
            Some(expected),
            "TZ={tz} {id} entry timestamp_ms"
        );
    }
}

/// parity: SESSION-JS-DATE
#[test]
fn local_datetime_session_listing() {
    if let Ok(tz) = std::env::var("OVO_TEST_SUBPROCESS_TZ") {
        check_local_datetime_listing_for_tz(&tz);
        return;
    }
    let exe = std::env::current_exe().expect("current_exe");
    for tz in ["UTC", "America/New_York", "Asia/Tokyo"] {
        let output = std::process::Command::new(&exe)
            .args(["--exact", "manager_vectors::local_datetime_session_listing"])
            .env("TZ", tz)
            .env("OVO_TEST_SUBPROCESS_TZ", tz)
            .output()
            .expect("re-exec test subprocess");
        assert!(
            output.status.success(),
            "TZ={tz} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
