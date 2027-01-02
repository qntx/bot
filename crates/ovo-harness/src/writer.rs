//! Serialize session persistence on one blocking writer thread.

use std::any::Any;
use std::sync::Arc;
use std::sync::mpsc as std_mpsc;
use std::thread::JoinHandle;

use futures::channel::oneshot;
use ovo_agent::AgentMessage;
use ovo_session::{AppendError, NewEntry, SessionManager, SessionMessage};
use serde_json::{Map, Value};
use tokio::sync::watch;

/// Why a session write failed.
///
/// `Display` is the model-safe projection: it never names the session file.
/// The path and I/O error stay in the source chain for operator-facing stderr.
#[derive(Clone, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum WriteError {
    /// The writer thread is closed or cannot return the inserted record.
    #[error("session writer is closed")]
    Closed,
    /// Writing the session file failed.
    #[error("session persistence failed")]
    Append(#[source] Arc<AppendError>),
}

impl WriteError {
    /// Operator-facing detail: the model-safe display followed by every
    /// source-chain message, which is where the path and I/O error live.
    #[must_use]
    pub fn operator_detail(&self) -> String {
        let mut detail = self.to_string();
        let mut source = std::error::Error::source(self);
        while let Some(source_error) = source {
            detail.push_str(": ");
            detail.push_str(&source_error.to_string());
            source = source_error.source();
        }
        detail
    }
}

impl From<AppendError> for WriteError {
    fn from(error: AppendError) -> Self {
        Self::Append(Arc::new(error))
    }
}

type EntryFactory = Box<dyn FnOnce(&SessionManager) -> Option<NewEntry> + Send>;

/// Resolve conditional appends against all preceding writes on the active branch.
pub(crate) struct PendingEntry(pub EntryFactory);

impl From<NewEntry> for PendingEntry {
    fn from(entry: NewEntry) -> Self {
        Self(Box::new(move |_| Some(entry)))
    }
}

/// Unconditional writes return the exact record; a conditional selection
/// can be a no-op and only acknowledges completion.
pub(crate) trait AppendEntry: Send + 'static {
    type Receipt: Send;
    fn append_to(self, session: &mut SessionManager) -> Result<Self::Receipt, WriteError>;
}

impl AppendEntry for NewEntry {
    type Receipt = Map<String, Value>;

    fn append_to(self, session: &mut SessionManager) -> Result<Self::Receipt, WriteError> {
        let id = session.append(self)?;
        let entry = session.session().entry(&id).ok_or(WriteError::Closed)?;
        Ok(entry.as_map().clone())
    }
}

impl AppendEntry for PendingEntry {
    type Receipt = ();

    fn append_to(self, session: &mut SessionManager) -> Result<(), WriteError> {
        if let Some(entry) = self.0(session) {
            session.append(entry)?;
        }
        Ok(())
    }
}

type ReadCommand = Box<dyn FnOnce(&SessionManager) -> Box<dyn Any + Send> + Send>;
type MutateCommand =
    Box<dyn FnOnce(&mut SessionManager, &watch::Sender<Option<WriteError>>) + Send>;

/// Commands owned by the writer thread. Entry order is channel order.
enum WriterCommand {
    Read {
        read: ReadCommand,
        reply: oneshot::Sender<Box<dyn Any + Send>>,
    },
    Mutate(MutateCommand),
    Shutdown {
        reply: oneshot::Sender<SessionManager>,
    },
}

type PartialBatchError = (Vec<Map<String, Value>>, WriteError);

/// Snapshot identifying the active branch tip and total entry count.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct WriterSnapshot {
    pub(crate) leaf_id: Option<String>,
    pub(crate) entry_count: usize,
}

/// Outcome of an atomic boundary draft batch commit.
pub(crate) enum BoundaryCommit<E> {
    /// All entries were validated and persisted in order.
    Committed(Vec<Map<String, Value>>),
    /// The writer state changed since the preview snapshot; zero entries written.
    Stale,
    /// Validation failed before any write; zero entries written and writer not poisoned.
    Invalid(E),
    /// Persistence failed mid-batch; `committed` holds the persisted prefix and the writer is poisoned.
    PartialFailure {
        committed: Vec<Map<String, Value>>,
        error: WriteError,
    },
}

/// The asynchronous handle of the blocking writer thread.
pub(crate) struct SessionWriter {
    sender: std_mpsc::Sender<WriterCommand>,
    /// Only the FIFO consumer can publish the first failure, before replying.
    pub(crate) poison: watch::Receiver<Option<WriteError>>,
    join: std::sync::Mutex<Option<JoinHandle<()>>>,
}

impl std::fmt::Debug for SessionWriter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionWriter")
            .finish_non_exhaustive()
    }
}

const fn closed<T>() -> Result<T, WriteError> {
    Err(WriteError::Closed)
}

impl SessionWriter {
    /// Move the manager onto a named blocking writer thread.
    ///
    /// # Errors
    /// Returns the thread-spawn I/O error.
    pub(crate) fn spawn(session: SessionManager) -> std::io::Result<Self> {
        let (sender, receiver) = std_mpsc::channel::<WriterCommand>();
        let (publish, poison) = watch::channel(None);
        let join = std::thread::Builder::new()
            .name("ovo-session-writer".to_owned())
            .spawn(move || writer_thread(session, &receiver, &publish))?;
        Ok(Self {
            sender,
            poison,
            join: std::sync::Mutex::new(Some(join)),
        })
    }

    /// Enqueue immediately. Resolve the receipt before processing any later command.
    pub(crate) fn append<E: AppendEntry>(
        &self,
        entry: E,
    ) -> impl Future<Output = Result<E::Receipt, WriteError>> {
        self.mutate(move |session| entry.append_to(session))
    }

    pub(crate) fn persist_error(&self) -> Option<WriteError> {
        self.poison.borrow().clone()
    }

    /// Once a write fails, reject later mutations without touching the manager.
    pub(crate) fn mutate<R: Send + 'static>(
        &self,
        mutate: impl FnOnce(&mut SessionManager) -> Result<R, WriteError> + Send + 'static,
    ) -> impl Future<Output = Result<R, WriteError>> {
        let (reply, response) = oneshot::channel();
        let command = WriterCommand::Mutate(Box::new(move |session, poison| {
            let prior = poison.borrow().clone();
            if let Some(error) = prior {
                respond(reply, Err(error));
                return;
            }
            let result = mutate(session);
            if let Err(error) = &result {
                poison.send_replace(Some(error.clone()));
            }
            respond(reply, result);
        }));
        let sent = self.sender.send(command).map_err(|_| WriteError::Closed);
        async move {
            sent?;
            response.await.unwrap_or_else(|_| closed())
        }
    }

    /// Atomically check `expected`, validate all boundary entries without
    /// writing to disk, and append them in sequence.
    fn apply_boundary_entries(
        session: &mut SessionManager,
        entries: Vec<NewEntry>,
        poison: &watch::Sender<Option<WriteError>>,
    ) -> Result<Vec<Map<String, Value>>, PartialBatchError> {
        let mut committed = Vec::with_capacity(entries.len());
        for entry in entries {
            let id = match session.append(entry) {
                Ok(id) => id,
                Err(append_err) => {
                    let error = WriteError::from(append_err);
                    poison.send_replace(Some(error.clone()));
                    return Err((committed, error));
                }
            };
            if let Some(record) = session.session().entry(&id) {
                committed.push(record.as_map().clone());
            }
        }
        Ok(committed)
    }

    pub(crate) fn commit_boundary_batch<E: Send + 'static>(
        &self,
        expected: WriterSnapshot,
        build: impl FnOnce(&SessionManager) -> Result<Vec<NewEntry>, E> + Send + 'static,
    ) -> impl Future<Output = Result<BoundaryCommit<E>, WriteError>> {
        let (reply, response) = oneshot::channel();
        let command = WriterCommand::Mutate(Box::new(move |session, poison| {
            let prior = poison.borrow().clone();
            if let Some(prior) = prior {
                respond(reply, Err(prior));
                return;
            }
            let current = WriterSnapshot {
                leaf_id: session.session().leaf_id().map(str::to_owned),
                entry_count: session.session().entry_count(),
            };
            if current != expected {
                respond(reply, Ok(BoundaryCommit::Stale));
                return;
            }
            let entries = match build(session) {
                Ok(entries) => entries,
                Err(error) => {
                    respond(reply, Ok(BoundaryCommit::Invalid(error)));
                    return;
                }
            };
            let outcome = match Self::apply_boundary_entries(session, entries, poison) {
                Ok(committed) => BoundaryCommit::Committed(committed),
                Err((committed, error)) => BoundaryCommit::PartialFailure { committed, error },
            };
            respond(reply, Ok(outcome));
        }));
        let sent = self.sender.send(command).map_err(|_| WriteError::Closed);
        async move {
            sent?;
            response.await.unwrap_or_else(|_| closed())
        }
    }

    /// Read the session manager on the writer thread.
    pub(crate) async fn read<R>(
        &self,
        read: impl FnOnce(&SessionManager) -> R + Send + 'static,
    ) -> Option<R>
    where
        R: Send + 'static,
    {
        let (reply, response) = oneshot::channel();
        self.sender
            .send(WriterCommand::Read {
                read: Box::new(move |session| Box::new(read(session))),
                reply,
            })
            .ok()?;
        response
            .await
            .ok()?
            .downcast::<R>()
            .ok()
            .map(|boxed| *boxed)
    }

    /// Read branch entries, oldest to newest.
    pub(crate) async fn branch_entries(&self) -> Option<Vec<Map<String, Value>>> {
        self.read(|session| {
            session
                .session()
                .branch_path(None)
                .iter()
                .map(|entry| entry.as_map().clone())
                .collect()
        })
        .await
    }

    /// Read the projected messages as typed agent messages; malformed unknown
    /// objects cannot form a valid print context and are omitted.
    pub(crate) async fn projection_messages(&self) -> Option<Vec<AgentMessage>> {
        self.read(|session| {
            session
                .session()
                .build_session_context()
                .messages
                .iter()
                .filter_map(|message| message.to_agent_message().ok())
                .collect::<Vec<_>>()
        })
        .await
    }

    /// Drain the writer and join its thread, handing back the session
    /// manager the thread owned (`None` when the thread was already gone).
    pub(crate) async fn close(&self) -> Option<SessionManager> {
        let (reply, response) = oneshot::channel();
        let sent = self.sender.send(WriterCommand::Shutdown { reply }).is_ok();
        let manager = if sent { response.await.ok() } else { None };
        self.join_thread();
        manager
    }

    /// Join a thread that has already exited after `close`.
    fn join_thread(&self) {
        let join = self
            .join
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(join) = join {
            #[expect(
                clippy::let_underscore_must_use,
                reason = "the writer thread is already exiting; a join error has no recovery path"
            )]
            let _ = join.join();
        }
    }
}

impl Drop for SessionWriter {
    fn drop(&mut self) {
        let (reply, _response) = oneshot::channel();
        #[expect(
            clippy::let_underscore_must_use,
            reason = "the channel may already be closed on shutdown; the drop must not block"
        )]
        let _ = self.sender.send(WriterCommand::Shutdown { reply });
        // Drop must not block an executor: detach the thread here. Explicit
        // close() is the blocking/joining flush path.
    }
}

fn respond<T>(reply: oneshot::Sender<T>, value: T) {
    #[expect(
        clippy::let_underscore_must_use,
        reason = "the waiting caller may have been dropped; the writer must keep serving later commands"
    )]
    let _ = reply.send(value);
}

fn writer_thread(
    mut session: SessionManager,
    receiver: &std_mpsc::Receiver<WriterCommand>,
    poison: &watch::Sender<Option<WriteError>>,
) {
    while let Ok(command) = receiver.recv() {
        match command {
            WriterCommand::Mutate(mutate) => mutate(&mut session, poison),
            WriterCommand::Read { read, reply } => {
                respond(reply, read(&session));
            }
            WriterCommand::Shutdown { reply } => {
                respond(reply, session);
                return;
            }
        }
    }
}

fn as_custom_entry(message: &AgentMessage) -> Option<NewEntry> {
    let Some(Ok(SessionMessage::Custom(custom))) = SessionMessage::from_agent_message(message)
    else {
        return None;
    };
    Some(NewEntry::CustomMessage {
        custom_type: custom.custom_type,
        content: custom.content,
        display: custom.display,
        details: custom.details,
    })
}

/// Message entries are appended exactly once; custom roles become pi's
/// `custom_message` entries rather than typed-message entries.
#[must_use]
pub(crate) fn message_entry(message: &AgentMessage) -> NewEntry {
    as_custom_entry(message).unwrap_or_else(|| NewEntry::Message(message.clone()))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use ovo_session::{CreateOptions, SessionStore, SystemSources};

    use super::*;

    fn repeated_session(store: &SessionStore, root: &std::path::Path) -> SessionManager {
        let path = root.join("repeated.jsonl");
        let row = r#"{"type":"session_info","id":"same","parentId":null,"name":"old"}"#;
        let header = serde_json::json!({"type":"session", "version":3, "id":"test", "cwd":root, "timestamp":"2026-01-01T00:00:00Z"});
        std::fs::write(&path, format!("{header}\n{row}\n{row}\n")).expect("seed history");
        store
            .open(&path, ovo_session::OpenOptions::default())
            .expect("reopen")
    }

    #[tokio::test]
    async fn dropped_reply_still_precedes_shutdown() {
        let temp = tempfile::tempdir().expect("tempdir");
        let store = SessionStore::new(temp.path().join("agent"), Arc::new(SystemSources));
        let writer = SessionWriter::spawn(repeated_session(&store, temp.path())).expect("writer");
        drop(writer.append(NewEntry::Label {
            target_id: "missing".into(),
            label: Some("label".into()),
        }));
        let selection = writer.mutate(|session| {
            session.reset_leaf();
            Ok(())
        });
        let next = writer.append(NewEntry::SessionInfo {
            name: "later".into(),
        });
        let manager = writer.close().await.expect("session");
        assert_eq!(manager.session().leaf_id(), Some("same"));
        let first = writer
            .persist_error()
            .expect("lost first failure on shutdown");
        for error in [
            selection.await.expect_err("mutation"),
            next.await.expect_err("append"),
        ] {
            assert!(
                matches!((&first, error), (WriteError::Append(source), WriteError::Append(other)) if Arc::ptr_eq(source, &other))
            );
        }
    }

    #[tokio::test]
    async fn append_receipt_is_the_new_record() {
        let temp = tempfile::tempdir().expect("tempdir");
        let store = SessionStore::new(temp.path().join("agent"), Arc::new(SystemSources));
        let writer = SessionWriter::spawn(repeated_session(&store, temp.path())).expect("writer");
        let receipt = writer
            .append(NewEntry::SessionInfo { name: "new".into() })
            .await
            .expect("append");
        let manager = writer.close().await.expect("session");
        let last = manager.session().entries().last().expect("new row");
        assert_eq!(&receipt, last.as_map());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn writer_preserves_append_order_and_closes() {
        let temp = tempfile::tempdir().expect("tempdir");
        let sources: Arc<dyn ovo_session::Sources> = Arc::new(SystemSources);
        let store = SessionStore::new(temp.path().join("agent"), sources);
        let session = store
            .create(&temp.path().to_string_lossy(), CreateOptions::default())
            .expect("session");
        let writer = SessionWriter::spawn(session).expect("writer");
        for (provider, model_id) in [("one", "first"), ("two", "second")] {
            writer
                .append(NewEntry::ModelChange {
                    provider: provider.to_owned(),
                    model_id: model_id.to_owned(),
                })
                .await
                .expect("append");
        }
        let entries = writer.branch_entries().await.expect("entries");
        let models = entries
            .iter()
            .filter_map(|entry| entry.get("modelId").and_then(Value::as_str))
            .collect::<Vec<_>>();
        assert_eq!(models, vec!["first", "second"]);
        writer.close().await;
        assert!(
            writer
                .append(NewEntry::ModelChange {
                    provider: "three".to_owned(),
                    model_id: "third".to_owned(),
                })
                .await
                .is_err()
        );
    }

    #[test]
    fn write_error_io_display_omits_path_detail_names_it() {
        let path = PathBuf::from("/tmp/ovo/secret/session.jsonl");
        let error = WriteError::Append(Arc::new(AppendError::Write {
            path: path.clone(),
            source: std::io::Error::from(std::io::ErrorKind::PermissionDenied),
        }));
        let display = error.to_string();
        assert!(
            !display.contains(path.to_str().expect("path")),
            "Display must not name the path: {display}"
        );
        assert_eq!(display, "session persistence failed");

        let mut chain = vec![display];
        let mut source = std::error::Error::source(&error);
        while let Some(source_error) = source {
            chain.push(source_error.to_string());
            source = source_error.source();
        }
        let chain = chain.join(": ");
        assert!(
            chain.contains(path.to_str().expect("path")),
            "source chain must name the path: {chain}"
        );
        assert!(
            chain.contains("permission denied"),
            "source chain must name the kind: {chain}"
        );
    }

    mod properties {
        #![expect(clippy::indexing_slicing, reason = "property tests use fixed inputs")]
        use std::sync::Arc;
        use std::sync::atomic::{AtomicI64, Ordering};

        use proptest::prelude::*;

        use super::super::*;

        /// Deterministic clock and id sources; each instance reproduces the
        /// same sequence, so two independent sessions persist identical bytes.
        #[derive(Debug)]
        struct PropSources {
            counter: AtomicI64,
        }

        impl PropSources {
            fn start() -> Arc<Self> {
                Arc::new(Self {
                    counter: AtomicI64::new(0),
                })
            }
        }

        impl ovo_session::Sources for PropSources {
            fn now_ms(&self) -> i64 {
                1_000 + self.counter.fetch_add(1, Ordering::Relaxed)
            }

            fn random_uuid(&self) -> String {
                format!(
                    "00000000-0000-4000-8000-{:012}",
                    self.counter.fetch_add(1, Ordering::Relaxed)
                )
            }

            fn uuid_v7(&self) -> String {
                format!(
                    "00000000-0000-7000-8000-{:012}",
                    self.counter.fetch_add(1, Ordering::Relaxed)
                )
            }
        }

        fn writer_in(root: &Path, sources: Arc<PropSources>) -> (SessionWriter, PathBuf) {
            std::fs::create_dir_all(root.join("agent")).expect("agent dir");
            let store = ovo_session::SessionStore::new(root.join("agent"), sources);
            let session = store
                .create(
                    &root.join("work").to_string_lossy(),
                    ovo_session::CreateOptions::default(),
                )
                .expect("session");
            (
                SessionWriter::spawn(session).expect("writer"),
                root.join("agent"),
            )
        }

        fn only_session_file(agent: &Path) -> PathBuf {
            let mut found = Vec::new();
            let mut stack = vec![agent.to_path_buf()];
            while let Some(dir) = stack.pop() {
                collect_session_files(&dir, &mut stack, &mut found);
            }
            assert_eq!(found.len(), 1, "exactly one session file");
            found.pop().expect("one file")
        }

        fn collect_session_entry(
            path: PathBuf,
            stack: &mut Vec<PathBuf>,
            found: &mut Vec<PathBuf>,
        ) {
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "jsonl") {
                found.push(path);
            }
        }

        fn collect_session_files(dir: &Path, stack: &mut Vec<PathBuf>, found: &mut Vec<PathBuf>) {
            let Ok(read) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in read.flatten() {
                collect_session_entry(entry.path(), stack, found);
            }
        }

        use std::path::{Path, PathBuf};

        // Entries must carry user messages: the manager does not write the
        // file until the session holds a user or assistant message.
        fn user_message(task: usize, seq: usize) -> NewEntry {
            NewEntry::Message(AgentMessage::User(ovo_ai::types::message::UserMessage {
                content: ovo_ai::types::content::TextOrBlocksWithImages::Text(format!(
                    "t{task}s{seq}"
                )),
                timestamp: 0,
            }))
        }

        #[test]
        fn missing_file_poison_is_sticky() {
            use std::fs;

            use futures::executor::block_on;

            let temp = tempfile::tempdir().expect("tempdir");
            let (writer, agent) = writer_in(temp.path(), PropSources::start());
            block_on(writer.append(user_message(0, 1))).expect("flush");
            let path = only_session_file(&agent);
            let before = fs::read(&path).expect("session");
            let moved = temp.path().join("moved");
            fs::rename(&path, &moved).expect("move");
            let first = block_on(writer.append(user_message(0, 2))).expect_err("missing file");
            assert!(
                matches!(&first, WriteError::Append(error) if matches!(error.as_ref(), AppendError::Write { source, .. } if source.kind() == std::io::ErrorKind::NotFound))
            );
            assert!(!path.exists());
            fs::rename(&moved, &path).expect("restore");
            let next = block_on(writer.append(user_message(0, 3))).expect_err("poisoned");
            assert_eq!(next.operator_detail(), first.operator_detail());
            let manager = block_on(writer.close()).expect("manager");
            assert_eq!(manager.session().entry_count(), 1);
            assert_eq!(fs::read(path).expect("session"), before);
        }

        fn message_tag(line: &Value) -> Option<(usize, usize)> {
            if line["type"].as_str() != Some("message")
                || line["message"]["role"].as_str() != Some("user")
            {
                return None;
            }
            let text = line["message"]["content"].as_str()?;
            let rest = text.strip_prefix('t')?;
            let (task, seq) = rest.split_once('s')?;
            Some((task.parse().ok()?, seq.parse().ok()?))
        }

        proptest! {
            #![proptest_config(ProptestConfig::with_cases(32))]

            /// Concurrent appends: every task's entries appear in the file in
            /// that task's issue order, and the file order is exactly the
            /// writer's acknowledgement order (entry ids are assigned by the
            /// writer in write order, so the ack carries the file position).
            #[test]
            fn concurrent_appends_preserve_per_task_order(
                tasks in prop::collection::vec(1..5usize, 2..4),
                repeated in any::<bool>(),
            ) {
                let runtime = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                    .expect("runtime");
                runtime.block_on(async {
                    let temp = tempfile::tempdir().expect("tempdir");
                    std::fs::create_dir_all(temp.path().join("work")).expect("work");
                    let (writer, agent) = if repeated {
                        let store = ovo_session::SessionStore::new(temp.path().join("agent"), PropSources::start());
                        let session = super::repeated_session(&store, temp.path());
                        (SessionWriter::spawn(session).expect("writer"), temp.path().to_owned())
                    } else {
                        writer_in(temp.path(), PropSources::start())
                    };
                    let writer = Arc::new(writer);
                    let mut handles = Vec::new();
                    for (task, count) in tasks.iter().enumerate() {
                        let writer = Arc::clone(&writer);
                        let count = *count;
                        handles.push(tokio::spawn(async move {
                            let mut acked = Vec::new();
                            for seq in 0..count {
                                let receipt = writer
                                    .append(user_message(task, seq))
                                    .await
                                    .expect("append");
                                acked.push(Value::Object(receipt));
                            }
                            acked
                        }));
                    }
                    let mut per_task = Vec::new();
                    for handle in handles {
                        per_task.push(handle.await.expect("join"));
                    }
                    writer.close().await;

                    let file = only_session_file(&agent);
                    let lines: Vec<Value> = std::fs::read_to_string(&file)
                        .expect("file")
                        .lines()
                        .filter(|line| !line.is_empty())
                        .map(|line| serde_json::from_str(line).expect("line json"))
                        .collect();
                    let mut ids = Vec::new();
                    let mut next = vec![0; tasks.len()];
                    for line in lines.iter().filter(|line| line["type"] == "message") {
                        let (task, seq) = message_tag(line).expect("task and sequence");
                        prop_assert_eq!(next[task], seq);
                        prop_assert_eq!(&per_task[task][seq], line);
                        ids.push(line["id"].as_str().expect("id"));
                        next[task] += 1;
                    }
                    prop_assert_eq!(next, tasks);
                    prop_assert!(ids.is_sorted_by(|a, b| a < b), "ids must be unique and in writer order");
                    Ok(())
                })?;
            }

            /// A sequential append stream equals the in-memory reference
            /// model byte for byte.
            #[test]
            fn sequential_appends_equal_reference_model(
                counts in prop::collection::vec(0..3usize, 0..6)
            ) {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("runtime");
                runtime.block_on(async {
                    let entries: Vec<NewEntry> = counts
                        .iter()
                        .enumerate()
                        .flat_map(|(task, count)| {
                            (0..*count).map(move |seq| user_message(task, seq))
                        })
                        .collect();
                    // The manager writes the file only once the session holds
                    // a user or assistant message.
                    prop_assume!(!entries.is_empty());
                    let temp = tempfile::tempdir().expect("tempdir");
                    std::fs::create_dir_all(temp.path().join("work")).expect("work");
                    let cwd = temp.path().join("work").to_string_lossy().into_owned();

                    let (writer, agent) = writer_in(temp.path(), PropSources::start());
                    for entry in &entries {
                        writer
                            .append(clone_entry(entry))
                            .await
                            .expect("append");
                    }
                    writer.close().await;
                    let actual = std::fs::read_to_string(only_session_file(&agent)).expect("file");

                    let mut reference = ovo_session::Session::new(
                        &cwd,
                        ovo_session::NewSessionOptions::default(),
                        PropSources::start(),
                    )
                    .expect("reference session");
                    for entry in entries {
                        reference.append(entry).expect("reference append");
                    }
                    let expected = reference.to_jsonl().expect("reference jsonl");
                    prop_assert_eq!(actual, expected);
                    Ok(())
                })?;
            }
        }

        fn clone_entry(entry: &NewEntry) -> NewEntry {
            match entry {
                NewEntry::Message(message) => NewEntry::Message(message.clone()),
                _ => unreachable!("property tests generate messages only"),
            }
        }
    }
}
