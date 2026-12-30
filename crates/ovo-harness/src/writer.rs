//! Serialize session persistence on one blocking writer thread.

use std::any::Any;
use std::sync::Arc;
use std::sync::mpsc as std_mpsc;
use std::thread::JoinHandle;

use futures::channel::oneshot;
use ovo_agent::AgentMessage;
use ovo_session::{AppendError, NewEntry, SessionManager, SessionMessage};
use serde_json::{Map, Value};

/// Why a session write failed.
///
/// `Display` is the model-safe projection: it never names the session file.
/// The path and I/O error stay in the source chain for operator-facing stderr.
#[derive(Clone, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum WriteError {
    /// The writer thread is gone: closed, or stopped after a failed write.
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

type ReadCommand = Box<dyn FnOnce(&SessionManager) -> Box<dyn Any + Send> + Send>;
type MutateCommand = Box<dyn FnOnce(&mut SessionManager) -> Box<dyn Any + Send> + Send>;

/// Commands owned by the writer thread. Entry order is channel order.
enum WriterCommand {
    Append {
        entry: PendingEntry,
        reply: oneshot::Sender<Result<Vec<Map<String, Value>>, WriteError>>,
    },
    Read {
        read: ReadCommand,
        reply: oneshot::Sender<Box<dyn Any + Send>>,
    },
    Mutate {
        mutate: MutateCommand,
        reply: oneshot::Sender<Box<dyn Any + Send>>,
    },
    Shutdown {
        reply: oneshot::Sender<SessionManager>,
    },
}

/// The asynchronous handle of the blocking writer thread.
pub(crate) struct SessionWriter {
    sender: std_mpsc::Sender<WriterCommand>,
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
        let join = std::thread::Builder::new()
            .name("ovo-session-writer".to_owned())
            .spawn(move || writer_thread(session, &receiver))?;
        Ok(Self {
            sender,
            join: std::sync::Mutex::new(Some(join)),
        })
    }

    /// Enqueue immediately and return the pending filesystem write result.
    pub(crate) fn append(
        &self,
        entry: impl Into<PendingEntry>,
    ) -> impl Future<Output = Result<Vec<Map<String, Value>>, WriteError>> {
        let (reply, response) = oneshot::channel();
        let sent = self
            .sender
            .send(WriterCommand::Append {
                entry: entry.into(),
                reply,
            })
            .map_err(|_| WriteError::Closed);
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

    /// Enqueue a mutation immediately and return its pending reply.
    pub(crate) fn mutate<R>(
        &self,
        mutate: impl FnOnce(&mut SessionManager) -> R + Send + 'static,
    ) -> impl Future<Output = Option<R>>
    where
        R: Send + 'static,
    {
        let (reply, response) = oneshot::channel();
        let sent = self
            .sender
            .send(WriterCommand::Mutate {
                mutate: Box::new(move |session| Box::new(mutate(session))),
                reply,
            })
            .ok();
        async move {
            sent?;
            response
                .await
                .ok()?
                .downcast::<R>()
                .ok()
                .map(|boxed| *boxed)
        }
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

fn writer_thread(mut session: SessionManager, receiver: &std_mpsc::Receiver<WriterCommand>) {
    let mut poisoned: Option<WriteError> = None;
    while let Ok(command) = receiver.recv() {
        match command {
            WriterCommand::Append { entry, reply } => {
                let result = append_entry(&mut session, &mut poisoned, entry);
                respond(reply, result);
            }
            WriterCommand::Read { read, reply } => {
                respond(reply, read(&session));
            }
            WriterCommand::Mutate { mutate, reply } => {
                respond(reply, mutate(&mut session));
            }
            WriterCommand::Shutdown { reply } => {
                respond(reply, session);
                return;
            }
        }
    }
}

/// Append one entry, returning the appended maps. Once an append fails the
/// writer is poisoned and every subsequent append returns the stored error
/// without touching the session.
fn append_entry(
    session: &mut SessionManager,
    poisoned: &mut Option<WriteError>,
    PendingEntry(resolve): PendingEntry,
) -> Result<Vec<Map<String, Value>>, WriteError> {
    let result = poisoned.as_ref().map_or_else(
        || {
            let Some(entry) = resolve(session) else {
                return Ok(Vec::new());
            };
            let before = session.session().entry_count();
            session.append(entry).map_err(WriteError::from).map(|_| {
                session
                    .session()
                    .entries()
                    .skip(before)
                    .map(|scanned| scanned.as_map().clone())
                    .collect()
            })
        },
        |error| Err(error.clone()),
    );
    if let Err(error) = &result {
        *poisoned = Some(error.clone());
    }
    result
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
        use proptest::test_runner::TestCaseError;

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
                tasks in prop::collection::vec(1..5usize, 2..4)
            ) {
                let runtime = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                    .expect("runtime");
                runtime.block_on(async {
                    let temp = tempfile::tempdir().expect("tempdir");
                    std::fs::create_dir_all(temp.path().join("work")).expect("work");
                    let (writer, agent) = writer_in(temp.path(), PropSources::start());
                    let writer = Arc::new(writer);
                    let mut handles = Vec::new();
                    for (task, count) in tasks.iter().enumerate() {
                        let writer = Arc::clone(&writer);
                        let count = *count;
                        handles.push(tokio::spawn(async move {
                            let mut acked = Vec::new();
                            for seq in 0..count {
                                let entries = writer
                                    .append(user_message(task, seq))
                                    .await
                                    .expect("append");
                                prop_assert_eq!(entries.len(), 1, "one entry per append");
                                acked.push(entries[0]["id"].as_str().expect("id").to_owned());
                            }
                            Result::<Vec<String>, TestCaseError>::Ok(acked)
                        }));
                    }
                    let mut per_task = Vec::new();
                    for handle in handles {
                        per_task.push(handle.await.expect("join")?);
                    }
                    writer.close().await;

                    let file = only_session_file(&agent);
                    let lines: Vec<Value> = std::fs::read_to_string(&file)
                        .expect("file")
                        .lines()
                        .filter(|line| !line.is_empty())
                        .map(|line| serde_json::from_str(line).expect("line json"))
                        .collect();
                    let positions: std::collections::HashMap<String, usize> = lines
                        .iter()
                        .enumerate()
                        .filter_map(|(position, line)| {
                            line["id"].as_str().map(|id| (id.to_owned(), position))
                        })
                        .collect();
                    // Every acked id is persisted exactly once.
                    let total: usize = tasks.iter().sum();
                    let acked_count: usize = per_task.iter().map(Vec::len).sum();
                    prop_assert_eq!(acked_count, total);
                    for acked in per_task.iter().flatten() {
                        prop_assert!(
                            positions.contains_key(acked),
                            "acked id {acked} missing from the file"
                        );
                    }
                    // The file's user-message order is the writer's
                    // acknowledgement order: sorted by id (assigned by the
                    // writer in write order) it reproduces the file exactly.
                    let message_entries: Vec<(usize, &str)> = lines
                        .iter()
                        .enumerate()
                        .filter(|(_, line)| message_tag(line).is_some())
                        .map(|(position, line)| {
                            (position, line["id"].as_str().expect("id"))
                        })
                        .collect();
                    let mut by_id = message_entries.clone();
                    by_id.sort_by_key(|(_, id)| (*id).to_owned());
                    prop_assert_eq!(
                        message_entries.iter().map(|(_, id)| *id).collect::<Vec<_>>(),
                        by_id.iter().map(|(_, id)| *id).collect::<Vec<_>>(),
                        "file order is the writer's acknowledgement order"
                    );
                    // Per-task issue order is a subsequence of the file order.
                    let file_tags: Vec<(usize, usize)> =
                        lines.iter().filter_map(message_tag).collect();
                    for (task, acked) in per_task.iter().enumerate() {
                        let seqs: Vec<usize> = file_tags
                            .iter()
                            .filter(|(t, _)| *t == task)
                            .map(|(_, seq)| *seq)
                            .collect();
                        let expected: Vec<usize> = (0..acked.len()).collect();
                        prop_assert_eq!(seqs, expected, "task entries missing or out of order");
                    }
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
