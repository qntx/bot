//! Public session traces under event backpressure.

use std::fmt::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use futures::{FutureExt, Stream, StreamExt};
use ovo_ai::types::content::ImageContent;
use ovo_harness::{
    AgentSession, NavigateTreeOptions, PromptOptions, PromptOutcome, PromptRun, SessionEvent,
    StreamingBehavior,
};
use ovo_session::{Sources, SystemSources};
use ovo_testkit::faux::{
    FauxMessageOptions, FauxOptions, FauxResponseStep, FauxTokenSize, faux_assistant_message_with,
    faux_provider, faux_text, faux_tool_call,
};
use ovo_tools::{ExecEvent, ExecExit, ExecRequest, ExecRun, Executor};
use proptest::prelude::*;
use serde_json::Value;
use tokio::sync::{Notify, oneshot};
use tokio_util::sync::CancellationToken;

use super::support::{Workers, bounded, step};
use super::{provider, runtime, support, text_message, waiting_step};

type Events = Box<dyn Stream<Item = SessionEvent> + Send + Unpin>;

fn single_tokens() -> ovo_testkit::faux::FauxProvider {
    faux_provider(FauxOptions {
        token_size: Some(FauxTokenSize {
            min: Some(1),
            max: Some(1),
        }),
        ..FauxOptions::default()
    })
    .expect("provider")
}

fn deltas() -> ovo_testkit::faux::FauxProvider {
    let faux = single_tokens();
    let mut text = String::new();
    for index in 0..257 {
        write!(text, "{index:04}").expect("delta");
    }
    faux.set_responses(vec![text_message(&text)]);
    faux
}

async fn pressure(stop_prompt: bool, release_by_drop: bool) {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = deltas();
    let session = runtime(temp.path(), &faux).await;
    let subscription = session.subscribe();
    let run = support::prompt_run(&session, "long".to_owned(), Vec::new()).await;
    let (mut stopped, mut fast): (Events, Events) = if stop_prompt {
        (Box::new(run), Box::new(subscription))
    } else {
        (Box::new(subscription), Box::new(run))
    };
    let mut seen = Vec::new();
    for _ in 0..256 {
        seen.push(bounded(&session, fast.next()).await.expect("event"));
    }
    for _ in 0..4 {
        step(&session).await;
        assert!(
            fast.next().now_or_never().is_none(),
            "event 257 leaked past unread reader"
        );
    }
    let first = bounded(&session, stopped.next())
        .await
        .expect("release one");
    seen.push(bounded(&session, fast.next()).await.expect("event 257"));
    step(&session).await;
    assert!(
        fast.next().now_or_never().is_none(),
        "one read permits just one event"
    );
    let mut slow = vec![first];
    let mut reader = (!release_by_drop).then_some(stopped);
    for tick in 0..4096 {
        while let Some(Some(event)) = fast.next().now_or_never() {
            seen.push(event);
        }
        if tick % 4 == 0
            && let Some(stream) = &mut reader
            && let Some(Some(event)) = stream.next().now_or_never()
        {
            slow.push(event);
        }
        if matches!(
            seen.last(),
            Some(SessionEvent::AgentSettled { aborted: false })
        ) && (reader.is_none() || slow.len() == seen.len())
        {
            break;
        }
        step(&session).await;
    }
    assert!(
        matches!(
            seen.last(),
            Some(SessionEvent::AgentSettled { aborted: false })
        ),
        "producer failed to settle"
    );
    let mut count = 0;
    for event in &seen {
        if let SessionEvent::MessageUpdate {
            assistant_message_event: ovo_ai::stream::AssistantMessageEvent::TextDelta { delta, .. },
            ..
        } = event
        {
            assert_eq!(*delta, format!("{count:04}"), "delta order");
            count += 1;
        }
    }
    assert_eq!(count, 257, "each single-token delta delivered once");
    if reader.is_some() {
        assert_eq!(slow, seen, "both routes must agree");
    }
    session.close().await;
}

async fn target(session: &AgentSession) -> String {
    session
        .read_session(|manager| {
            manager
                .session()
                .entries()
                .next()
                .expect("history")
                .id()
                .expect("id")
                .to_owned()
        })
        .await
        .expect("target")
}

async fn summary_pressure(navigate: bool) {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let entered = Arc::new(Notify::new());
    faux.set_responses(vec![waiting_step(
        faux_assistant_message_with(vec![faux_text("held")], &FauxMessageOptions::default()),
        entered.clone(),
    )]);
    let workers = Arc::new(Workers::default());
    let session = scripted(
        temp.path(),
        &faux,
        Arc::new(Shell),
        workers.clone(),
        super::sources(),
    )
    .await;
    let mut run: Events = if navigate {
        let target = target(&session).await;
        let mut options = NavigateTreeOptions::default();
        options.summarize = true;
        Box::new(session.navigate_tree(&target, options).await)
    } else {
        Box::new(session.compact(None).await)
    };
    bounded(&session, entered.notified()).await;
    let shell = fill_shell(&session).await;
    for index in 0..257 {
        assert!(
            bounded(&session, session.steer(index.to_string(), Vec::new()))
                .await
                .is_none(),
            "steer expansion failed"
        );
    }
    bounded(&session, session.abort()).await;
    let result = bounded(&session, shell)
        .await
        .expect("shell released by route retirement");
    assert!(
        !result.cancelled,
        "summary cancellation must not abort shell"
    );
    let mut chunks = 0;
    let mut expected = Vec::new();
    while let Some(event) = bounded(&session, run.next()).await {
        if let SessionEvent::BashExecutionUpdate { delta, .. } = &event {
            assert_eq!(*delta, format!("{chunks}\n"), "shell order");
            chunks += 1;
        }
        if let SessionEvent::QueueUpdate {
            steering,
            follow_up,
        } = event
        {
            expected.push(expected.len().to_string());
            assert_eq!(steering, expected, "steer updates must be FIFO");
            assert_eq!(follow_up, Vec::<String>::new(), "unexpected follow-up");
        }
    }
    assert_eq!(
        chunks, 256,
        "only the first 256 chunks preceded summary completion"
    );
    assert_eq!(expected.len(), 257, "missing queue update");
    bounded(&session, workers.join()).await;
    session.close().await;
}

#[test]
fn session_orders() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("runtime");
    let (gaps, long_gaps) = runtime.block_on(async {
        tokio::time::timeout(Duration::from_secs(60), async {
            navigation().await;
            labelled_navigation().await;
        })
        .await
        .expect("navigation orders");
        tokio::time::timeout(Duration::from_secs(60), queue_orders())
            .await
            .expect("queue orders");
        tokio::time::pause();
        overlap(false).await;
        overlap(true).await;
        full_commands(false).await;
        full_commands(true).await;
        pressure(false, false).await;
        pressure(true, false).await;
        pressure(false, true).await;
        summary_pressure(false).await;
        summary_pressure(true).await;
        let gaps = trace(&[], 0, Reader::Fast, 1).await;
        for command in COMMANDS {
            for gap in 0..=gaps {
                trace(&[command], gap, Reader::Fast, 1).await;
            }
            if command != Command::Close {
                for second in COMMANDS {
                    trace(&[command, second], 0, Reader::Stopped, 1).await;
                }
            }
        }
        for gap in [255, 256, 257] {
            trace(&[Command::Abort], gap, Reader::Dropped, 257).await;
        }
        let long_gaps = trace(&[], 0, Reader::Dropped, 257).await;
        (gaps, long_gaps)
    });
    let strategy = (
        proptest::collection::vec(proptest::sample::select(COMMANDS.to_vec()), 3..=12),
        prop_oneof![15 => (0..=gaps).prop_map(|gap| (gap,1)), 1 => (0..=long_gaps).prop_map(|gap| (gap,257))],
        proptest::sample::select(vec![
            Reader::Fast,
            Reader::Slow,
            Reader::Stopped,
            Reader::Dropped,
        ]),
    );
    let mut runner = proptest::test_runner::TestRunner::new(ProptestConfig {
        cases: 64,
        rng_seed: proptest::test_runner::RngSeed::Fixed(338),
        failure_persistence: None,
        ..ProptestConfig::default()
    });
    runner
        .run(&strategy, |(order, (gap, batch), reader)| {
            let reader = if batch == 257 {
                Reader::Dropped
            } else {
                reader
            };
            runtime.block_on(trace(&order, gap, reader, batch));
            Ok(())
        })
        .expect("command order and gap");
}

struct Shell;

impl Executor for Shell {
    fn exec(&self, request: ExecRequest) -> ExecRun {
        futures::stream::iter(0..258)
            .take_while(move |_| futures::future::ready(!request.signal.is_cancelled()))
            .map(|index| ExecEvent::Output(format!("{index}\n").into()))
            .boxed()
    }
}

async fn scripted(
    cwd: &std::path::Path,
    faux: &ovo_testkit::faux::FauxProvider,
    executor: Arc<dyn Executor>,
    workers: Arc<Workers>,
    sources: Arc<dyn Sources>,
) -> AgentSession {
    let store = ovo_session::SessionStore::new(cwd.join("agent"), sources.clone());
    let manager = seeded_manager(&store, cwd);
    let options = scripted_options(cwd, faux, executor, workers, sources);
    AgentSession::new(options, manager).await.expect("runtime")
}

fn seeded_manager(
    store: &ovo_session::SessionStore,
    cwd: &std::path::Path,
) -> ovo_session::SessionManager {
    let mut manager = store
        .create(
            &cwd.to_string_lossy(),
            ovo_session::CreateOptions::default(),
        )
        .expect("session");
    super::seed_history(&mut manager);
    manager
}

fn scripted_options(
    cwd: &std::path::Path,
    faux: &ovo_testkit::faux::FauxProvider,
    executor: Arc<dyn Executor>,
    workers: Arc<dyn ovo_agent::Spawn>,
    sources: Arc<dyn Sources>,
) -> ovo_harness::AgentSessionOptions {
    ovo_harness::AgentSessionOptions::new(
        cwd.to_path_buf(),
        super::models_with(faux),
        ovo_config::SettingsManager::in_memory(
            serde_json::json!({"compaction":{"keepRecentTokens":1}})
                .as_object()
                .expect("settings")
                .clone(),
        ),
        executor,
        workers,
        sources,
        cwd.to_path_buf(),
    )
}

async fn fill_shell(
    session: &AgentSession,
) -> futures::future::BoxFuture<'_, Result<ovo_tools::UserBashResult, ovo_tools::UserBashError>> {
    let chunks = Arc::new(AtomicUsize::new(0));
    let observed = chunks.clone();
    let shell = session.execute_bash_with_callback(
        "output".to_owned(),
        ovo_harness::BashExecutionOptions::default(),
        move |_| {
            observed.fetch_add(1, Ordering::Relaxed);
        },
    );
    let mut shell = Box::pin(shell);
    for _ in 0..4096 {
        assert!(
            shell.as_mut().now_or_never().is_none(),
            "shell passed the full reader"
        );
        if chunks.load(Ordering::Relaxed) >= 257 {
            break;
        }
        step(session).await;
    }
    assert_eq!(
        chunks.load(Ordering::Relaxed),
        257,
        "exactly one pending chunk"
    );
    shell
}

#[tokio::test(start_paused = true)]
async fn shell_output_waits_until_cancelled() {
    for close in [false, true] {
        let temp = tempfile::tempdir().expect("tempdir");
        let session = scripted(
            temp.path(),
            &provider(),
            Arc::new(Shell),
            Arc::new(Workers::default()),
            super::sources(),
        )
        .await;
        let mut unread = session.subscribe();
        let shell = fill_shell(&session).await;
        if close {
            bounded(&session, session.close()).await;
        } else {
            session.abort_bash();
        }
        let result = bounded(&session, shell).await.expect("shell result");
        assert!(result.cancelled, "operation must observe cancellation");
        assert!(!session.is_bash_running(), "shell still active");
        for index in 0..257 {
            assert!(
                matches!(bounded(&session, unread.next()).await, Some(SessionEvent::BashExecutionUpdate {delta,..}) if delta == format!("{index}\n")),
                "missing chunk {index}"
            );
        }
        if !close {
            session.close().await;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compaction_end_is_last_during_shell_output() {
    tokio::time::timeout(Duration::from_secs(10), async {
        for offset in (1..=256).cycle().take(1024) {
            let temp = tempfile::tempdir().expect("tempdir");
            let faux = provider();
            let entered = Arc::new(Notify::new());
            faux.set_responses(vec![waiting_step(
                faux_assistant_message_with(
                    vec![faux_text("held")],
                    &FauxMessageOptions::default(),
                ),
                entered.clone(),
            )]);
            let workers = Arc::new(Workers::default());
            let session = Arc::new(
                scripted(
                    temp.path(),
                    &faux,
                    Arc::new(Shell),
                    workers.clone(),
                    super::sources(),
                )
                .await,
            );
            let mut run = session.compact(None).await;
            entered.notified().await;
            let writer = session.clone();
            let shell = tokio::spawn(async move {
                writer
                    .execute_bash(
                        "output".to_owned(),
                        ovo_harness::BashExecutionOptions::default(),
                    )
                    .await
            });
            assert!(matches!(
                run.next().await,
                Some(SessionEvent::CompactionStart { .. })
            ));
            for _ in 0..offset {
                assert!(matches!(
                    run.next().await,
                    Some(SessionEvent::BashExecutionUpdate { .. })
                ));
            }
            session.abort().await;
            shell.await.expect("shell worker").expect("shell");
            workers.join().await;
            loop {
                match run.next().await.expect("missing compaction_end") {
                    SessionEvent::CompactionEnd { .. } => break,
                    SessionEvent::BashExecutionUpdate { .. } => {}
                    event => panic!("unexpected event {event:?}"),
                }
            }
            assert_eq!(
                run.next().await,
                None,
                "event after compaction_end at offset {offset}"
            );
            session.close().await;
        }
    })
    .await
    .expect("compaction retirement timed out");
}

async fn full_commands(close: bool) {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = deltas();
    let workers = Arc::new(Workers::default());
    let session = scripted(
        temp.path(),
        &faux,
        Arc::new(Shell),
        workers.clone(),
        super::sources(),
    )
    .await;
    let mut unread = session.subscribe();
    let mut run = support::prompt_run(&session, "full".to_owned(), Vec::new()).await;
    let fast: &mut (dyn Stream<Item = SessionEvent> + Send + Unpin) =
        if close { &mut unread } else { &mut run };
    for _ in 0..256 {
        bounded(&session, fast.next()).await.expect("fill reader");
    }
    for _ in 0..4 {
        step(&session).await;
    }
    assert!(fast.next().now_or_never().is_none(), "expected full route");
    assert!(
        bounded(&session, session.steer("first".to_owned(), vec![]))
            .await
            .is_none(),
        "steer"
    );
    assert!(
        bounded(&session, session.follow_up("second".to_owned(), vec![]))
            .await
            .is_none(),
        "follow up"
    );
    let cleared = bounded(&session, session.clear_queue()).await;
    assert_eq!(cleared.steering, ["first"], "steer queue");
    assert_eq!(cleared.follow_up, ["second"], "follow-up queue");
    if close {
        bounded(&session, session.close()).await;
    } else {
        bounded(&session, async {
            tokio::join!(session.abort(), session.abort())
        })
        .await;
    }
    bounded(&session, run.outcome())
        .await
        .expect("aborted outcome");
    bounded(&session, workers.join()).await;
    let mut updates = 0;
    loop {
        match bounded(&session, unread.next())
            .await
            .expect("through settlement")
        {
            SessionEvent::QueueUpdate { .. } => updates += 1,
            SessionEvent::AgentSettled { aborted } => {
                assert!(aborted, "aborted settlement");
                break;
            }
            _ => {}
        }
    }
    assert_eq!(updates, 3, "queue updates on full route");
    if !close {
        session.close().await;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Command {
    Prompt,
    Steer,
    FollowUp,
    Abort,
    Close,
    Compact,
    Navigate,
}

const COMMANDS: [Command; 7] = [
    Command::Prompt,
    Command::Steer,
    Command::FollowUp,
    Command::Abort,
    Command::Close,
    Command::Compact,
    Command::Navigate,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Idle,
    Streaming,
    Compacting,
    Navigating,
    Cancelling,
    Settled,
    Closed,
}

#[derive(Clone, Copy, Debug)]
enum Reader {
    Fast,
    Slow,
    Stopped,
    Dropped,
}

#[derive(Default)]
struct Gate {
    entered: Notify,
    release: CancellationToken,
    starts: AtomicUsize,
    exits: Arc<AtomicUsize>,
}

impl Executor for Gate {
    fn exec(&self, request: ExecRequest) -> ExecRun {
        self.starts.fetch_add(1, Ordering::Relaxed);
        self.entered.notify_one();
        let release = self.release.clone();
        let exits = self.exits.clone();
        futures::stream::once(async move {
            release.cancelled().await;
            exits.fetch_add(1, Ordering::Relaxed);
            ExecEvent::Exit(if request.signal.is_cancelled() {
                Err(ovo_tools::ExecError::Aborted)
            } else {
                Ok(ExecExit::new(Some(0)))
            })
        })
        .boxed()
    }
}

fn tools(turn: usize, count: usize) -> ovo_ai::types::message::AssistantMessage {
    let blocks = (0..count)
        .map(|index| {
            let mut args = serde_json::Map::new();
            args.insert("command".to_owned(), serde_json::json!("echo"));
            faux_tool_call("bash", args, Some(&format!("{turn}-{index}")))
        })
        .collect();
    faux_assistant_message_with(
        blocks,
        &FauxMessageOptions {
            stop_reason: Some(ovo_ai::types::content::StopReason::ToolUse),
            ..FauxMessageOptions::default()
        },
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn abort_releases_tool_start_without_execution() {
    tokio::time::timeout(Duration::from_secs(10), async {
        for offset in 0..16 {
            let temp = tempfile::tempdir().expect("tempdir");
            let faux = single_tokens();
            let mut reply = tools(1, 1);
            reply
                .content
                .insert(0, faux_text(&"text".repeat(256 + offset)));
            faux.set_responses(vec![
                FauxResponseStep::Message(Box::new(reply)),
                text_message("done"),
            ]);
            let gate = Arc::new(Gate::default());
            gate.release.cancel();
            let workers = Arc::new(Workers::default());
            let session = Arc::new(
                scripted(
                    temp.path(),
                    &faux,
                    gate.clone(),
                    workers.clone(),
                    super::sources(),
                )
                .await,
            );
            let mut stopped = session.subscribe();
            let mut run = support::prompt_run(&session, "x".repeat(1024 * 1024), vec![]).await;
            // Keep the subscriber exactly full through the assistant's last event.
            for _ in 0..256 {
                run.next().await.expect("fill reader");
            }
            loop {
                stopped.next().await.expect("release one");
                if matches!(
                    run.next().await.expect("reply"),
                    SessionEvent::MessageEnd {
                        message: ovo_agent::AgentMessage::Assistant(_)
                    }
                ) {
                    break;
                }
            }
            session.read_session(|_| ()).await.expect("writer fence");
            // A concurrent transcript snapshot contends with abort for the agent lock.
            let reader = session.clone();
            let started = Arc::new(Notify::new());
            let ready = started.clone();
            let snapshot = tokio::spawn(async move {
                ready.notify_one();
                drop(reader.messages());
            });
            started.notified().await;
            session.abort().await;
            snapshot.await.expect("snapshot");
            assert!(matches!(
                run.next().await,
                Some(SessionEvent::ToolExecutionStart { .. })
            ));
            run.outcome().await.expect("aborted outcome");
            workers.join().await;
            assert_eq!(
                gate.starts.load(Ordering::Relaxed),
                0,
                "executor started at offset {offset}"
            );
            session.close().await;
        }
    })
    .await
    .expect("abort timed out");
}

struct Model<'a> {
    session: &'a AgentSession,
    gate: &'a Gate,
    faux: &'a ovo_testkit::faux::FauxProvider,
    phase: Phase,
    steering: Vec<String>,
    follow_up: Vec<String>,
}

impl<'a> Model<'a> {
    fn new(
        session: &'a AgentSession,
        gate: &'a Gate,
        faux: &'a ovo_testkit::faux::FauxProvider,
        phase: Phase,
    ) -> Self {
        Self {
            session,
            gate,
            faux,
            phase,
            steering: vec![],
            follow_up: vec![],
        }
    }

    fn remember(&mut self, command: Command, index: usize) -> String {
        let input = format!("queued-{index}");
        if command == Command::Steer {
            self.steering.push(input.clone());
        } else {
            self.follow_up.push(input.clone());
        }
        input
    }

    async fn summary(&mut self, command: Command) {
        let session = self.session;
        if command == Command::Navigate
            && matches!(
                self.phase,
                Phase::Streaming | Phase::Compacting | Phase::Navigating
            )
        {
            let run = bounded(
                session,
                session.navigate_tree("", NavigateTreeOptions::default()),
            )
            .await;
            let error = bounded(session, run.outcome())
                .await
                .expect_err("navigation must be rejected");
            assert!(
                matches!(
                    (self.phase, error),
                    (Phase::Streaming, ovo_harness::NavigateTreeError::Streaming)
                        | (
                            Phase::Compacting | Phase::Navigating,
                            ovo_harness::NavigateTreeError::Busy
                        )
                ),
                "wrong navigation rejection"
            );
            return;
        }
        let entered = Arc::new(Notify::new());
        self.faux.set_responses(vec![waiting_step(
            faux_assistant_message_with(vec![faux_text("summary")], &FauxMessageOptions::default()),
            entered.clone(),
        )]);
        if command == Command::Compact {
            self.gate.release.cancel();
            drop(bounded(session, session.compact(None)).await);
            self.phase = Phase::Compacting;
        } else {
            let target = target(session).await;
            let mut options = NavigateTreeOptions::default();
            options.summarize = true;
            drop(bounded(session, session.navigate_tree(&target, options)).await);
            self.phase = Phase::Navigating;
        }
        bounded(session, entered.notified()).await;
    }

    async fn command(&mut self, command: Command, index: usize) {
        let session = self.session;
        match command {
            Command::Prompt => {
                if matches!(self.phase, Phase::Idle | Phase::Settled) {
                    self.faux
                        .set_responses((0..16).map(|_| text_message("again")).collect());
                }
                let result = bounded(
                    session,
                    Box::pin(support::prompt_started(session, "again".to_owned(), vec![])),
                )
                .await;
                match self.phase {
                    Phase::Streaming => assert!(
                        matches!(result, Err(ovo_harness::PromptError::AlreadyRunning)),
                        "expected AlreadyRunning"
                    ),
                    Phase::Navigating | Phase::Compacting => assert!(
                        matches!(result, Err(ovo_harness::PromptError::Compacting)),
                        "expected Compacting"
                    ),
                    _ => {
                        bounded(session, result.expect("prompt").outcome())
                            .await
                            .expect("prompt outcome");
                        self.phase = Phase::Settled;
                    }
                }
            }
            Command::Steer | Command::FollowUp => {
                let input = self.remember(command, index);
                bounded(session, direct(session, command, input, vec![])).await;
            }
            Command::Abort | Command::Close => {
                let starts = self.gate.starts.load(Ordering::Relaxed);
                self.phase = Phase::Cancelling;
                self.gate.release.cancel();
                if command == Command::Abort {
                    bounded(session, session.abort()).await;
                    self.phase = Phase::Settled;
                } else {
                    bounded(session, session.close()).await;
                    self.phase = Phase::Closed;
                }
                assert_eq!(
                    self.gate.starts.load(Ordering::Relaxed),
                    starts,
                    "late executor start after {command:?}"
                );
            }
            Command::Compact | Command::Navigate => self.summary(command).await,
        }
    }
}

async fn trace(order: &[Command], gap: usize, reader: Reader, batch: usize) -> usize {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = faux_provider(FauxOptions {
        token_size: Some(FauxTokenSize {
            min: Some(128),
            max: Some(128),
        }),
        ..FauxOptions::default()
    })
    .expect("provider");
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(tools(1, 1))),
        FauxResponseStep::Message(Box::new(tools(2, batch))),
    ]);
    faux.append_responses((0..16).map(|_| text_message("done")).collect());
    let gate = Arc::new(Gate::default());
    let workers = Arc::new(Workers::default());
    let session = scripted(
        temp.path(),
        &faux,
        gate.clone(),
        workers.clone(),
        super::sources(),
    )
    .await;
    let mut model = Model::new(&session, &gate, &faux, Phase::Idle);
    let mut post_run = Some(workers.hold_after(1));
    let mut sub = Some(session.subscribe());
    let mut run = support::prompt_run(&session, "start".to_owned(), vec![]).await;
    bounded(&session, gate.entered.notified()).await;
    model.phase = Phase::Streaming;
    while let Some(Some(_)) = run.next().now_or_never() {}
    if matches!(reader, Reader::Dropped) {
        drop(sub.take());
    }
    if gap > 0 {
        gate.release.cancel();
    }
    let mut observed = 0;
    while observed < gap {
        let Some(event) = bounded(&session, run.next()).await else {
            break;
        };
        if matches!(event, SessionEvent::AgentEnd { .. }) {
            post_run.take().expect("first end").release();
            bounded(&session, workers.join()).await;
            model.phase = Phase::Settled;
        }
        observed += 1;
        if let Some(events) = &mut sub {
            match reader {
                Reader::Fast => while let Some(Some(_)) = events.next().now_or_never() {},
                Reader::Slow => {
                    for _ in 0..4 {
                        step(&session).await;
                    }
                    bounded(&session, events.next()).await.expect("slow event");
                }
                Reader::Stopped | Reader::Dropped => {}
            }
        }
    }
    if let Some(release) = post_run {
        release.release();
    }
    let check_fifo = model.phase == Phase::Streaming
        && !order
            .iter()
            .any(|cmd| matches!(cmd, Command::Compact | Command::Abort | Command::Close));
    for (index, &command) in order.iter().enumerate() {
        model.command(command, index).await;
        if model.phase == Phase::Closed {
            break;
        }
    }
    gate.release.cancel();
    if matches!(model.phase, Phase::Navigating | Phase::Compacting) {
        bounded(&session, session.abort()).await;
    }
    drop(sub);
    let mut delivered = Vec::new();
    while let Some(event) = bounded(&session, run.next()).await {
        observed += 1;
        if let SessionEvent::MessageStart {
            message: ovo_agent::AgentMessage::User(user),
        } = event
        {
            delivered.push(
                serde_json::to_value(user).expect("user")["content"][0]["text"]
                    .as_str()
                    .expect("text")
                    .to_owned(),
            );
        }
    }
    bounded(&session, run.outcome()).await.expect("outcome");
    bounded(&session, workers.join()).await;
    let starts = gate.starts.load(Ordering::Relaxed);
    assert_eq!(
        gate.exits.load(Ordering::Relaxed),
        starts,
        "worker leak {order:?} at gap {gap}"
    );
    if check_fifo {
        model.steering.extend(model.follow_up);
        assert_eq!(delivered, model.steering, "FIFO {order:?} at gap {gap}");
        assert_eq!(starts, 1 + batch, "executor entries {order:?} at gap {gap}");
    }
    if model.phase != Phase::Closed {
        bounded(&session, session.close()).await;
    }
    observed
}

async fn overlap(hold_reply: bool) {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let gate = Arc::new(Gate::default());
    let workers = Arc::new(Workers::default());
    let session = scripted(
        temp.path(),
        &faux,
        gate.clone(),
        workers.clone(),
        super::sources(),
    )
    .await;
    let entered = Arc::new(Notify::new());
    let reply = CancellationToken::new();
    let ready = entered.clone();
    let release = reply.clone();
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(tools(1, 1))),
        FauxResponseStep::Factory(Box::new(move |_, _, _, _| {
            let release = release.clone();
            let ready = ready.clone();
            Box::pin(async move {
                ready.notify_one();
                release.cancelled().await;
                Ok(tools(2, 1))
            })
        })),
        text_message("done"),
    ]);
    let run = support::prompt_run(&session, "cancel".to_owned(), vec![]).await;
    bounded(&session, gate.entered.notified()).await;
    if hold_reply {
        gate.release.cancel();
        bounded(&session, entered.notified()).await;
    }
    let starts = gate.starts.load(Ordering::Relaxed);
    let first = session.abort();
    let second = session.abort();
    tokio::pin!(first, second);
    assert!(
        first.as_mut().now_or_never().is_none(),
        "first abort returned before cleanup"
    );
    assert!(
        second.as_mut().now_or_never().is_none(),
        "second abort returned before cleanup"
    );
    gate.release.cancel();
    reply.cancel();
    bounded(&session, async { tokio::join!(first, second) }).await;
    bounded(&session, run.outcome())
        .await
        .expect("cancelled outcome");
    bounded(&session, workers.join()).await;
    assert_eq!(
        gate.starts.load(Ordering::Relaxed),
        starts,
        "late executor start after [Abort, Abort], held reply = {hold_reply}"
    );
    assert_eq!(
        gate.exits.load(Ordering::Relaxed),
        starts,
        "worker still active"
    );
    session.close().await;
}

#[derive(Default)]
struct Pause(Mutex<Option<(oneshot::Sender<()>, mpsc::Receiver<()>)>>);

impl Pause {
    fn arm(&self) -> (oneshot::Receiver<()>, mpsc::Sender<()>) {
        let (entered, wait) = oneshot::channel();
        let (release, resume) = mpsc::channel();
        *self.0.lock().expect("pause") = Some((entered, resume));
        (wait, release)
    }

    fn hit(&self) {
        let pause = self.0.lock().expect("pause").take();
        if let Some((entered, resume)) = pause {
            entered.send(()).expect("announce pause");
            resume
                .recv_timeout(Duration::from_secs(5))
                .expect("release pause");
        }
    }
}

#[derive(Default)]
struct TestSources {
    append: Pause,
    enqueue: Pause,
}

impl Sources for TestSources {
    fn now_ms(&self) -> i64 {
        self.enqueue.hit();
        1_700_000_001_000
    }

    fn random_uuid(&self) -> String {
        self.append.hit();
        SystemSources.random_uuid()
    }

    fn uuid_v7(&self) -> String {
        SystemSources.uuid_v7()
    }
}

async fn hold_writer(session: &AgentSession) -> mpsc::Sender<()> {
    let pause = Pause::default();
    let (entered, release) = pause.arm();
    let read = session.read_session(move |_| pause.hit());
    assert!(read.now_or_never().is_none(), "writer must pause");
    entered.await.expect("writer held");
    release
}

async fn check_projection(session: &AgentSession) {
    let messages = session
        .read_session(|manager| {
            manager
                .session()
                .build_session_context()
                .messages
                .iter()
                .map(|m| m.to_agent_message().expect("message"))
                .collect::<Vec<_>>()
        })
        .await
        .expect("projection");
    assert_eq!(session.messages(), messages, "live branch projection");
}

async fn navigation() {
    let scenario = Scenario::new().await;
    let session = &scenario.session;
    let seed = support::entries_from(session, 0).await;
    let assistant = seed[1]["id"].as_str().expect("assistant");
    session
        .navigate_tree(assistant, NavigateTreeOptions::default())
        .await
        .outcome()
        .await
        .expect("select assistant");
    assert_eq!(support::leaf_id(session).await, assistant, "assistant leaf");
    let release = hold_writer(session).await;
    let read = session.navigate_tree(assistant, NavigateTreeOptions::default());
    let abort = session.abort();
    tokio::pin!(read, abort);
    assert!(
        read.as_mut().now_or_never().is_none(),
        "initial read must wait"
    );
    assert!(
        abort.as_mut().now_or_never().is_none(),
        "abort skipped preparation"
    );
    release.send(()).expect("read current leaf");
    let run = read.await;
    abort.await;
    let result = run.outcome().await.expect("no-op navigation");
    assert!(
        result.cancelled && result.aborted,
        "abort during no-op read"
    );
    assert!(result.summary_entry.is_none(), "unexpected summary");
    assert_eq!(support::leaf_id(session).await, assistant, "assistant leaf");
    assert_eq!(
        support::entries_from(session, 0).await,
        seed,
        "no-op history"
    );
    check_projection(session).await;
    scenario.workers.join().await;
    session.close().await;
}

#[derive(Default)]
struct NavigationWorker(Mutex<Option<futures::future::BoxFuture<'static, ()>>>);

impl ovo_agent::Spawn for NavigationWorker {
    fn spawn(&self, task: futures::future::BoxFuture<'static, ()>) {
        assert!(
            self.0.lock().expect("worker").replace(task).is_none(),
            "unexpected second worker"
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Destination {
    Root,
    Branch,
    Summary(History),
    LocalSummary,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum History {
    Normal,
    Idless,
    Repeated,
}

async fn navigation_history(
    store: &ovo_session::SessionStore,
    cwd: &std::path::Path,
    history: History,
) -> (ovo_session::SessionManager, String) {
    let mut manager = seeded_manager(store, cwd);
    manager
        .append(ovo_session::NewEntry::ThinkingLevelChange {
            thinking_level: "off".to_owned(),
        })
        .expect("prior thinking selection");
    let path = manager.session_file().expect("seed file").to_owned();
    drop(manager);
    let mut prefix = tokio::fs::read_to_string(&path).await.expect("seed");
    let tail = match history {
        History::Normal => "",
        History::Idless => "{}\n",
        History::Repeated => &format!("{}\n", prefix.lines().last().expect("thinking entry")),
    };
    if !tail.is_empty() {
        use tokio::io::AsyncWriteExt;
        let mut file = tokio::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .await
            .expect("open seed");
        file.write_all(tail.as_bytes())
            .await
            .expect("append retained history");
        file.flush().await.expect("finish seed before reopening");
        prefix.push_str(tail);
    }
    (
        store
            .open(&path, ovo_session::OpenOptions::default())
            .expect("load seed"),
        prefix,
    )
}

impl NavigationWorker {
    async fn settle(
        &self,
        session: &AgentSession,
        sources: &TestSources,
        summarize: bool,
        cancel_first: bool,
    ) {
        let mut worker = self.0.lock().expect("worker").take().expect("prepared");
        let release = if cancel_first {
            None
        } else if summarize {
            let (entered, release) = sources.append.arm();
            tokio::select! {
                () = &mut worker => panic!("summary append skipped"),
                result = entered => result.expect("summary pending"),
            }
            Some(release)
        } else {
            let release = hold_writer(session).await;
            assert!(
                worker.as_mut().now_or_never().is_none(),
                "pending mutation reply"
            );
            Some(release)
        };
        let abort = session.abort();
        tokio::pin!(abort);
        assert!(
            abort.as_mut().now_or_never().is_none(),
            "abort skipped navigation"
        );
        if let Some(release) = release {
            release.send(()).expect("allow mutation");
        }
        tokio::select! {
            biased;
            () = &mut abort => panic!("abort returned before settlement"),
            () = worker => {}
        }
        abort.await;
    }
}

async fn labelled_navigation() {
    for destination in [
        Destination::Root,
        Destination::Branch,
        Destination::Summary(History::Normal),
        Destination::LocalSummary,
        Destination::Summary(History::Repeated),
        Destination::Summary(History::Idless),
    ] {
        for labelled in [true, false] {
            for cancel_first in [true, false] {
                navigation_order(destination, labelled, cancel_first).await;
            }
        }
    }

    let scenario = Scenario::new().await;
    let session = &scenario.session;
    let path = session.session_file().expect("file");
    let seed = support::entries_from(session, 0).await;
    let user = target(session).await;
    let mut options = NavigateTreeOptions::default();
    options.label = Some("selected".to_owned());
    let (entered, release) = scenario.sources.append.arm();
    let run = session.navigate_tree(&user, options).await;
    entered.await.expect("label pending after reset");
    let abort = session.abort();
    tokio::pin!(abort);
    assert!(
        abort.as_mut().now_or_never().is_none(),
        "abort skipped label"
    );
    tokio::fs::rename(&path, path.with_extension("original"))
        .await
        .expect("retain seed");
    tokio::fs::create_dir(&path).await.expect("block append");
    release.send(()).expect("fail label write");
    abort.await;
    assert!(
        session.messages().is_empty(),
        "reset not projected at settlement"
    );
    assert_eq!(support::leaf_id(session).await, Value::Null, "root reset");
    check_projection(session).await;
    let Err(ovo_harness::NavigateTreeError::Persist(ovo_harness::WriteError::Append(error))) =
        run.outcome().await
    else {
        panic!("expected label persistence error");
    };
    assert_eq!(
        support::entries_from(session, 0).await,
        seed,
        "label rolled back"
    );
    assert!(
        session
            .read_session(move |manager| manager.session().label(&user).is_none())
            .await
            .expect("read label"),
        "failed label visible"
    );
    assert!(
        matches!(session.prompt("next".to_owned(), PromptOptions::default()).await,
            Err(ovo_harness::PromptError::Persist(ovo_harness::WriteError::Append(sticky))) if Arc::ptr_eq(&error, &sticky)
        ),
        "next prompt must see the original label error"
    );
    scenario.workers.join().await;
    session.close().await;
}

async fn navigation_order(destination: Destination, labelled: bool, cancel_first: bool) {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![text_message("selected branch")]);
    let sources = Arc::new(TestSources::default());
    let workers = Arc::new(NavigationWorker::default());
    let store = ovo_session::SessionStore::new(temp.path().join("agent"), sources.clone());
    let history = match destination {
        Destination::Summary(history) => history,
        Destination::Root | Destination::Branch | Destination::LocalSummary => History::Normal,
    };
    let (manager, prefix) = navigation_history(&store, temp.path(), history).await;
    let options = scripted_options(
        temp.path(),
        &faux,
        Arc::new(Shell),
        workers.clone(),
        sources.clone(),
    );
    let session = &AgentSession::new(options, manager).await.expect("runtime");
    let seed = support::entries_from(session, 0).await;
    let original = support::leaf_id(session).await;
    let (index, summarize) = match destination {
        Destination::Root => (0, false),
        Destination::Branch => (1, false),
        Destination::Summary(_) => (1, true),
        // Leaving only a thinking selection bypasses provider cancellation.
        Destination::LocalSummary => (seed.len() - 2, true),
    };
    let target = seed[index]["id"].as_str().expect("target");
    let mut options = NavigateTreeOptions::default();
    options.summarize = summarize;
    options.label = labelled.then(|| "selected".to_owned());
    let run = session.navigate_tree(target, options).await;
    workers
        .settle(session, &sources, summarize, cancel_first)
        .await;
    let result = run
        .outcome()
        .await
        .unwrap_or_else(|error| panic!("{destination:?}: {error:?}"));
    check_projection(session).await;
    assert_eq!(
        (result.cancelled, result.aborted),
        (cancel_first, cancel_first),
        "{destination:?}"
    );
    let history = support::entries_from(session, 0).await;
    assert_eq!(&history[..seed.len()], seed, "seed history");
    let path = session.session_file().expect("path");
    let bytes = tokio::fs::read_to_string(&path).await.expect("journal");
    let suffix = bytes
        .strip_prefix(&prefix)
        .expect("seed bytes preserved")
        .lines()
        .map(|line| ovo_ai::json::from_str::<Value>(line).expect("JSONL entry"))
        .collect::<Vec<_>>();
    assert_eq!(&history[seed.len()..], suffix, "live and persisted suffix");
    let summary = !cancel_first && summarize;
    let label = !cancel_first && labelled;
    assert_eq!(
        suffix.len(),
        usize::from(summary) + usize::from(label),
        "{destination:?} suffix"
    );
    let parent = if summary {
        check_summary(&suffix[0], &seed, target, result, destination);
        suffix[0]["id"].clone()
    } else {
        assert!(result.summary_entry.is_none(), "unexpected summary");
        if cancel_first {
            original
        } else if destination == Destination::Root {
            Value::Null
        } else {
            Value::from(target)
        }
    };
    let leaf = if label {
        let entry = suffix.last().expect("label");
        assert_eq!(entry["type"], "label", "new label");
        assert_eq!(entry["label"], "selected", "requested label");
        assert_eq!(entry.get("parentId"), Some(&parent), "label parent");
        assert_eq!(
            entry["targetId"],
            if summary { parent } else { Value::from(target) },
            "label target"
        );
        entry["id"].clone()
    } else {
        parent
    };
    assert_eq!(support::leaf_id(session).await, leaf, "final leaf");
    session.close().await;
    let reopened = store
        .open(&path, ovo_session::OpenOptions::default())
        .expect("reopen");
    assert!(
        reopened
            .session()
            .entries()
            .map(|entry| Value::Object(entry.as_map().clone()))
            .eq(history),
        "reopened history"
    );
}

fn check_summary(
    entry: &Value,
    seed: &[Value],
    target: &str,
    result: ovo_harness::TreeNavigation,
    destination: Destination,
) {
    let id = entry["id"].as_str().expect("summary id");
    assert!(
        !id.is_empty() && seed.iter().all(|entry| entry["id"] != id),
        "fresh summary id"
    );
    assert_eq!(entry["type"], "branch_summary", "new summary");
    assert_eq!(entry["parentId"], target, "summary parent");
    let text = if destination == Destination::LocalSummary {
        "No content to summarize"
    } else {
        concat!(
            include_str!("../../assets/prompts/branch-summary-preamble.txt"),
            "selected branch"
        )
    };
    assert_eq!(entry["summary"], text, "summary text");
    assert_eq!(
        &Value::Object(result.summary_entry.expect("summary")),
        entry,
        "returned summary"
    );
}

fn recorded_answers(faux: &ovo_testkit::faux::FauxProvider) -> Arc<Mutex<Vec<Value>>> {
    let requests = Arc::default();
    let answer = serde_json::json!(faux_assistant_message_with(
        vec![faux_text("ok")],
        &FauxMessageOptions::default()
    ));
    faux.set_responses(support::request_recorder(
        &vec![answer; 5],
        &requests,
        false,
    ));
    requests
}

#[derive(Clone, Copy, Debug)]
enum Cut {
    BeforePostRun,
    Flush,
    SettledUnread,
    SettledRead,
}

struct Scenario {
    session: Arc<AgentSession>,
    gate: Arc<Gate>,
    workers: Arc<Workers>,
    sources: Arc<TestSources>,
    faux: ovo_testkit::faux::FauxProvider,
    requests: Arc<Mutex<Vec<Value>>>,
    _temp: tempfile::TempDir,
}

impl Scenario {
    async fn new() -> Self {
        let temp = tempfile::tempdir().expect("tempdir");
        let faux = provider();
        let requests = recorded_answers(&faux);
        let gate = Arc::new(Gate::default());
        gate.release.cancel();
        let sources = Arc::new(TestSources::default());
        let workers = Arc::new(Workers::default());
        let session = scripted(
            temp.path(),
            &faux,
            gate.clone(),
            workers.clone(),
            sources.clone(),
        )
        .await;
        Self {
            session: Arc::new(session),
            gate,
            workers,
            sources,
            faux,
            requests,
            _temp: temp,
        }
    }

    async fn held(&self) -> (PromptRun, support::HeldTask) {
        let post_run = self.workers.hold_after(1);
        let run = support::prompt_run(&self.session, "start".to_owned(), vec![]).await;
        self.workers.join_driver().await;
        (run, post_run)
    }

    async fn flush(&self, post_run: support::HeldTask) -> mpsc::Sender<()> {
        self.session
            .execute_bash(
                "shell".to_owned(),
                ovo_harness::BashExecutionOptions::default(),
            )
            .await
            .expect("bash");
        let (entered, release) = self.sources.append.arm();
        post_run.release();
        entered.await.expect("bash append");
        release
    }

    async fn finish(&self, mut run: PromptRun) -> Vec<SessionEvent> {
        let events = super::collect(&mut run).await;
        run.outcome().await.expect("outcome");
        self.workers.join().await;
        assert_settled(&events, false);
        events
    }

    fn inputs(&self) -> Vec<Value> {
        let requests = self.requests.lock().expect("requests");
        requests.last().expect("request")["context"]["messages"]
            .as_array()
            .expect("messages")
            .iter()
            .filter(|m| {
                m["role"] == "user"
                    && m["content"][0]["text"]
                        .as_str()
                        .is_some_and(|text| text.starts_with("queued-"))
            })
            .map(|m| m["content"].clone())
            .collect()
    }

    fn calls(&self) -> usize {
        self.faux.state.lock().expect("faux").call_count
    }
}

fn assert_settled(events: &[SessionEvent], aborted: bool) {
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, SessionEvent::AgentSettled { .. }))
            .count(),
        1,
        "settlement count"
    );
    assert_eq!(
        events.last(),
        Some(&SessionEvent::AgentSettled { aborted }),
        "settlement must end the stream"
    );
}

fn queued_starts(events: &[SessionEvent]) -> Vec<Value> {
    events
        .iter()
        .filter_map(|event| match event {
            SessionEvent::MessageStart {
                message: ovo_agent::AgentMessage::User(user),
            } => {
                let content = serde_json::json!(user.content);
                content[0]["text"]
                    .as_str()
                    .is_some_and(|text| text.starts_with("queued-"))
                    .then_some(content)
            }
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn enqueue_during_settlement_flush() {
    tokio::time::timeout(Duration::from_secs(10), async {
        for command in QUEUES {
            let scenario = Scenario::new().await;
            let session = &scenario.session;
            let (mut run, post_run) = scenario.held().await;
            let release = scenario.flush(post_run).await;
            while !matches!(
                run.next().await.expect("first end"),
                SessionEvent::AgentEnd { .. }
            ) {}
            direct(session, command, "queued-late".to_owned(), vec![]).await;
            release.send(()).expect("resume writer");
            let events = scenario.finish(run).await;
            assert_eq!(
                queued_starts(&events),
                [text_blocks("queued-late")],
                "late message start"
            );
            assert_eq!(
                (scenario.calls(), session.pending_message_count()),
                (2, 0),
                "{command:?}"
            );
            assert_eq!(scenario.inputs(), [text_blocks("queued-late")]);
            assert_eq!(
                support::entries_from(session, 0)
                    .await
                    .iter()
                    .filter(|e| e["message"]["role"] == "bashExecution")
                    .count(),
                1
            );
            session.close().await;
        }
    })
    .await
    .expect("settlement timed out");
}

fn text_blocks(text: &str) -> Value {
    serde_json::json!([{"type":"text","text":text}])
}

const QUEUES: [Command; 2] = [Command::Steer, Command::FollowUp];

async fn direct(session: &AgentSession, command: Command, text: String, images: Vec<ImageContent>) {
    let result = match command {
        Command::Steer => session.steer(text, images).await,
        Command::FollowUp => session.follow_up(text, images).await,
        _ => panic!("queue command"),
    };
    assert!(result.is_none(), "queue expansion");
}

fn streaming(command: Command) -> PromptOptions {
    let mut options = PromptOptions::default();
    options.streaming_behavior = Some(match command {
        Command::Steer => StreamingBehavior::Steer,
        Command::FollowUp => StreamingBehavior::FollowUp,
        _ => panic!("queue command"),
    });
    options
}

async fn queue_orders() {
    for command in QUEUES {
        for clear_first in [true, false] {
            enqueue_and_clear(command, clear_first).await;
        }
    }
    for cut in [
        Cut::BeforePostRun,
        Cut::Flush,
        Cut::SettledUnread,
        Cut::SettledRead,
    ] {
        queue_trace(cut, &[], 0, None).await;
        for first in QUEUES {
            let gaps = queue_trace(cut, &[first], 0, None).await;
            for second in QUEUES {
                for gap in 0..=gaps {
                    queue_trace(cut, &[first, second], gap, None).await;
                }
            }
            if matches!(cut, Cut::BeforePostRun | Cut::Flush) {
                for cancel in [Command::Abort, Command::Close] {
                    queue_trace(cut, &[first], 0, Some(cancel)).await;
                }
            }
        }
    }
}

async fn queue_trace(cut: Cut, order: &[Command], gap: usize, cancel: Option<Command>) -> usize {
    let scenario = Scenario::new().await;
    let session = &scenario.session;
    let mut subscription = session.subscribe();
    let (mut run, post_run) = scenario.held().await;
    let mut events = vec![];
    let mut model = Model::new(session, &scenario.gate, &scenario.faux, Phase::Streaming);
    let release: Box<dyn FnOnce() + Send> = match cut {
        Cut::BeforePostRun => Box::new(move || post_run.release()),
        Cut::Flush => {
            let writer = scenario.flush(post_run).await;
            Box::new(move || writer.send(()).expect("writer"))
        }
        Cut::SettledUnread | Cut::SettledRead => {
            post_run.release();
            scenario.workers.join().await;
            model.phase = Phase::Settled;
            if matches!(cut, Cut::SettledRead) {
                events = super::collect(&mut run).await;
            }
            Box::new(|| {})
        }
    };
    let mut available = 0;
    while let Some(Some(_)) = subscription.next().now_or_never() {
        available += 1;
    }
    if matches!(cut, Cut::SettledRead) {
        available = 0;
    }
    for (index, &command) in order.iter().enumerate() {
        if index == 1 {
            for _ in 0..gap {
                events.push(run.next().await.expect("intervening event"));
            }
        }
        if model.phase == Phase::Streaming && (index == 1 || order.len() == 1) {
            let input = model.remember(command, index);
            assert!(
                matches!(
                    session.prompt(input, streaming(command)).await,
                    Ok(PromptOutcome::Queued {
                        expansion_error: None
                    })
                ),
                "active prompt {command:?} at {cut:?}"
            );
        } else {
            model.command(command, index).await;
        }
        assert_eq!(
            subscription.next().await,
            Some(SessionEvent::QueueUpdate {
                steering: model.steering.clone(),
                follow_up: model.follow_up.clone()
            }),
            "queue snapshot {order:?} at {cut:?}"
        );
        assert!(
            subscription.next().now_or_never().is_none(),
            "extra subscriber event"
        );
        assert_eq!(
            session.pending_message_count(),
            index + 1,
            "pending at {cut:?}"
        );
        assert_eq!(scenario.calls(), 1, "unexpected dispatch at {cut:?}");
        if index == 0 && model.phase == Phase::Streaming {
            available += 1;
        }
    }
    let idle = model.phase == Phase::Settled;
    if let Some(command) = cancel {
        model.phase = Phase::Cancelling;
        let stop = async {
            if command == Command::Close {
                session.close().await;
            } else {
                session.abort().await;
            }
        };
        tokio::pin!(stop);
        assert!(
            stop.as_mut().now_or_never().is_none(),
            "cancellation returned before release"
        );
        release();
        stop.await;
        model.phase = if command == Command::Close {
            Phase::Closed
        } else {
            Phase::Settled
        };
    } else {
        release();
    }
    events.extend(super::collect(&mut run).await);
    run.outcome().await.expect("outcome");
    assert_settled(&events, cancel.is_some());
    let mut calls = 1;
    if idle {
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, SessionEvent::QueueUpdate { .. })),
            "idle enqueue leaked to old stream"
        );
        if let Some(&command) = order.first() {
            let PromptOutcome::Started(mut next) = session
                .prompt("next".to_owned(), streaming(command))
                .await
                .expect("idle prompt")
            else {
                panic!("expected Started")
            };
            calls += usize::from(model.steering.is_empty());
            events = super::collect(&mut next).await;
            next.outcome().await.expect("next");
            assert_settled(&events, false);
        }
    }
    scenario.workers.join().await;
    let mut expected = vec![];
    if cancel.is_none() {
        expected.extend(
            model
                .steering
                .iter()
                .chain(&model.follow_up)
                .map(|text| text_blocks(text)),
        );
        calls += order.len();
        assert_eq!(session.pending_message_count(), 0, "undelivered at {cut:?}");
    }
    assert_eq!(scenario.calls(), calls, "{cut:?} {order:?} gap {gap}");
    assert_eq!(
        scenario.inputs(),
        expected,
        "provider inputs {cut:?} {order:?} gap {gap}"
    );
    assert_eq!(
        queued_starts(&events),
        expected,
        "delivery {cut:?} {order:?} gap {gap}"
    );
    if model.phase != Phase::Closed {
        session.close().await;
    }
    available
}

fn image(data: &str) -> ImageContent {
    ImageContent {
        data: data.to_owned(),
        mime_type: "image/png".to_owned(),
    }
}

fn queued(command: Command, texts: &[&str]) -> ovo_harness::ClearedQueues {
    let mut queues = ovo_harness::ClearedQueues::default();
    let items = if command == Command::Steer {
        &mut queues.steering
    } else {
        &mut queues.follow_up
    };
    items.extend(texts.iter().map(ToString::to_string));
    queues
}

fn snapshot(queues: &ovo_harness::ClearedQueues) -> SessionEvent {
    SessionEvent::QueueUpdate {
        steering: queues.steering.clone(),
        follow_up: queues.follow_up.clone(),
    }
}

const OMITTED: &str =
    "queued-image\n\n[Image omitted: could not be resized below the inline image size limit.]";

async fn enqueue_and_clear(command: Command, clear_first: bool) {
    let scenario = Scenario::new().await;
    let session = &scenario.session;
    let (run, post_run) = scenario.held().await;
    let mut sub = session.subscribe();
    let input = "queued-image";
    let (entered, release) = scenario.sources.enqueue.arm();
    let sender = session.clone();
    let enqueue = tokio::task::spawn_blocking(move || {
        futures::executor::block_on(direct(
            &sender,
            command,
            input.to_owned(),
            vec![image("AQ==")],
        ));
    });
    entered.await.expect("enqueue");
    let first = if clear_first {
        Some(session.clear_queue().await)
    } else {
        None
    };
    release.send(()).expect("resume enqueue");
    enqueue.await.expect("enqueue");
    let cleared = match first {
        Some(cleared) => cleared,
        None => session.clear_queue().await,
    };
    let listed = queued(command, &[input]);
    let empty = snapshot(&ovo_harness::ClearedQueues::default());
    let full = snapshot(&listed);
    let updates = [
        sub.next().await.expect("first"),
        sub.next().await.expect("second"),
    ];
    assert_eq!(
        session.pending_message_count(),
        usize::from(clear_first),
        "pending after clear, clear_first={clear_first}"
    );
    if clear_first {
        assert_eq!(
            cleared,
            ovo_harness::ClearedQueues::default(),
            "clear before enqueue"
        );
        assert_eq!(updates, [empty, full], "clear before enqueue");
    } else {
        assert_eq!(cleared, listed, "cleared after enqueue");
        assert_eq!(updates, [full, empty], "clear after enqueue");
    }
    post_run.release();
    let events = scenario.finish(run).await;
    let expected = if clear_first {
        vec![text_blocks(OMITTED)]
    } else {
        vec![]
    };
    assert_eq!(queued_starts(&events), expected, "delivered after clear");
    assert_eq!(scenario.inputs(), expected, "provider input after clear");
    assert_eq!(session.pending_message_count(), 0, "pending after delivery");
    session.close().await;
}

#[tokio::test]
async fn clear_after_drain_before_message_start() {
    tokio::time::timeout(Duration::from_secs(10), async {
        for command in QUEUES {
            for mode in [ovo_agent::QueueMode::OneAtATime, ovo_agent::QueueMode::All] {
                clear_claimed(command, mode).await;
            }
        }
    })
    .await
    .expect("held continuation");
}

async fn clear_claimed(command: Command, mode: ovo_agent::QueueMode) {
    let scenario = Scenario::new().await;
    let session = &scenario.session;
    let (run, post_run) = scenario.held().await;
    session.set_steering_mode(mode);
    session.set_follow_up_mode(mode);
    let duplicate = "queued-image";
    let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    direct(session, command, duplicate.to_owned(), vec![image("AQ==")]).await;
    direct(session, command, duplicate.to_owned(), vec![image(png)]).await;
    direct(session, command, "queued-last".to_owned(), vec![]).await;
    let mut driver = scenario.workers.hold_after(0);
    post_run.release();
    (&mut driver.entered).await.expect("claimed batch");
    for queue in QUEUES {
        direct(session, queue, "queued-later".to_owned(), vec![]).await;
    }
    let mut sub = session.subscribe();
    let count = if mode == ovo_agent::QueueMode::All {
        3
    } else {
        1
    };
    let batch = [duplicate, duplicate, "queued-last"];
    let pending = queued(command, &batch[..count]);
    let mut removed = queued(command, &batch[count..]);
    removed.steering.push("queued-later".to_owned());
    removed.follow_up.push("queued-later".to_owned());
    assert_eq!(
        session.clear_queue().await,
        removed,
        "clear returned claimed {command:?} {mode:?}"
    );
    assert_eq!(
        session.clear_queue().await,
        ovo_harness::ClearedQueues::default(),
        "second clear"
    );
    assert_eq!(session.steering_mode(), mode, "steering mode");
    assert_eq!(session.follow_up_mode(), mode, "follow-up mode");
    assert_eq!(
        session.steering_messages(),
        pending.steering,
        "claimed steering"
    );
    assert_eq!(
        session.follow_up_messages(),
        pending.follow_up,
        "claimed follow-up"
    );
    assert_eq!(session.pending_message_count(), count, "claimed count");
    for _ in 0..2 {
        assert_eq!(
            sub.next().await,
            Some(snapshot(&pending)),
            "snapshot at clear"
        );
    }
    driver.release();
    let events = scenario.finish(run).await;
    let mut delivered = 0;
    while let Some(Some(event)) = sub.next().now_or_never() {
        if let SessionEvent::QueueUpdate { .. } = event {
            delivered += 1;
            assert_eq!(
                event,
                snapshot(&queued(command, &batch[delivered..count])),
                "snapshot on delivery"
            );
        }
    }
    assert_eq!(delivered, count, "updates for claimed batch");
    let expected = [
        text_blocks(OMITTED),
        serde_json::json!([{"type":"text","text":duplicate},{"type":"image","data":png,"mimeType":"image/png"}]),
        text_blocks("queued-last"),
    ];
    assert_eq!(scenario.calls(), 2, "continuation count");
    assert_eq!(
        queued_starts(&events),
        expected[..count],
        "in-flight image normalization"
    );
    assert_eq!(
        scenario.inputs(),
        expected[..count],
        "claimed provider inputs"
    );
    assert_eq!(
        session.pending_message_count(),
        0,
        "pending after continuation"
    );
    session.close().await;
}

#[tokio::test]
async fn identical_input_occurrences() {
    tokio::time::timeout(Duration::from_secs(10), async {
        let input = "queued-X";
        let claimed = identical_start(input, true).await;
        let prompt = identical_start(input, false).await;
        let steering = snapshot(&queued(Command::Steer, &[input]));
        let empty = snapshot(&ovo_harness::ClearedQueues::default());
        assert_eq!(
            [claimed, prompt],
            [
                (vec![steering], empty.clone(), [1, 0]),
                (vec![], empty, [1, 0])
            ],
            "delivery updates, clear snapshot and pending counts at start and settlement"
        );
    })
    .await
    .expect("identical inputs");
}

async fn identical_start(
    input: &str,
    claimed: bool,
) -> (Vec<SessionEvent>, SessionEvent, [usize; 2]) {
    let scenario = Scenario::new().await;
    let session = &scenario.session;
    let (run, post_run) = scenario.held().await;
    let (run, driver) = if claimed {
        direct(session, Command::FollowUp, input.to_owned(), vec![]).await;
        let mut driver = scenario.workers.hold_after(0);
        post_run.release();
        (&mut driver.entered).await.expect("follow-up claimed");
        direct(session, Command::Steer, input.to_owned(), vec![]).await;
        (run, driver)
    } else {
        post_run.release();
        scenario.finish(run).await;
        direct(session, Command::Steer, input.to_owned(), vec![]).await;
        let driver = scenario.workers.hold_after(0);
        let run = support::prompt_run(session, input.to_owned(), vec![]).await;
        (run, driver)
    };

    // The initial steering poll precedes the provider call. Hold the user
    // message append after MessageStart and before that poll.
    let mut sub = session.subscribe();
    let (entered, release) = scenario.sources.append.arm();
    driver.release();
    entered.await.expect("user append");
    let mut updates = vec![];
    loop {
        match sub.next().await.expect("user start") {
            event @ SessionEvent::QueueUpdate { .. } => updates.push(event),
            SessionEvent::MessageStart {
                message: ovo_agent::AgentMessage::User(_),
            } => break,
            _ => {}
        }
    }
    let at_start = session.pending_message_count();
    assert_eq!(
        session.clear_queue().await,
        queued(Command::Steer, &[input]),
        "only steering is pending"
    );
    assert!(
        matches!(
            sub.next().await,
            Some(SessionEvent::MessageEnd {
                message: ovo_agent::AgentMessage::User(_)
            })
        ),
        "user append must precede clear"
    );
    let cleared = sub.next().await.expect("clear snapshot");
    release.send(()).expect("resume user append");
    let events = scenario.finish(run).await;
    assert_eq!(scenario.calls(), 2, "one call after warm-up");
    assert_eq!(
        scenario.inputs(),
        [text_blocks(input)],
        "one provider input"
    );
    assert_eq!(queued_starts(&events), [text_blocks(input)], "one delivery");
    let at_settlement = session.pending_message_count();
    session.close().await;
    (updates, cleared, [at_start, at_settlement])
}
