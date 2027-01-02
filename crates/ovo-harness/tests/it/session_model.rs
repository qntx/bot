//! Public session traces under event backpressure.

use std::fmt::Write;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use futures::future::BoxFuture;
use futures::{FutureExt, Stream, StreamExt};
use ovo_ai::auth::{
    AuthError, Credential, CredentialInfo, CredentialMutation, CredentialStore,
    InMemoryCredentialStore,
};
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

async fn summary_pressure(navigate: bool, drain_first: bool) {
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
        super::models_with(&faux),
        Arc::new(Shell),
        workers.clone(),
        super::sources(),
    )
    .await;
    let run: Events = if navigate {
        let target = target(&session).await;
        let mut options = NavigateTreeOptions::default();
        options.summarize = true;
        Box::new(session.navigate_tree(&target, options).await)
    } else {
        Box::new(session.compact(None).await)
    };
    bounded(&session, entered.notified()).await;
    let mut shell = fill_shell(&session).await;
    // A cooperative yield can precede the actual wait for route capacity.
    assert!(
        tokio::task::unconstrained(shell.as_mut())
            .now_or_never()
            .is_none(),
        "shell finished before route capacity waited"
    );
    for index in 0..257 {
        assert!(
            matches!(
                bounded(
                    &session,
                    session.steer(
                        index.to_string(),
                        Vec::new(),
                        ovo_harness::InputSource::Interactive
                    )
                )
                .await,
                Ok(ovo_harness::QueueOutcome::Queued {
                    expansion_error: None
                })
            ),
            "steer expansion failed"
        );
    }
    bounded(&session, session.abort()).await;
    let resume = async {
        let result = bounded(&session, shell)
            .await
            .expect("shell released by route retirement");
        assert!(
            !result.cancelled,
            "summary cancellation must not abort shell"
        );
    };
    if drain_first {
        drain_summary(&session, run).await;
        resume.await;
    } else {
        resume.await;
        drain_summary(&session, run).await;
    }
    bounded(&session, workers.join()).await;
    session.close().await;
}

async fn drain_summary(session: &AgentSession, mut run: Events) {
    let mut chunks = 0;
    let mut expected = Vec::new();
    while let Some(event) = bounded(session, run.next()).await {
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
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn summary_retry_under_pressure() {
    for navigate in [false, true] {
        let temp = tempfile::tempdir().expect("tempdir");
        let faux = provider();
        let entered = Arc::new(Notify::new());
        let release = CancellationToken::new();
        let ready = Arc::clone(&entered);
        let resume = release.clone();
        faux.set_responses(vec![
            FauxResponseStep::Factory(Box::new(move |_context, _options, _state, _model| {
                let ready = Arc::clone(&ready);
                let resume = resume.clone();
                Box::pin(async move {
                    ready.notify_one();
                    resume.cancelled().await;
                    Ok(faux_assistant_message_with(
                        Vec::new(),
                        &FauxMessageOptions {
                            stop_reason: Some(ovo_ai::types::content::StopReason::Error),
                            error_message: Some("529 overloaded_error: Overloaded".to_owned()),
                            ..FauxMessageOptions::default()
                        },
                    ))
                })
            })),
            text_message("unexpected retry"),
        ]);
        let workers = Arc::new(Workers::default());
        let session = scripted(
            temp.path(),
            super::models_with(&faux),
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
        let mut shell = fill_shell(&session).await;
        assert!(
            tokio::task::unconstrained(shell.as_mut())
                .now_or_never()
                .is_none(),
            "navigate={navigate}: shell finished before route capacity waited"
        );
        let mut observer = session.subscribe();
        release.cancel();
        let scheduled = bounded(&session, observer.next()).await;
        assert!(
            matches!(
                scheduled,
                Some(SessionEvent::SummarizationRetryScheduled { attempt: 1, .. })
            ),
            "navigate={navigate}: expected retry scheduled, got {scheduled:?}"
        );
        assert!(
            tokio::task::unconstrained(shell.as_mut())
                .now_or_never()
                .is_none(),
            "navigate={navigate}: route must remain full at Scheduled"
        );
        bounded(&session, session.abort()).await;
        let result = bounded(&session, shell)
            .await
            .expect("shell released by route retirement");
        assert!(
            !result.cancelled,
            "navigate={navigate}: summary cancellation must not abort shell"
        );
        let mut chunks = 0;
        let mut non_bash = Vec::new();
        while let Some(event) = bounded(&session, run.next()).await {
            if matches!(event, SessionEvent::BashExecutionUpdate { .. }) {
                chunks += 1;
            } else {
                non_bash.push(event);
            }
        }
        assert_eq!(
            chunks, 256,
            "navigate={navigate}: shell chunks before retirement"
        );
        assert!(
            !non_bash
                .iter()
                .any(|event| matches!(event, SessionEvent::SummarizationRetryAttemptStart { .. })),
            "navigate={navigate}: retry attempt must not start after cancel: {non_bash:?}"
        );
        if navigate {
            assert!(
                matches!(
                    non_bash.as_slice(),
                    [
                        SessionEvent::SummarizationRetryScheduled { attempt: 1, .. },
                        SessionEvent::SummarizationRetryFinished,
                    ]
                ),
                "navigate=true: unexpected events: {non_bash:?}"
            );
        } else {
            assert!(
                matches!(
                    non_bash.as_slice(),
                    [
                        SessionEvent::CompactionStart {
                            reason: ovo_harness::agent_session::events::CompactionReason::Manual,
                        },
                        SessionEvent::SummarizationRetryScheduled { attempt: 1, .. },
                        SessionEvent::SummarizationRetryFinished,
                        SessionEvent::CompactionEnd {
                            reason: ovo_harness::agent_session::events::CompactionReason::Manual,
                            result: None,
                            aborted: true,
                            will_retry: false,
                            error_message: None,
                        },
                    ]
                ),
                "navigate=false: unexpected events: {non_bash:?}"
            );
        }
        assert_eq!(
            faux.state.lock().expect("state").call_count,
            1,
            "navigate={navigate}: zero retry calls after cancelling at Scheduled"
        );
        drop(observer);
        bounded(&session, workers.join()).await;
        session.close().await;
    }
}

struct PollGate {
    paused: std::sync::atomic::AtomicBool,
    wakers: Mutex<Vec<Waker>>,
}

impl PollGate {
    fn new() -> Self {
        Self {
            paused: std::sync::atomic::AtomicBool::new(false),
            wakers: Mutex::new(Vec::new()),
        }
    }

    fn pause(&self) {
        self.paused.store(true, Ordering::SeqCst);
    }

    fn release(&self) {
        self.paused.store(false, Ordering::SeqCst);
        let wakers = std::mem::take(&mut *self.wakers.lock().expect("wakers"));
        for waker in wakers {
            waker.wake();
        }
    }
}

struct GatedFuture {
    inner: BoxFuture<'static, ()>,
    gate: Arc<PollGate>,
}

impl Future for GatedFuture {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if self.gate.paused.load(Ordering::SeqCst) {
            self.gate
                .wakers
                .lock()
                .expect("wakers")
                .push(cx.waker().clone());
            if self.gate.paused.load(Ordering::SeqCst) {
                return Poll::Pending;
            }
        }
        self.inner.as_mut().poll(cx)
    }
}

#[derive(Default)]
struct GatedWorkers {
    tasks: Mutex<Vec<tokio::task::JoinHandle<()>>>,
    next_gate: Mutex<Option<(usize, Arc<PollGate>)>>,
}

impl GatedWorkers {
    fn gate_next(&self) -> Arc<PollGate> {
        let index = self.tasks.lock().expect("tasks").len();
        let gate = Arc::new(PollGate::new());
        *self.next_gate.lock().expect("next_gate") = Some((index, Arc::clone(&gate)));
        gate
    }

    async fn join(&self) {
        let handles = std::mem::take(&mut *self.tasks.lock().expect("tasks"));
        for task in handles {
            task.await.expect("worker");
        }
        assert!(
            self.tasks.lock().expect("tasks").is_empty(),
            "outstanding workers"
        );
    }
}

impl ovo_agent::Spawn for GatedWorkers {
    fn spawn(&self, task: BoxFuture<'static, ()>) {
        let mut tasks = self.tasks.lock().expect("tasks");
        let gate = self
            .next_gate
            .lock()
            .expect("next_gate")
            .take_if(|(index, _)| *index == tasks.len())
            .map(|(_, gate)| gate);
        let handle = match gate {
            Some(gate) => tokio::spawn(GatedFuture { inner: task, gate }),
            None => tokio::spawn(task),
        };
        tasks.push(handle);
    }
}

async fn run_summary_retry_cancel_after_deadline(navigate: bool, poison_writer: bool) {
    use ovo_harness::agent_session::events::CompactionReason;

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let entered = Arc::new(Notify::new());
    let release = CancellationToken::new();
    let ready = Arc::clone(&entered);
    let resume = release.clone();
    faux.set_responses(vec![
        FauxResponseStep::Factory(Box::new(move |_context, _options, _state, _model| {
            let ready = Arc::clone(&ready);
            let resume = resume.clone();
            Box::pin(async move {
                ready.notify_one();
                resume.cancelled().await;
                Ok(faux_assistant_message_with(
                    Vec::new(),
                    &FauxMessageOptions {
                        stop_reason: Some(ovo_ai::types::content::StopReason::Error),
                        error_message: Some("529 overloaded_error: Overloaded".to_owned()),
                        ..FauxMessageOptions::default()
                    },
                ))
            })
        })),
        text_message("unexpected retry"),
    ]);
    let workers = Arc::new(GatedWorkers::default());
    let sources = super::sources();
    let store = ovo_session::SessionStore::new(temp.path().join("agent"), sources.clone());
    let manager = seeded_manager(&store, temp.path());
    let options = scripted_options(
        temp.path(),
        super::models_with(&faux),
        Arc::new(Shell),
        workers.clone(),
        sources,
    );
    let session = AgentSession::new(options, manager).await.expect("runtime");
    let (mut run, gate): (Events, Arc<PollGate>) = if navigate {
        let target = target(&session).await;
        let mut options = NavigateTreeOptions::default();
        options.summarize = true;
        let gate = workers.gate_next();
        (
            Box::new(session.navigate_tree(&target, options).await),
            gate,
        )
    } else {
        let gate = workers.gate_next();
        (Box::new(session.compact(None).await), gate)
    };
    bounded(&session, entered.notified()).await;
    let shell = fill_shell(&session).await;
    let mut observer = session.subscribe();
    release.cancel();
    let scheduled = bounded(&session, observer.next()).await;
    assert!(
        matches!(
            scheduled,
            Some(SessionEvent::SummarizationRetryScheduled { attempt: 1, .. })
        ),
        "navigate={navigate}, poison={poison_writer}: expected retry scheduled, got {scheduled:?}"
    );
    gate.pause();
    let abort_fut = if navigate {
        session.abort_branch_summary();
        None
    } else {
        let mut abort_fut = Box::pin(session.abort());
        assert!(
            abort_fut.as_mut().now_or_never().is_none(),
            "abort waits for gated compaction worker"
        );
        Some(abort_fut)
    };
    if poison_writer {
        block_append(&session.session_file().expect("file")).await;
        assert!(
            matches!(
                session.set_session_name("poisoned").await,
                Err(ovo_harness::WriteError::Append(_))
            ),
            "refused append must poison writer"
        );
    }
    tokio::time::advance(Duration::from_millis(2_500)).await;
    tokio::task::yield_now().await;
    gate.release();
    if let Some(abort_fut) = abort_fut {
        bounded(&session, abort_fut).await;
    }
    let result = bounded(&session, shell)
        .await
        .expect("shell released by route retirement");
    assert!(
        !result.cancelled,
        "navigate={navigate}, poison={poison_writer}: summary cancellation must not abort shell"
    );
    let mut chunks = 0;
    let mut non_bash = Vec::new();
    while let Some(event) = bounded(&session, run.next()).await {
        if matches!(event, SessionEvent::BashExecutionUpdate { .. }) {
            chunks += 1;
        } else {
            non_bash.push(event);
        }
    }
    assert_eq!(
        chunks, 256,
        "navigate={navigate}, poison={poison_writer}: shell chunks before retirement"
    );
    assert!(
        !non_bash
            .iter()
            .any(|event| matches!(event, SessionEvent::SummarizationRetryAttemptStart { .. })),
        "navigate={navigate}, poison={poison_writer}: retry attempt must not start after cancel: {non_bash:?}"
    );
    if navigate {
        assert!(
            matches!(
                non_bash.as_slice(),
                [
                    SessionEvent::SummarizationRetryScheduled { attempt: 1, .. },
                    SessionEvent::SummarizationRetryFinished,
                ]
            ),
            "navigate=true, poison={poison_writer}: unexpected events: {non_bash:?}"
        );
    } else if poison_writer {
        assert!(
            matches!(
                non_bash.as_slice(),
                [
                    SessionEvent::CompactionStart {
                        reason: CompactionReason::Manual,
                    },
                    SessionEvent::SummarizationRetryScheduled { attempt: 1, .. },
                    SessionEvent::SummarizationRetryFinished,
                    SessionEvent::CompactionEnd {
                        reason: CompactionReason::Manual,
                        result: None,
                        aborted: false,
                        will_retry: false,
                        error_message: Some(_),
                    },
                ]
            ),
            "navigate=false, poison=true: unexpected events: {non_bash:?}"
        );
    } else {
        assert!(
            matches!(
                non_bash.as_slice(),
                [
                    SessionEvent::CompactionStart {
                        reason: CompactionReason::Manual,
                    },
                    SessionEvent::SummarizationRetryScheduled { attempt: 1, .. },
                    SessionEvent::SummarizationRetryFinished,
                    SessionEvent::CompactionEnd {
                        reason: CompactionReason::Manual,
                        result: None,
                        aborted: true,
                        will_retry: false,
                        error_message: None,
                    },
                ]
            ),
            "navigate=false, poison=false: unexpected events: {non_bash:?}"
        );
    }
    assert_eq!(
        faux.state.lock().expect("state").call_count,
        1,
        "navigate={navigate}, poison={poison_writer}: zero retry calls after cancel"
    );
    drop(observer);
    bounded(&session, workers.join()).await;
    session.close().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn summary_retry_cancel_after_deadline_under_pressure() {
    for navigate in [false, true] {
        for poison_writer in [false, true] {
            for _ in 0..16 {
                run_summary_retry_cancel_after_deadline(navigate, poison_writer).await;
            }
        }
    }
}

#[test]
fn session_orders() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(1)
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
        for reload in [false, true] {
            for cancel in [true, false] {
                tokio::time::timeout(Duration::from_secs(10), grep_dispatch(cancel, reload))
                    .await
                    .expect("grep dispatch");
            }
        }
        tokio::time::pause();
        for cut in [
            StartupCut::Thinking(ThinkingCut::Success),
            StartupCut::Thinking(ThinkingCut::Before),
            StartupCut::Thinking(ThinkingCut::Failure),
            StartupCut::RecoveryTargets,
            StartupCut::BranchRead,
            StartupCut::RecoveryEdit,
            StartupCut::Shell,
            StartupCut::Summary,
            StartupCut::Checkpoint,
        ] {
            dropped_startup(cut).await;
        }
        for action in [
            Command::Abort,
            Command::Close,
            Command::Compact,
            Command::Drop,
            Command::CancelOutcome,
            Command::Prompt,
        ] {
            for cut in [
                PromptCut::Spawn,
                PromptCut::FirstReply,
                PromptCut::Tool,
                PromptCut::SecondReply,
            ] {
                overlap(cut, action).await;
            }
        }
        for action in [
            Command::Abort,
            Command::Close,
            Command::Compact,
            Command::Drop,
            Command::Prompt,
        ] {
            startup(action).await;
        }
        for action in [Command::Abort, Command::Close, Command::Compact] {
            auth_preflight(action, false).await;
            if action != Command::Compact {
                auth_preflight(action, true).await;
            }
        }
        retry_cancellation().await;
        for navigate in [false, true] {
            for discard in [false, true] {
                dispatched_summary(navigate, discard).await;
            }
        }
        failed_checkpoint().await;
        for before_poll in [true, false] {
            cancel_compact(before_poll).await;
        }
        competing_compacts(false).await;
        competing_compacts(true).await;
        for summarize in [false, true] {
            navigation_before_worker_poll(summarize, true).await;
            navigation_before_worker_poll(summarize, false).await;
        }
        for close in [true, false] {
            cancel_during_navigation_read(close).await;
        }
        for kind in [Command::Compact, Command::Navigate, Command::Prompt] {
            for action in [Command::Drop, Command::CancelOutcome, Command::Abort] {
                lifetime(kind, action).await;
            }
        }
        full_commands(false).await;
        full_commands(true).await;
        pressure(false, false).await;
        pressure(true, false).await;
        pressure(false, true).await;
        for navigate in [false, true] {
            summary_pressure(navigate, false).await;
            summary_pressure(navigate, true).await;
        }
        let gaps = trace(&[], 0, Reader::Fast, 1).await;
        for gap in 0..=gaps {
            trace(&[], gap, Reader::Fast, 1).await;
        }
        for command in COMMANDS {
            for gap in 0..=gaps {
                trace(&[command], gap, Reader::Fast, 1).await;
                if matches!(command, Command::Drop | Command::CancelOutcome) {
                    trace(&[command, Command::Prompt], gap, Reader::Fast, 1).await;
                }
            }
            if !matches!(command, Command::Close | Command::Reopen) {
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

/// parity: EXT-COMPOSE
#[tokio::test]
async fn extension_shell_reload_orders() {
    for shell_first in [true, false] {
        let temp = tempfile::tempdir().expect("temp");
        let cwd = temp.path();
        let store = ovo_session::SessionStore::new(cwd.join("agent"), super::sources());
        let executor = Arc::new(Gate::default());
        executor.release.cancel();
        let workers = Arc::new(Workers::default());
        let mut options = scripted_options(
            cwd,
            super::models_with(&provider()),
            executor.clone(),
            workers.clone(),
            super::sources(),
        );
        let entered = Arc::new(Notify::new());
        let signal = Arc::clone(&entered);
        let release = CancellationToken::new();
        let wait = release.clone();
        let runner = ovo_ext::Runner::load(vec![super::extensions::ext("veto", move |r| {
            r.on(ovo_ext::Handler::UserBash(Box::new(|_| {
                Box::pin(async { Err(ovo_ext::ExtensionError::Veto) })
            })));
            let signal = Arc::clone(&signal);
            let wait = wait.clone();
            r.on(ovo_ext::Handler::SessionShutdown(Arc::new(move |_| {
                signal.notify_one();
                let wait = wait.clone();
                Box::pin(async move {
                    wait.cancelled().await;
                    Ok(())
                })
            })));
            Ok(())
        })])
        .await;
        options.extensions = runner.into();
        let session = Arc::new(
            AgentSession::new(options, seeded_manager(&store, cwd))
                .await
                .expect("session"),
        );
        let mut shell = Box::pin(session.execute_bash(
            "echo unexpected".into(),
            ovo_harness::BashExecutionOptions::default(),
        ));
        if shell_first {
            let held = workers.hold_after(0);
            assert!(shell.as_mut().now_or_never().is_none());
            assert!(session.is_bash_running());
            release.cancel();
            let reload = session.reload().await;
            held.release();
            let result = shell.await;
            assert_eq!(executor.starts.load(Ordering::SeqCst), 0, "veto bypassed");
            assert!(result.is_err(), "admitted command lost its veto");
            assert!(reload.is_err(), "reload retired a worker's gate");
        } else {
            let mut reload = Box::pin(session.reload());
            tokio::select! { () = entered.notified() => (), _ = &mut reload => panic!("reload did not pause") }
            assert!(
                matches!(
                    shell.await,
                    Err(ovo_tools::UserBashError::Exec(
                        ovo_tools::ExecError::Aborted
                    ))
                ),
                "shell admitted while reloading"
            );
            release.cancel();
            reload.await.expect("reload");
            assert_eq!(executor.starts.load(Ordering::SeqCst), 0);
        }
        workers.join().await;
        session.close().await;
    }
}

struct Shell;

impl Executor for Shell {
    fn open_stdio(
        &self,
        _: ExecRequest,
    ) -> BoxFuture<'static, Result<ovo_tools::StdioRun, ovo_tools::ExecError>> {
        panic!("unexpected stdio launch")
    }

    fn exec(&self, request: ExecRequest) -> ExecRun {
        futures::stream::iter(0..258)
            .take_while(move |_| futures::future::ready(!request.signal.is_cancelled()))
            .map(|index| ExecEvent::Output(format!("{index}\n").into()))
            .boxed()
    }
}

#[derive(Default)]
struct Search {
    entered: Notify,
    child: std::sync::OnceLock<CancellationToken>,
    wait: bool,
}

impl Executor for Search {
    fn open_stdio(
        &self,
        _: ExecRequest,
    ) -> BoxFuture<'static, Result<ovo_tools::StdioRun, ovo_tools::ExecError>> {
        panic!("unexpected stdio launch")
    }

    fn exec(&self, request: ExecRequest) -> ExecRun {
        self.child.set(request.signal.clone()).expect("one grep");
        self.entered.notify_one();
        let line = r#"{"type":"match","data":{"path":{"text":"file"},"line_number":1,"lines":{"text":"needle"}}}"#;
        let output = (!self.wait).then(|| ExecEvent::Output(format!("{line}\n{line}\n").into()));
        futures::stream::iter(output)
            .chain(futures::stream::once(async move {
                request.signal.cancelled().await;
                ExecEvent::Exit(Err(ovo_tools::ExecError::Aborted))
            }))
            .boxed()
    }
}

async fn grep_dispatch(cancel: bool, reload: bool) {
    use ovo_agent::AgentTool as _;
    let temp = tempfile::tempdir().expect("tempdir");
    let bin = temp
        .path()
        .join(if cfg!(windows) { "rg.exe" } else { "rg" });
    tokio::fs::write(bin, []).await.expect("rg marker");
    let faux = provider();
    let mut args = serde_json::Map::new();
    args.insert("pattern".into(), Value::from("needle"));
    let mut reply = tools(1, 1);
    reply.content = vec![faux_tool_call("grep", args, Some("grep"))];
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(reply)),
        text_message("done"),
    ]);
    let gate = Arc::new(Gate::default());
    gate.release.cancel();
    let workers = Arc::new(Workers::default());
    let session = scripted(
        temp.path(),
        super::models_with(&faux),
        gate.clone(),
        workers.clone(),
        super::sources(),
    )
    .await;
    let session = Arc::new(session);
    if reload {
        session.reload().await.expect("reload");
    }
    // The only blocking thread holds the metadata read behind this gate.
    let pause = Pause::default();
    let (entered, release) = pause.arm();
    let blocker = tokio::task::spawn_blocking(move || pause.hit());
    entered.await.expect("blocked pool");
    let search = Arc::new(Search {
        wait: reload,
        ..Search::default()
    });
    let context = ovo_tools::ToolContext::new(temp.path().to_path_buf(), search.clone())
        .expect("context")
        .with_bin_dir(Some(temp.path().to_path_buf()));
    let signal = CancellationToken::new();
    let mut direct = ovo_tools::GrepTool::new(&context).execute(ovo_agent::ToolCallRequest::new(
        "grep".into(),
        serde_json::json!({"pattern":"needle","limit":1}),
        signal.clone(),
    ));
    assert!(direct.next().now_or_never().is_none(), "metadata held");
    if cancel {
        signal.cancel();
    }
    let mut run = support::prompt_run(&session, "grep".into(), vec![]).await;
    while !matches!(
        run.next().await.expect("grep start"),
        SessionEvent::ToolExecutionStart { .. }
    ) {}
    tokio::task::yield_now().await;
    let abort = session.abort();
    tokio::pin!(abort);
    if cancel {
        assert!(abort.as_mut().now_or_never().is_none(), "grep cleanup");
    }
    release.send(()).expect("allow metadata");
    blocker.await.expect("blocking task");
    if !cancel && reload {
        tokio::select! {
           () = search.entered.notified()=> {},
           _ = direct.next()=>panic!("grep exited before cancellation")
        }
        signal.cancel();
        assert!(
            search.child.get().expect("child").is_cancelled(),
            "caller must cancel child synchronously"
        );
    }
    let result = direct.next().await.expect("grep result");
    if cancel {
        assert!(
            search.child.get().is_none(),
            "cancelled grep entered executor"
        );
    } else if !reload {
        assert!(
            matches!(result, ovo_agent::ToolRunEvent::Finished(Ok(_)))
                && !signal.is_cancelled()
                && search.child.get().expect("child").is_cancelled(),
            "limit must stop only child"
        );
    }

    if cancel {
        abort.await;
    }
    run.outcome().await.expect("grep outcome");
    workers.join().await;
    assert_eq!(
        gate.starts.load(Ordering::Relaxed),
        usize::from(!cancel),
        "grep dispatch after metadata"
    );
    session.close().await;
}

async fn scripted(
    cwd: &std::path::Path,
    models: Arc<ovo_ai::models::Models>,
    executor: Arc<dyn Executor>,
    workers: Arc<Workers>,
    sources: Arc<dyn Sources>,
) -> AgentSession {
    let store = ovo_session::SessionStore::new(cwd.join("agent"), sources.clone());
    let manager = seeded_manager(&store, cwd);
    let options = scripted_options(cwd, models, executor, workers, sources);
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
    models: Arc<ovo_ai::models::Models>,
    executor: Arc<dyn Executor>,
    workers: Arc<dyn ovo_agent::Spawn>,
    sources: Arc<dyn Sources>,
) -> ovo_harness::AgentSessionOptions {
    let mut options = ovo_harness::AgentSessionOptions::new(
        cwd.to_path_buf(),
        models,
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
    );
    options.shell_bin_dir = Some(cwd.to_path_buf());
    options.tools = ovo_harness::tools::ToolsOption::Modify(vec!["+grep".to_owned()]);
    options
}

async fn fill_shell(
    session: &AgentSession,
) -> BoxFuture<'_, Result<ovo_tools::UserBashResult, ovo_tools::UserBashError>> {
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
            super::models_with(&provider()),
            Arc::new(Shell),
            Arc::new(Workers::default()),
            super::sources(),
        )
        .await;
        let path = session.session_file().expect("session file");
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
        let (prompt_err, shell_failures) = session.take_history_failures();
        assert!(
            prompt_err.is_none() && shell_failures == 0,
            "close={close}: unexpected history failure: prompt={prompt_err:?}, shells={shell_failures}"
        );
        let store =
            ovo_session::SessionStore::new(path.parent().expect("parent"), super::sources());
        let manager = store
            .open(&path, ovo_session::OpenOptions::default())
            .expect("reopen");
        let cancelled_records = manager
            .session()
            .entries()
            .filter(|entry| {
                entry.entry_type() == Some("message")
                    && entry.as_map().get("message").is_some_and(|message| {
                        message.get("role").and_then(Value::as_str) == Some("bashExecution")
                            && message.get("command").and_then(Value::as_str) == Some("output")
                            && message.get("cancelled").and_then(Value::as_bool) == Some(true)
                    })
            })
            .count();
        assert_eq!(
            cancelled_records, 1,
            "close={close}: expected exactly one persisted cancelled shell record"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn dropped_shell_retires_only_its_token() {
    #[derive(Default)]
    struct ControlledShell {
        tokens: Mutex<Vec<CancellationToken>>,
        releases: Mutex<Vec<CancellationToken>>,
        started: Notify,
    }

    impl ControlledShell {
        fn push_release(&self) -> CancellationToken {
            let release = CancellationToken::new();
            self.releases
                .lock()
                .expect("releases")
                .push(release.clone());
            release
        }

        fn token(&self, index: usize) -> CancellationToken {
            self.tokens.lock().expect("tokens")[index].clone()
        }

        fn started_count(&self) -> usize {
            self.tokens.lock().expect("tokens").len()
        }
    }

    impl Executor for ControlledShell {
        fn open_stdio(
            &self,
            _: ExecRequest,
        ) -> BoxFuture<'static, Result<ovo_tools::StdioRun, ovo_tools::ExecError>> {
            panic!("unexpected stdio launch")
        }

        fn exec(&self, request: ExecRequest) -> ExecRun {
            let release = self.releases.lock().expect("releases").remove(0);
            self.tokens
                .lock()
                .expect("tokens")
                .push(request.signal.clone());
            self.started.notify_waiters();
            futures::stream::once(async move {
                tokio::select! {
                    () = request.signal.cancelled() => {
                        ExecEvent::Exit(Err(ovo_tools::ExecError::Aborted))
                    }
                    () = release.cancelled() => {
                        ExecEvent::Exit(Ok(ExecExit::new(Some(0))))
                    }
                }
            })
            .boxed()
        }
    }

    let temp = tempfile::tempdir().expect("tempdir");
    let executor = Arc::new(ControlledShell::default());
    let workers = Arc::new(Workers::default());
    let session = scripted(
        temp.path(),
        super::models_with(&provider()),
        executor.clone(),
        workers.clone(),
        super::sources(),
    )
    .await;

    let _release1 = executor.push_release();
    let mut shell1 = Box::pin(session.execute_bash(
        "first".to_owned(),
        ovo_harness::BashExecutionOptions::default(),
    ));
    assert!(shell1.as_mut().now_or_never().is_none());
    while executor.started_count() < 1 {
        tokio::select! {
            () = executor.started.notified() => {}
            () = step(&session) => {}
        }
    }

    let release2 = executor.push_release();
    let mut shell2 = Box::pin(session.execute_bash(
        "second".to_owned(),
        ovo_harness::BashExecutionOptions::default(),
    ));
    assert!(shell2.as_mut().now_or_never().is_none());
    while executor.started_count() < 2 {
        tokio::select! {
            () = executor.started.notified() => {}
            () = step(&session) => {}
        }
    }
    assert!(session.is_bash_running());

    drop(shell1);
    assert!(executor.token(0).is_cancelled(), "dropped shell1 cancelled");
    assert!(
        !executor.token(1).is_cancelled(),
        "dropping shell1 must not cancel shell2"
    );
    assert!(
        session.is_bash_running(),
        "shell2 is still running after shell1 dropped"
    );

    release2.cancel();
    let result2 = bounded(&session, shell2).await.expect("shell2 result");
    assert!(!result2.cancelled, "shell2 completed uncancelled");
    assert!(!session.is_bash_running(), "last shell finished");

    let _release3 = executor.push_release();
    let mut shell3 = Box::pin(session.execute_bash(
        "third".to_owned(),
        ovo_harness::BashExecutionOptions::default(),
    ));
    assert!(shell3.as_mut().now_or_never().is_none());
    while executor.started_count() < 3 {
        tokio::select! {
            () = executor.started.notified() => {}
            () = step(&session) => {}
        }
    }
    assert!(session.is_bash_running());

    drop(shell3);
    assert!(executor.token(2).is_cancelled(), "dropped shell3 cancelled");
    assert!(
        !session.is_bash_running(),
        "dropping last shell clears is_bash_running"
    );

    session.close().await;
    bounded(&session, workers.join()).await;
    let (prompt_err, shell_failures) = session.take_history_failures();
    assert!(prompt_err.is_none() && shell_failures == 0);
}

#[tokio::test]
async fn failed_shell_batch_preserves_unrecorded_suffix() {
    struct FailAtSources {
        armed: std::sync::atomic::AtomicBool,
        calls: AtomicUsize,
        target: usize,
        append: Pause,
    }

    impl Sources for FailAtSources {
        fn now_ms(&self) -> i64 {
            1_700_000_001_000
        }

        fn random_uuid(&self) -> String {
            if self.armed.load(Ordering::SeqCst) {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                if n == self.target {
                    self.append.hit();
                }
            }
            SystemSources.random_uuid()
        }

        fn uuid_v7(&self) -> String {
            SystemSources.uuid_v7()
        }
    }

    fn bash_commands_in(messages: &[ovo_agent::AgentMessage]) -> Vec<String> {
        messages
            .iter()
            .filter_map(|message| {
                let value = serde_json::to_value(message).ok()?;
                if value.get("role").and_then(Value::as_str) == Some("bashExecution") {
                    value
                        .get("command")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                } else {
                    None
                }
            })
            .collect()
    }

    for fail_at in [0_usize, 1] {
        let temp = tempfile::tempdir().expect("tempdir");
        let faux = provider();
        faux.set_responses(vec![text_message("done")]);
        let gate = Arc::new(Gate::default());
        gate.release.cancel();
        let sources = Arc::new(FailAtSources {
            armed: std::sync::atomic::AtomicBool::new(false),
            calls: AtomicUsize::new(0),
            target: fail_at,
            append: Pause::default(),
        });
        let workers = Arc::new(Workers::default());
        let session = scripted(
            temp.path(),
            super::models_with(&faux),
            gate.clone(),
            workers.clone(),
            sources.clone(),
        )
        .await;
        let path = session.session_file().expect("session file");

        let post_run = workers.hold_after(1);
        let run = support::prompt_run(&session, "start".to_owned(), Vec::new()).await;
        workers.join_driver().await;

        for command in ["first", "second", "third"] {
            session
                .execute_bash(
                    command.to_owned(),
                    ovo_harness::BashExecutionOptions::default(),
                )
                .await
                .expect("bash");
        }
        assert_eq!(gate.starts.load(Ordering::Relaxed), 3);
        assert!(session.has_pending_bash_messages());

        let (entered, release) = sources.append.arm();
        sources.armed.store(true, Ordering::SeqCst);
        post_run.release();

        entered.await.expect("append entered");
        block_append(&path).await;
        release.send(()).expect("release append");

        let Err(ovo_harness::PromptError::Persist(ovo_harness::WriteError::Append(error))) =
            run.outcome().await
        else {
            panic!("fail_at={fail_at}: expected Persist(Append) error");
        };
        workers.join().await;

        assert!(
            session.has_pending_bash_messages(),
            "fail_at={fail_at}: unrecorded suffix must remain pending"
        );
        assert_eq!(
            sources.calls.load(Ordering::SeqCst),
            fail_at + 1,
            "fail_at={fail_at}: unsubmitted suffix must not be sent to writer"
        );
        assert_eq!(
            gate.starts.load(Ordering::Relaxed),
            3,
            "fail_at={fail_at}: failed batch must not re-execute commands"
        );

        let expected: Vec<String> = if fail_at == 0 {
            Vec::new()
        } else {
            vec!["first".to_owned()]
        };
        let persisted = session
            .read_session(|manager| {
                manager
                    .session()
                    .entries()
                    .filter_map(|entry| {
                        let message = entry.as_map().get("message")?;
                        (message.get("role").and_then(Value::as_str) == Some("bashExecution")).then(
                            || {
                                message
                                    .get("command")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default()
                                    .to_owned()
                            },
                        )
                    })
                    .collect::<Vec<_>>()
            })
            .await
            .expect("read persisted");
        assert_eq!(
            persisted, expected,
            "fail_at={fail_at}: persisted bash commands"
        );
        assert_eq!(
            bash_commands_in(&session.messages()),
            expected,
            "fail_at={fail_at}: live bash commands"
        );
        let (prompt_err, shell_failures) = session.take_history_failures();
        assert!(
            prompt_err.is_none() && shell_failures == u64::try_from(3 - fail_at).expect("fit"),
            "fail_at={fail_at}: expected ({}, {}), got ({prompt_err:?}, {shell_failures})",
            "None",
            3 - fail_at
        );
        let Err(ovo_harness::PromptError::Persist(ovo_harness::WriteError::Append(sticky))) =
            session
                .prompt("next".to_owned(), PromptOptions::default())
                .await
        else {
            panic!("fail_at={fail_at}: next prompt must surface sticky error");
        };
        assert!(Arc::ptr_eq(&error, &sticky), "same sticky append error");
        assert_eq!(gate.starts.load(Ordering::Relaxed), 3);
        session.close().await;
    }
}

#[tokio::test(start_paused = true)]
async fn execute_bash_after_close_does_not_record_or_poison() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![text_message("done")]);
    let gate = Arc::new(Gate::default());
    gate.release.cancel();
    let workers = Arc::new(Workers::default());
    let session = scripted(
        temp.path(),
        super::models_with(&faux),
        gate.clone(),
        workers.clone(),
        super::sources(),
    )
    .await;
    let path = session.session_file().expect("session file");

    let post_run = workers.hold_after(1);
    let _run = support::prompt_run(&session, "start".to_owned(), Vec::new()).await;
    workers.join_driver().await;

    let mut closing = Box::pin(session.close());
    assert!(
        closing.as_mut().now_or_never().is_none(),
        "close must park on held settlement"
    );
    assert!(
        matches!(
            session
                .execute_bash(
                    "during-close".to_owned(),
                    ovo_harness::BashExecutionOptions::default(),
                )
                .await,
            Err(ovo_tools::UserBashError::Exec(
                ovo_tools::ExecError::Aborted
            ))
        ),
        "execute_bash during close must abort without spawning"
    );
    post_run.release();
    closing.await;
    workers.join().await;

    assert!(
        matches!(
            session
                .execute_bash(
                    "after-close".to_owned(),
                    ovo_harness::BashExecutionOptions::default(),
                )
                .await,
            Err(ovo_tools::UserBashError::Exec(
                ovo_tools::ExecError::Aborted
            ))
        ),
        "execute_bash after close must abort without spawning"
    );
    let mut cb_called = false;
    assert!(
        matches!(
            session
                .execute_bash_with_callback(
                    "after-close-cb".to_owned(),
                    ovo_harness::BashExecutionOptions::default(),
                    |_| {
                        cb_called = true;
                    },
                )
                .await,
            Err(ovo_tools::UserBashError::Exec(
                ovo_tools::ExecError::Aborted
            ))
        ),
        "execute_bash_with_callback after close must abort without spawning"
    );
    assert!(!cb_called, "closed bash must not invoke callback");
    workers.join().await;

    assert_eq!(gate.starts.load(Ordering::Relaxed), 0);
    assert!(matches!(session.take_history_failures(), (None, 0)));
    assert!(!session.has_pending_bash_messages());
    let store = ovo_session::SessionStore::new(path.parent().expect("parent"), super::sources());
    let manager = store
        .open(&path, ovo_session::OpenOptions::default())
        .expect("reopen");
    let bash_records = manager
        .session()
        .entries()
        .filter(|entry| {
            entry.entry_type() == Some("message")
                && entry
                    .as_map()
                    .get("message")
                    .and_then(|message| message.get("role"))
                    .and_then(Value::as_str)
                    == Some("bashExecution")
        })
        .count();
    assert_eq!(bash_records, 0, "closed bash must not persist records");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compaction_end_is_last_during_shell_output() {
    tokio::time::timeout(Duration::from_secs(10), async {
        let temp = tempfile::tempdir().expect("tempdir");
        let cwd = temp.path();
        for offset in (1..=256).cycle().take(1024) {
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
            // Exercise the real writer and routes without creating and flushing
            // a separate on-disk history for every cancellation offset.
            let sources = super::sources();
            let history = ovo_session::Session::new(
                &cwd.to_string_lossy(),
                ovo_session::NewSessionOptions::default(),
                sources.clone(),
            )
            .expect("session");
            let mut manager = ovo_session::SessionManager::in_memory(history);
            super::seed_history(&mut manager);
            let options = scripted_options(
                cwd,
                super::models_with(&faux),
                Arc::new(Shell),
                workers.clone(),
                sources,
            );
            let session = Arc::new(AgentSession::new(options, manager).await.expect("runtime"));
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
        super::models_with(&faux),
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
        matches!(
            bounded(
                &session,
                session.steer(
                    "first".to_owned(),
                    vec![],
                    ovo_harness::InputSource::Interactive
                )
            )
            .await,
            Ok(ovo_harness::QueueOutcome::Queued {
                expansion_error: None
            })
        ),
        "steer"
    );
    assert!(
        matches!(
            bounded(
                &session,
                session.follow_up(
                    "second".to_owned(),
                    vec![],
                    ovo_harness::InputSource::Interactive
                )
            )
            .await,
            Ok(ovo_harness::QueueOutcome::Queued {
                expansion_error: None
            })
        ),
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
    Drop,
    CancelOutcome,
    Reopen,
}

const COMMANDS: [Command; 10] = [
    Command::Prompt,
    Command::Steer,
    Command::FollowUp,
    Command::Abort,
    Command::Close,
    Command::Compact,
    Command::Navigate,
    Command::Drop,
    Command::CancelOutcome,
    Command::Reopen,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Streaming,
    Compacting,
    Navigating,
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
    fn open_stdio(
        &self,
        _: ExecRequest,
    ) -> BoxFuture<'static, Result<ovo_tools::StdioRun, ovo_tools::ExecError>> {
        panic!("unexpected stdio launch")
    }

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

pub(super) fn tools(turn: usize, count: usize) -> ovo_ai::types::message::AssistantMessage {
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
                    super::models_with(&faux),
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

enum Run {
    Prompt(PromptRun),
    Compact(ovo_harness::CompactionRun),
    Navigate(ovo_harness::NavigationRun),
}

impl Run {
    fn discard(self, action: Command) {
        if action == Command::CancelOutcome {
            let pending = match self {
                Self::Prompt(run) => run.outcome().now_or_never().is_none(),
                Self::Compact(run) => run.outcome().now_or_never().is_none(),
                Self::Navigate(run) => run.outcome().now_or_never().is_none(),
            };
            assert!(pending, "outcome already ready");
        }
    }
}

async fn lifetime(kind: Command, action: Command) {
    let scenario = Scenario::new().await;
    let session = &scenario.session;
    let mut journal = Journal::new(session).await;
    let entered = Arc::new(Notify::new());
    scenario
        .faux
        .set_responses(vec![waiting_step(tools(1, 1), entered.clone())]);
    let run = match kind {
        Command::Prompt => Run::Prompt(support::prompt_run(session, "start".into(), vec![]).await),
        Command::Compact => Run::Compact(session.compact(None).await),
        Command::Navigate => {
            let mut options = NavigateTreeOptions::default();
            options.summarize = true;
            Run::Navigate(session.navigate_tree(&target(session).await, options).await)
        }
        _ => panic!("run"),
    };
    bounded(session, entered.notified()).await;
    let old = if action == Command::Abort {
        let first = session.abort();
        let second = session.abort();
        tokio::pin!(first, second);
        assert!(
            first.as_mut().now_or_never().is_none(),
            "first abort skipped cleanup"
        );
        assert!(
            second.as_mut().now_or_never().is_none(),
            "second abort skipped cleanup"
        );
        bounded(session, async { tokio::join!(first, second) }).await;
        Some(run)
    } else {
        run.discard(action);
        None
    };
    bounded(session, scenario.workers.join()).await;
    assert!(
        !session.is_streaming() && !session.is_compacting(),
        "still busy after {kind:?} {action:?}"
    );
    assert_eq!(scenario.faux.pending_count(), 0, "unused script {kind:?}");
    assert_eq!(
        scenario.gate.starts.load(Ordering::Relaxed),
        0,
        "cancelled provider started a tool"
    );
    journal.barrier(session, true).await;
    let release = CancellationToken::new();
    let resume = release.clone();
    let ready = entered.clone();
    scenario
        .faux
        .set_responses(vec![FauxResponseStep::Factory(Box::new(
            move |_, _, _, _| {
                let resume = resume.clone();
                let ready = ready.clone();
                Box::pin(async move {
                    ready.notify_one();
                    resume.cancelled().await;
                    Ok(faux_assistant_message_with(
                        vec![faux_text("restarted")],
                        &FauxMessageOptions::default(),
                    ))
                })
            },
        ))]);
    let mut next = support::prompt_run(session, "restart".into(), vec![]).await;
    bounded(session, entered.notified()).await;
    drop(old);
    release.cancel();
    let events = bounded(session, next.by_ref().collect::<Vec<_>>()).await;
    assert_settled(&events, false);
    bounded(session, next.outcome()).await.expect("next prompt");
    bounded(session, scenario.workers.join()).await;
    assert_eq!(
        session.last_assistant_text().as_deref(),
        Some("restarted"),
        "restart after {kind:?} {action:?}"
    );
    journal.barrier(session, true).await;
    session.close().await;
    journal.reopen(session).await;
}

struct Model<'a> {
    session: &'a AgentSession,
    gate: &'a Gate,
    faux: &'a ovo_testkit::faux::FauxProvider,
    phase: Phase,
    run: Option<Run>,
    post_run: Option<support::HeldTask>,
    steering: Vec<String>,
    follow_up: Vec<String>,
}

impl<'a> Model<'a> {
    fn new(
        session: &'a AgentSession,
        gate: &'a Gate,
        faux: &'a ovo_testkit::faux::FauxProvider,
    ) -> Self {
        Self {
            session,
            gate,
            faux,
            phase: Phase::Streaming,
            run: None,
            post_run: None,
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
            let run = self.interrupt(session.compact(None)).await;
            self.run = Some(Run::Compact(run));
            self.phase = Phase::Compacting;
        } else {
            let target = target(session).await;
            let mut options = NavigateTreeOptions::default();
            options.summarize = true;
            self.run = Some(Run::Navigate(
                bounded(session, session.navigate_tree(&target, options)).await,
            ));
            self.phase = Phase::Navigating;
        }
        bounded(session, entered.notified()).await;
    }

    async fn interrupt<T>(&mut self, future: impl Future<Output = T>) -> T {
        let starts = self.gate.starts.load(Ordering::Relaxed);
        tokio::pin!(future);
        let ready = future.as_mut().now_or_never();
        if let Some(hold) = self.post_run.take() {
            hold.release();
        }
        self.gate.release.cancel();
        let result = match ready {
            Some(value) => value,
            None => bounded(self.session, future).await,
        };
        assert_eq!(
            self.gate.starts.load(Ordering::Relaxed),
            starts,
            "late executor start"
        );
        result
    }

    async fn command(&mut self, command: Command, index: usize) {
        let session = self.session;
        match command {
            Command::Prompt => {
                if self.phase == Phase::Settled {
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
            Command::Abort => {
                self.interrupt(session.abort()).await;
                self.phase = Phase::Settled;
            }
            Command::Close | Command::Reopen => {
                self.interrupt(session.close()).await;
                self.phase = Phase::Closed;
            }
            Command::Drop | Command::CancelOutcome => {
                if let Some(run) = self.run.take() {
                    if self.phase == Phase::Settled {
                        drop(run);
                    } else {
                        self.interrupt(async {
                            run.discard(command);
                            while session.is_streaming() || session.is_compacting() {
                                tokio::task::yield_now().await;
                            }
                        })
                        .await;
                        self.phase = Phase::Settled;
                    }
                }
            }
            Command::Compact | Command::Navigate => self.summary(command).await,
        }
    }
}

struct Journal {
    events: ovo_harness::SessionEvents,
    seed: Vec<Value>,
    expected: Vec<Value>,
}

impl Journal {
    async fn new(session: &AgentSession) -> Self {
        Self {
            events: session.subscribe(),
            seed: support::entries_from(session, 0).await,
            expected: Vec::new(),
        }
    }

    fn shell(&mut self, command: &str) {
        self.drain();
        self.expected.push(serde_json::json!({"type":"message","message":{
          "role":"bashExecution","command":command,"output":"","exitCode":0,"cancelled":false,"truncated":false,"timestamp":1_700_000_001_000_i64
        }}));
    }

    fn drain(&mut self) {
        while let Some(Some(event)) = tokio::task::unconstrained(self.events.next()).now_or_never()
        {
            match event {
                SessionEvent::MessageEnd {message} => self.expected.push(serde_json::json!({"type":"message","message":message})),
                SessionEvent::CompactionEnd {result: Some(result), aborted:false,..} => self.expected.push(serde_json::json!({
                    "type":"compaction", "summary":result.summary, "firstKeptEntryId":result.first_kept_entry_id
                })),
                _=>{}
            }
        }
    }

    fn check(&mut self, entries: &[Value], settled: bool) {
        self.drain();
        assert!(entries.starts_with(&self.seed), "seed modified");
        let mut ids = std::collections::HashSet::new();
        for entry in entries {
            assert!(
                ids.insert(entry["id"].as_str().expect("entry ID")),
                "duplicate ID"
            );
        }
        let tail = &entries[self.seed.len()..];
        assert!(tail.len() <= self.expected.len(), "unexpected write");
        if settled {
            assert_eq!(tail.len(), self.expected.len(), "missing write");
        }
        for (index, (entry, expected)) in tail.iter().zip(&self.expected).enumerate() {
            for (key, value) in expected.as_object().expect("projection") {
                assert!(
                    ovo_testkit::support::js_value_eq(&entry[key], value),
                    "entry {index}, field {key}: {} != {value}",
                    entry[key]
                );
            }
            if expected.get("parentId").is_none() {
                assert_eq!(
                    entry["parentId"],
                    entries[self.seed.len() + index - 1]["id"],
                    "parent at {index}"
                );
            }
        }
    }

    async fn barrier(&mut self, session: &AgentSession, settled: bool) {
        self.check(&support::entries_from(session, 0).await, settled);
    }

    async fn reopen(&mut self, session: &AgentSession) {
        let path = session.session_file().expect("path");
        let entries = tokio::task::spawn_blocking(move || {
            let file = std::fs::read_to_string(&path).expect("session");
            assert!(file.ends_with('\n'), "partial final line");
            let lines = file
                .lines()
                .map(|line| serde_json::from_str::<Value>(line).expect("complete line"))
                .collect::<Vec<_>>();
            let store =
                ovo_session::SessionStore::new(path.parent().expect("parent"), super::sources());
            let manager = store
                .open(&path, ovo_session::OpenOptions::default())
                .expect("reopen");
            let entries = manager
                .session()
                .entries()
                .map(|entry| Value::Object(entry.as_map().clone()))
                .collect::<Vec<_>>();
            assert_eq!(entries, &lines[1..], "file differs from reopened session");
            assert_eq!(
                std::fs::read_to_string(&path).expect("closed session"),
                file,
                "late write"
            );
            entries
        })
        .await
        .expect("reopen task");
        self.check(&entries, true);
    }
}

// A writer fence would itself block behind the append being observed.
#[expect(
    clippy::disallowed_methods,
    reason = "the watchdog must use wall-clock time while Tokio time is paused"
)]
async fn await_dispatch(entered: oneshot::Receiver<()>) {
    let (timeout_sender, timeout) = oneshot::channel::<()>();
    let _watchdog = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(5));
        drop(timeout_sender);
    });
    tokio::select! {
        biased;
        result = entered => result.expect("append gate"),
        _ = timeout => panic!("no writer dispatch within 5 seconds"),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ThinkingCut {
    Before,
    Failure,
    Success,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StartupCut {
    Thinking(ThinkingCut),
    BranchRead,
    RecoveryTargets,
    RecoveryEdit,
    Shell,
    Summary,
    Checkpoint,
}

fn seed_overflow(manager: &mut ovo_session::SessionManager, cut: StartupCut) {
    let mut overflow = super::error_message("prompt is too long");
    if cut == StartupCut::RecoveryEdit {
        overflow.content.push(faux_tool_call(
            "read",
            serde_json::Map::new(),
            Some("read-overflow"),
        ));
    }
    let timestamp = overflow.timestamp;
    manager
        .append(ovo_session::NewEntry::Message(
            ovo_agent::AgentMessage::Assistant(Box::new(overflow)),
        ))
        .expect("overflow");
    if cut == StartupCut::RecoveryEdit {
        manager
            .append(ovo_session::NewEntry::Message(
                ovo_agent::AgentMessage::ToolResult(ovo_ai::types::message::ToolResultMessage {
                    tool_call_id: "read-overflow".to_owned(),
                    tool_name: "read".to_owned(),
                    content: Vec::new(),
                    details: None,
                    usage: None,
                    nested_calls: None,
                    is_error: false,
                    timestamp,
                    duration_ms: None,
                }),
            ))
            .expect("matching tool result");
    }
}

async fn dropped_startup(cut: StartupCut) {
    if let StartupCut::Thinking(order) = cut {
        return Box::pin(thinking_startup(order)).await;
    }
    let recovery = matches!(
        cut,
        StartupCut::BranchRead | StartupCut::RecoveryTargets | StartupCut::RecoveryEdit
    );
    let auto = matches!(cut, StartupCut::Summary | StartupCut::Checkpoint);
    let summarizing = Arc::new(Notify::new());
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    if cut == StartupCut::Summary {
        faux.set_responses(vec![waiting_step(tools(1, 1), summarizing.clone())]);
    } else {
        faux.set_responses(vec![text_message("summary"), text_message("prefix")]);
    }
    let sources = Arc::new(TestSources::default());
    let workers = Arc::new(Workers::default());
    let gate = Arc::new(Gate::default());
    gate.release.cancel();
    let store = ovo_session::SessionStore::new(temp.path().join("agent"), sources.clone());
    let mut manager = seeded_manager(&store, temp.path());
    if recovery {
        seed_overflow(&mut manager, cut);
        faux.append_responses(vec![text_message("recovered")]);
    }
    let mut options = scripted_options(
        temp.path(),
        super::models_with(&faux),
        gate,
        workers.clone(),
        sources.clone(),
    );
    if auto {
        options.settings = ovo_config::SettingsManager::in_memory(
            serde_json::json!({"compaction":{"reserveTokens":128_000,"keepRecentTokens":1}})
                .as_object()
                .expect("settings")
                .clone(),
        );
    }
    let session = AgentSession::new(options, manager).await.expect("runtime");
    let mut journal = Journal::new(&session).await;
    let mut events = session.subscribe();
    let mut release = hold_writer(&session).await;
    let mut prompt = Box::pin(session.prompt("start".into(), PromptOptions::default()));
    assert!(
        prompt.as_mut().now_or_never().is_none() && session.is_streaming(),
        "startup did not pause"
    );
    if cut == StartupCut::RecoveryTargets {
        release.send(()).expect("branch read");
        release = hold_writer(&session).await;
        assert!(
            prompt.as_mut().now_or_never().is_none(),
            "target lookup must wait"
        );
    }
    if recovery {
        let projected = session.messages();
        assert!(
            projected.iter().any(|item| matches!(
                item, ovo_agent::AgentMessage::Assistant(message)
                    if message.error_message.as_deref() == Some("prompt is too long")
            )),
            "resume projected overflow"
        );
        if cut == StartupCut::RecoveryEdit {
            let (writing, resume) = sources.append.arm();
            release.send(()).expect("branch read");
            tokio::select! {
                ()=await_dispatch(writing)=>{},
                _=&mut prompt=>panic!("missing recovery edit")
            }
            release = resume;
        }
        drop(prompt);
        release.send(()).expect("resume writer");
        bounded(&session, workers.join()).await;
        assert_eq!(
            faux.state.lock().expect("provider").call_count,
            0,
            "cancelled startup started a summary"
        );
        verify_recovery(&session, &workers, &mut journal, projected, cut).await;
        return;
    }
    if !auto {
        for command in ["one", "two"] {
            session
                .execute_bash(
                    command.to_owned(),
                    ovo_harness::BashExecutionOptions::default(),
                )
                .await
                .expect("shell");
            journal.shell(command);
        }
    }
    let (writing, resume) = sources.append.arm();
    release.send(()).expect("read release");
    tokio::select! {
        ()=async {
            if cut==StartupCut::Summary {
                bounded(&session,summarizing.notified()).await;
            } else { await_dispatch(writing).await; }
        }=>{},
        _=&mut prompt=>panic!("startup finished before append")
    }
    drop(prompt);
    if cut != StartupCut::Summary {
        resume.send(()).expect("append release");
    }
    bounded(&session, workers.join()).await;
    assert!(
        !session.is_streaming() && !session.is_compacting(),
        "startup still active"
    );
    if auto {
        events.close();
        let ends = events
            .filter(|e| futures::future::ready(matches!(e, SessionEvent::CompactionEnd { .. })))
            .collect::<Vec<_>>()
            .await;
        if cut == StartupCut::Summary {
            assert!(
                matches!(
                    ends.as_slice(),
                    [SessionEvent::CompactionEnd {
                        aborted: true,
                        result: None,
                        ..
                    }]
                ),
                "aborted checkpoint {ends:?}"
            );
        } else {
            assert!(
                matches!(
                    ends.as_slice(),
                    [SessionEvent::CompactionEnd {
                        aborted: false,
                        result: Some(_),
                        ..
                    }]
                ),
                "checkpoint terminal event {ends:?}"
            );
            journal.drain();
            assert_eq!(
                journal.expected[0]["summary"],
                "summary\n\n---\n\n**Turn Context (split turn):**\n\nprefix",
                "checkpoint"
            );
        }
    }
    journal.barrier(&session, true).await;
    check_projection(&session).await;
    session.close().await;
    journal.reopen(&session).await;
}

async fn verify_recovery(
    session: &AgentSession,
    workers: &Workers,
    journal: &mut Journal,
    projected: Vec<ovo_agent::AgentMessage>,
    cut: StartupCut,
) {
    let assistant = journal
        .seed
        .iter()
        .rev()
        .find(|e| e["message"]["errorMessage"] == "prompt is too long")
        .expect("overflow in history");
    let edit =
        serde_json::json!({"type":"context_edit","targetId":assistant["id"],"replacement":null});
    if cut == StartupCut::RecoveryEdit {
        assert_ne!(
            session.messages(),
            projected,
            "admitted edit missing from projection"
        );
    } else {
        journal.barrier(session, true).await;
        assert_eq!(
            session.messages(),
            projected,
            "cancelled recovery hid the assistant"
        );
        let mut retry = support::prompt_run(session, "retry".into(), vec![]).await;
        let events = bounded(session, retry.by_ref().collect::<Vec<_>>()).await;
        bounded(session, retry.outcome()).await.expect("retry");
        bounded(session, workers.join()).await;
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(
                    event,
                    SessionEvent::CompactionEnd {
                        reason: ovo_harness::agent_session::events::CompactionReason::Overflow,
                        result: Some(_),
                        will_retry: true,
                        aborted: false,
                        ..
                    }
                ))
                .count(),
            1,
            "next prompt must still recover"
        );
    }
    journal.expected.push(edit);
    if cut == StartupCut::RecoveryEdit {
        let tool = journal
            .seed
            .iter()
            .find(|entry| entry["message"]["toolCallId"] == "read-overflow")
            .expect("matching result");
        journal.expected.push(
            serde_json::json!({"type":"context_edit","targetId":tool["id"],"replacement":null}),
        );
    }
    journal.barrier(session, true).await;
    check_projection(session).await;
    session.close().await;
    journal.reopen(session).await;
}

pub(super) async fn block_append(path: &std::path::Path) {
    tokio::fs::rename(path, path.with_extension("original"))
        .await
        .expect("retain seeded file");
    tokio::fs::create_dir(path).await.expect("block appends");
}

async fn resume_with_high_thinking(
    cwd: &std::path::Path,
    faux: &ovo_testkit::faux::FauxProvider,
    workers: Arc<dyn ovo_agent::Spawn>,
    sources: Arc<TestSources>,
) -> (AgentSession, String) {
    let store = ovo_session::SessionStore::new(cwd.join("agent"), sources.clone());
    let (manager, prefix) = navigation_history(&store, cwd, History::Normal).await;
    let mut options = scripted_options(
        cwd,
        super::models_with(faux),
        Arc::new(Shell),
        workers,
        sources,
    );
    let mut model = faux.get_model().clone();
    model.reasoning = true;
    options.model = Some(model);
    options.thinking_level = Some(ovo_ai::types::model::ModelThinkingLevel::High);
    (
        AgentSession::new(options, manager).await.expect("resume"),
        prefix,
    )
}

#[tokio::test(start_paused = true)]
async fn live_thinking_changes_supersede_the_startup_lookup() {
    use ovo_ai::types::model::ModelThinkingLevel::{High, Low};

    for change_before_lookup in [true, false] {
        for restore in [false, true] {
            let temp = tempfile::tempdir().expect("tempdir");
            let faux = provider();
            faux.set_responses(vec![text_message("answer")]);
            let workers = Arc::new(Workers::default());
            let (session, _) =
                resume_with_high_thinking(temp.path(), &faux, workers.clone(), Arc::default())
                    .await;
            let start = support::entry_count(&session).await;
            let mut prompt = Box::pin(session.prompt("start".into(), PromptOptions::default()));
            let branch = hold_writer(&session).await;
            assert!(prompt.as_mut().now_or_never().is_none() && session.is_streaming());
            branch.send(()).expect("release branch");
            if !change_before_lookup {
                let lookup = hold_writer(&session).await;
                assert!(prompt.as_mut().now_or_never().is_none());
                lookup.send(()).expect("release lookup");
            }
            session.set_thinking_level(Low).await.expect("lower");
            if restore {
                session.set_thinking_level(High).await.expect("restore");
            }
            let Ok(PromptOutcome::Started(run)) = bounded(&session, prompt).await else {
                panic!("prompt rejected")
            };
            bounded(&session, run.outcome()).await.expect("outcome");
            bounded(&session, workers.join()).await;
            let entries = support::entries_from(&session, start).await;
            let recorded = entries
                .iter()
                .filter_map(|entry| entry["thinkingLevel"].as_str())
                .collect::<Vec<_>>();
            let expected = if restore {
                vec!["low", "high"]
            } else {
                vec!["low"]
            };
            assert_eq!(recorded, expected, "each change is recorded once");
            session.close().await;
        }
    }
}

async fn thinking_startup(cut: ThinkingCut) {
    use ovo_ai::types::model::ModelThinkingLevel;
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let sources = Arc::new(TestSources::default());
    let workers = Arc::new(Workers::default());
    let cleanup = Arc::new(NavigationWorker::default());
    let spawner: Arc<dyn ovo_agent::Spawn> = if cut == ThinkingCut::Before {
        workers.clone()
    } else {
        cleanup.clone()
    };
    let (session, prefix) =
        resume_with_high_thinking(temp.path(), &faux, spawner, sources.clone()).await;
    let path = session.session_file().expect("file");
    let mut journal = Journal::new(&session).await;
    assert_eq!(
        session.thinking_level(),
        ModelThinkingLevel::High,
        "explicit thinking selection"
    );
    assert_eq!(
        journal.seed.last().expect("prior selection")["thinkingLevel"],
        "off",
        "saved thinking"
    );
    let events = session.subscribe();
    let mut prompt = Box::pin(session.prompt("start".into(), PromptOptions::default()));
    if cut == ThinkingCut::Before {
        let branch = hold_writer(&session).await;
        assert!(
            prompt.as_mut().now_or_never().is_none() && session.is_streaming(),
            "initial branch read"
        );
        branch.send(()).expect("release branch");
        let lookup = hold_writer(&session).await;
        assert!(prompt.as_mut().now_or_never().is_none(), "thinking lookup");
        let abort = session.abort();
        tokio::pin!(abort);
        assert!(
            abort.as_mut().now_or_never().is_none(),
            "abort skipped lookup"
        );
        lookup.send(()).expect("release lookup");
        let Ok(PromptOutcome::Started(run)) = bounded(&session, prompt).await else {
            panic!("cancelled startup")
        };
        bounded(&session, abort).await;
        bounded(&session, run.outcome())
            .await
            .expect("cancelled outcome");
        bounded(&session, workers.join()).await;
    } else {
        let (entered, release) = sources.append.arm();
        tokio::select! {
            ()=await_dispatch(entered)=>{},
            _=&mut prompt=>panic!("thinking append skipped")
        }
        drop(prompt);
        let mut worker = cleanup
            .0
            .lock()
            .expect("cleanup")
            .take()
            .expect("startup worker");
        assert!(
            worker.as_mut().now_or_never().is_none(),
            "cleanup finished before thinking reply"
        );
        let abort = session.abort();
        tokio::pin!(abort);
        assert!(
            abort.as_mut().now_or_never().is_none(),
            "settled before thinking reply"
        );
        if cut == ThinkingCut::Failure {
            block_append(&path).await;
        }
        release.send(()).expect("resume append");
        bounded(&session, worker).await;
        bounded(&session, abort).await;
        if cut == ThinkingCut::Failure {
            let preflight = || {
                let Some(Err(ovo_harness::PromptError::Persist(ovo_harness::WriteError::Append(
                    error,
                )))) = session
                    .prompt("next".into(), PromptOptions::default())
                    .now_or_never()
                else {
                    panic!("thinking error missing at preflight")
                };
                error
            };
            assert!(
                Arc::ptr_eq(&preflight(), &preflight()),
                "same sticky thinking error"
            );
            assert_eq!(
                tokio::fs::read_to_string(path.with_extension("original"))
                    .await
                    .expect("seed"),
                prefix,
                "seed bytes"
            );
        } else {
            journal
                .expected
                .push(serde_json::json!({"type":"thinking_level_change","thinkingLevel":"high"}));
        }
    }
    assert!(
        !session.is_streaming() && !session.is_compacting(),
        "thinking startup still owns the session"
    );
    let settled = settlements(events).await;
    if cut == ThinkingCut::Before {
        assert_settled(&settled, true);
    } else {
        assert!(settled.is_empty(), "dropped startup emitted AgentSettled");
    }
    assert_eq!(
        faux.state.lock().expect("provider").call_count,
        0,
        "thinking provider calls"
    );
    journal.barrier(&session, true).await;
    session.close().await;
    if cut != ThinkingCut::Failure {
        journal.reopen(&session).await;
    }
}

#[tokio::test(start_paused = true)]
async fn startup_persist_failure_blocks_dispatch() {
    for shell in [false, true] {
        let temp = tempfile::tempdir().expect("tempdir");
        let workers = Arc::new(Workers::default());
        let faux = provider();
        faux.set_responses(vec![text_message("unreachable")]);
        let session = if shell {
            let gate = Arc::new(Gate::default());
            gate.release.cancel();
            scripted(
                temp.path(),
                super::models_with(&faux),
                gate,
                workers.clone(),
                Arc::new(TestSources::default()),
            )
            .await
        } else {
            resume_with_high_thinking(temp.path(), &faux, workers.clone(), Arc::default())
                .await
                .0
        };
        let path = session.session_file().expect("file");
        block_append(&path).await;
        let release = hold_writer(&session).await;
        let mut prompt = Box::pin(support::prompt_run(&session, "start".into(), vec![]));
        assert!(prompt.as_mut().now_or_never().is_none() && session.is_streaming());
        if shell {
            session
                .execute_bash("shell".into(), ovo_harness::BashExecutionOptions::default())
                .await
                .expect("deferred shell");
            assert!(session.has_pending_bash_messages());
        }
        release.send(()).expect("release lookup");
        let mut run = prompt.await;
        let events = super::collect(&mut run).await;
        assert!(matches!(
            run.outcome().await,
            Err(ovo_harness::PromptError::Persist(_))
        ));
        assert_eq!(faux.state.lock().expect("provider").call_count, 0);
        assert_settled(&events, false);
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, SessionEvent::MessageStart { .. }))
        );
        let (missing_turn, missing_shells) = session.take_history_failures();
        assert_eq!(missing_turn.is_some(), !shell);
        assert_eq!(missing_shells, u64::from(shell));
        workers.join().await;
        session.close().await;
    }
}

#[tokio::test(start_paused = true)]
async fn checkpoint_reply_wins_after_enqueue() {
    for fail in [false, true] {
        let scenario = Scenario::new().await;
        let session = &scenario.session;
        scenario.faux.set_responses(vec![
            FauxResponseStep::Message(Box::new(super::error_message("prompt is too long"))),
            text_message("summary"),
            text_message("prefix"),
        ]);
        let (mut run, post_run) = scenario.held().await;
        let (edit, resume) = scenario.sources.append.arm();
        post_run.release();
        await_dispatch(edit).await;
        let (checkpoint, release) = scenario.sources.append.arm();
        resume.send(()).expect("finish edit");
        await_dispatch(checkpoint).await;
        let abort = session.abort();
        tokio::pin!(abort);
        assert!(abort.as_mut().now_or_never().is_none());
        if fail {
            block_append(&session.session_file().expect("file")).await;
        }
        release.send(()).expect("finish checkpoint");
        bounded(session, abort).await;
        let events = super::collect(&mut run).await;
        let ends: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                SessionEvent::CompactionEnd {
                    result,
                    aborted,
                    will_retry,
                    error_message,
                    ..
                } => Some((
                    result.is_some(),
                    *aborted,
                    *will_retry,
                    error_message.is_some(),
                )),
                _ => None,
            })
            .collect();
        assert_eq!(ends, [(!fail, false, false, fail)]);
        if fail {
            assert!(matches!(
                run.outcome().await,
                Err(ovo_harness::PromptError::Persist(_))
            ));
        } else {
            run.outcome().await.expect("checkpoint");
            check_projection(session).await;
        }
        assert_settled(&events, true);
        scenario.workers.join().await;
        session.close().await;
    }
}

async fn failed_checkpoint() {
    let scenario = Scenario::new().await;
    let session = &scenario.session;
    let path = session.session_file().expect("file");
    scenario
        .faux
        .set_responses(vec![text_message("summary"), text_message("prefix")]);
    let (entered, release) = scenario.sources.append.arm();
    let mut run = session.compact(None).await;
    await_dispatch(entered).await;
    let abort = session.abort();
    tokio::pin!(abort);
    assert!(
        abort.as_mut().now_or_never().is_none(),
        "must finish the write"
    );
    block_append(&path).await;
    release.send(()).expect("writer release");
    bounded(session, abort).await;
    let events = bounded(session, run.by_ref().collect::<Vec<_>>()).await;
    assert!(
        matches!(
            bounded(session, run.outcome()).await,
            Err(ovo_harness::CompactError::Persist(
                ovo_harness::WriteError::Append(_)
            ))
        ),
        "expected append error"
    );
    assert!(
        matches!(
            events.last(),
            Some(SessionEvent::CompactionEnd {
                aborted: false,
                result: None,
                error_message: Some(_),
                ..
            })
        ),
        "cancel masked write error {events:?}"
    );
    assert!(
        matches!(
            session
                .prompt("next".into(), PromptOptions::default())
                .await,
            Err(ovo_harness::PromptError::Persist(
                ovo_harness::WriteError::Append(_)
            ))
        ),
        "lost sticky error"
    );
    bounded(session, scenario.workers.join()).await;
    session.close().await;
}

async fn dispatched_summary(navigate: bool, discard: bool) {
    let scenario = Scenario::new().await;
    let session = &scenario.session;
    let mut journal = Journal::new(session).await;
    let target = journal.seed[1]["id"].as_str().expect("target").to_owned();
    scenario
        .faux
        .set_responses(vec![text_message("summary"), text_message("prefix")]);
    let (entered, release) = scenario.sources.append.arm();
    let run = if navigate {
        let mut options = NavigateTreeOptions::default();
        options.summarize = true;
        Run::Navigate(session.navigate_tree(&target, options).await)
    } else {
        Run::Compact(session.compact(None).await)
    };
    await_dispatch(entered).await;
    let close = session.close();
    tokio::pin!(close);
    let retained = if discard {
        drop(run);
        assert!(
            close.as_mut().now_or_never().is_none(),
            "close skipped dispatched append"
        );
        None
    } else {
        Some(run)
    };
    release.send(()).expect("writer release");
    if navigate {
        let summary = match retained {
            Some(Run::Navigate(run)) => {
                let result = bounded(session, run.outcome()).await.expect("navigation");
                assert!(
                    !result.cancelled && !result.aborted,
                    "dispatched navigation"
                );
                result.summary_entry.expect("branch")["summary"].clone()
            }
            None => Value::from(format!(
                "{}summary",
                include_str!("../../assets/prompts/branch-summary-preamble.txt")
            )),
            _ => panic!("navigation"),
        };
        journal
            .expected
            .push(serde_json::json!({"type":"branch_summary","summary":summary,"parentId":target}));
    } else if let Some(Run::Compact(run)) = retained {
        bounded(session, run.outcome()).await.expect("checkpoint");
    }
    if !discard {
        journal.barrier(session, true).await;
    }
    bounded(session, close).await;
    bounded(session, scenario.workers.join()).await;
    if !navigate {
        journal.drain();
        assert_eq!(
            journal.expected[0]["summary"],
            "summary\n\n---\n\n**Turn Context (split turn):**\n\nprefix",
            "committed checkpoint"
        );
    }
    journal.reopen(session).await;
}

async fn old_handle(session: &AgentSession, workers: &Workers) -> ovo_harness::CompactionRun {
    let old = session.compact(None).await;
    session.abort().await;
    workers.join().await;
    old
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
        super::models_with(&faux),
        gate.clone(),
        workers.clone(),
        super::sources(),
    )
    .await;
    let mut journal = Journal::new(&session).await;
    let old = if order.is_empty() {
        Some(old_handle(&session, &workers).await)
    } else {
        None
    };
    let mut model = Model::new(&session, &gate, &faux);
    let mut post_run = Some(workers.hold_after(1));
    let mut sub = Some(session.subscribe());
    let mut run = support::prompt_run(&session, "start".to_owned(), vec![]).await;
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
        if matches!(event, SessionEvent::AgentEnd { .. }) && observed + 1 < gap {
            post_run.take().expect("first end").release();
        }
        if matches!(event, SessionEvent::AgentSettled { .. }) {
            model.phase = Phase::Settled;
        }
        journal.drain();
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
    drop(old);
    model.post_run = post_run;
    model.run = Some(Run::Prompt(run));
    let check_fifo = model.phase == Phase::Streaming
        && !order.iter().any(|cmd| {
            matches!(
                cmd,
                Command::Compact
                    | Command::Abort
                    | Command::Close
                    | Command::Reopen
                    | Command::Drop
                    | Command::CancelOutcome
            )
        });
    if observed > 0 {
        journal
            .barrier(&session, model.phase == Phase::Settled)
            .await;
    }
    for (index, &command) in order.iter().enumerate() {
        model.command(command, index).await;
        if command == Command::Reopen {
            journal.reopen(&session).await;
        }
        if model.phase != Phase::Closed {
            journal
                .barrier(&session, model.phase == Phase::Settled)
                .await;
        }
        if model.phase == Phase::Closed {
            break;
        }
    }
    if let Some(hold) = model.post_run.take() {
        hold.release();
    }
    gate.release.cancel();
    if matches!(model.phase, Phase::Navigating | Phase::Compacting) {
        bounded(&session, session.abort()).await;
    }
    drop(sub);
    let mut delivered = Vec::new();
    if let Some(Run::Prompt(mut run)) = model.run.take() {
        while let Some(event) = bounded(&session, run.next()).await {
            journal.drain();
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
    }
    bounded(&session, workers.join()).await;
    let starts = gate.starts.load(Ordering::Relaxed);
    assert_eq!(
        gate.exits.load(Ordering::Relaxed),
        starts,
        "worker leak {order:?} at gap {gap}"
    );
    if check_fifo {
        model.steering.extend(model.follow_up);
        delivered.retain(|text| text != "start");
        assert_eq!(delivered, model.steering, "FIFO {order:?} at gap {gap}");
        assert_eq!(starts, 1 + batch, "executor entries {order:?} at gap {gap}");
    }
    if model.phase != Phase::Closed {
        journal.barrier(&session, true).await;
        bounded(&session, session.close()).await;
    }
    journal.reopen(&session).await;
    observed
}

#[derive(Default)]
struct Credentials {
    store: InMemoryCredentialStore,
    hold: Mutex<Option<oneshot::Receiver<()>>>,
}

impl CredentialStore for Credentials {
    fn read<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<Option<Credential>, AuthError>> {
        Box::pin(async move {
            let hold = self.hold.lock().expect("auth").take();
            if let Some(release) = hold {
                release.await.expect("auth release");
            }
            self.store.read(id).await
        })
    }

    fn list(&self) -> BoxFuture<'_, Result<Vec<CredentialInfo>, AuthError>> {
        self.store.list()
    }

    fn mutate<'a>(
        &'a self,
        id: &'a str,
        f: CredentialMutation,
    ) -> BoxFuture<'a, Result<Option<Credential>, AuthError>> {
        self.store.mutate(id, f)
    }

    fn delete<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<(), AuthError>> {
        self.store.delete(id)
    }
}

async fn auth_preflight(action: Command, streaming_input: bool) {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let credentials = Arc::new(Credentials::default());
    let mut options = super::CreateModelsOptions::default();
    options.credentials = Some(credentials.clone());
    let models = super::create_models(options);
    models.set_provider(faux.provider.clone());
    let gate = Arc::new(Gate::default());
    let workers = Arc::new(Workers::default());
    let session = scripted(
        temp.path(),
        models,
        gate.clone(),
        workers.clone(),
        super::sources(),
    )
    .await;
    let mut events = session.subscribe();
    let (release, hold) = oneshot::channel();
    *credentials.hold.lock().expect("auth") = Some(hold);
    let input = if streaming_input {
        streaming(Command::Steer)
    } else {
        PromptOptions::default()
    };
    let mut prompt = Box::pin(session.prompt("start".into(), input));
    assert!(
        prompt.as_mut().now_or_never().is_none(),
        "auth did not block"
    );
    assert!(
        credentials.hold.lock().expect("auth").is_none(),
        "credential read was not reached"
    );
    assert!(!session.is_streaming(), "active before auth");
    let active = if streaming_input {
        let hold = workers.hold_after(0);
        let run = support::prompt_run(&session, "first".into(), vec![]).await;
        Some((hold, run))
    } else {
        None
    };
    let stop = async {
        if action == Command::Close {
            session.close().await;
        } else {
            session.abort().await;
        }
    };
    tokio::pin!(stop);
    let compact = match action {
        Command::Close | Command::Abort => {
            if streaming_input {
                assert!(stop.as_mut().now_or_never().is_none(), "cleanup not held");
            } else {
                bounded(&session, &mut stop).await;
            }
            None
        }
        Command::Compact => Some((
            workers.hold_after(0),
            bounded(&session, session.compact(None)).await,
        )),
        _ => panic!("action"),
    };
    release.send(()).expect("release auth");
    let Err(error) = bounded(&session, prompt).await else {
        panic!("preflight must not activate or queue")
    };
    if action == Command::Close {
        assert!(
            matches!(
                error,
                ovo_harness::PromptError::Persist(ovo_harness::WriteError::Closed)
            ),
            "close must win during auth"
        );
    } else {
        assert!(
            matches!(error, ovo_harness::PromptError::Cancelled),
            "auth interrupted by {action:?}"
        );
        assert_eq!(
            error.to_string(),
            "Prompt cancelled",
            "cancelled prompt display"
        );
    }
    assert_eq!(
        gate.starts.load(Ordering::Relaxed),
        0,
        "preflight started tool"
    );
    assert!(
        events.next().now_or_never().is_none(),
        "preflight emitted events"
    );
    assert_eq!(session.pending_message_count(), 0, "late queue entry");
    if let Some((hold, run)) = active {
        hold.release();
        bounded(&session, stop).await;
        bounded(&session, run.outcome())
            .await
            .expect("aborted active");
        bounded(&session, workers.join()).await;
    }
    if let Some((hold, run)) = compact {
        drop(run);
        hold.release();
        bounded(&session, workers.join()).await;
    }
    if action != Command::Close {
        session.close().await;
    }
}

async fn navigation_before_worker_poll(summarize: bool, cancel: bool) {
    let scenario = Scenario::new().await;
    let session = &scenario.session;
    let workers = &scenario.workers;
    scenario.faux.set_responses(vec![text_message("branch")]);

    let initial = support::entries_from(session, 0).await;
    let target = initial[1]["id"].as_str().expect("assistant");
    let leaf = support::leaf_id(session).await;
    let hold = workers.hold_after(0);
    let mut options = NavigateTreeOptions::default();
    options.summarize = summarize;
    let run = bounded(session, session.navigate_tree(target, options)).await;
    let abort = session.abort();
    tokio::pin!(abort);
    if cancel {
        assert!(
            abort.as_mut().now_or_never().is_none(),
            "abort skipped navigation"
        );
    }
    hold.release();
    if cancel {
        bounded(session, abort).await;
    }
    let result = bounded(session, run.outcome()).await.expect("navigation");
    assert_eq!(
        (result.cancelled, result.aborted),
        (cancel, cancel),
        "summarize={summarize}"
    );
    let entries = support::entries_from(session, initial.len()).await;
    let after = support::leaf_id(session).await;
    if summarize && !cancel {
        let summary = result.summary_entry.expect("summary");
        assert_eq!(summary["parentId"], target, "summary target");
        assert_eq!(summary["type"], "branch_summary", "summary type");
        assert_eq!(after, summary["id"], "new leaf");
        assert_eq!(
            entries,
            [Value::Object(summary)],
            "exactly one branch summary"
        );
    } else {
        assert!(result.summary_entry.is_none(), "unexpected branch summary");
        assert_eq!(entries, Vec::<Value>::new(), "unexpected navigation write");
        assert_eq!(
            after,
            if cancel { leaf } else { Value::from(target) },
            "leaf after navigation"
        );
    }
    bounded(session, workers.join()).await;
    session.close().await;
}

/// A model switch while the navigation worker is queued must move the
/// branch-summary context budget to the new model's window: with the stale
/// one-token budget of the replaced 16385-window model the seeded branch
/// fits nowhere and navigation persists "No content to summarize" without
/// a single provider call.
#[tokio::test(start_paused = true)]
async fn branch_summary_budget_follows_model_switch_while_held() {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![text_message("branch")]);
    let sources: Arc<dyn Sources> = Arc::new(TestSources::default());
    let workers = Arc::new(Workers::default());
    let store = ovo_session::SessionStore::new(temp.path().join("agent"), sources.clone());
    let manager = seeded_manager(&store, temp.path());
    let mut options = scripted_options(
        temp.path(),
        super::models_with(&faux),
        Arc::new(Shell),
        workers.clone(),
        sources,
    );
    let mut limited = faux.get_model().clone();
    limited.id = "limited".into();
    limited.context_window = 16_385;
    options.model = Some(limited);
    let session = Arc::new(AgentSession::new(options, manager).await.expect("session"));

    let entries = support::entries_from(&session, 0).await;
    let target = entries[1]["id"].as_str().expect("assistant").to_owned();
    let hold = workers.hold_after(0);
    let mut options = NavigateTreeOptions::default();
    options.summarize = true;
    let run = bounded(&session, session.navigate_tree(&target, options)).await;
    bounded(&session, session.set_model("faux", "faux-1"))
        .await
        .expect("switch");
    hold.release();
    let result = bounded(&session, run.outcome()).await.expect("navigation");
    assert!(!result.cancelled, "navigation must not cancel");
    assert_eq!(
        faux.state.lock().expect("faux").call_count,
        1,
        "exactly the summary call"
    );
    let summary = result.summary_entry.expect("summary");
    assert_eq!(summary["type"], "branch_summary", "summary type");
    let text = summary["summary"].as_str().expect("summary text");
    assert!(text.contains("branch"), "summary body: {text}");
    assert!(
        !text.contains("No content to summarize"),
        "stale budget must not gate the branch: {text}"
    );
    bounded(&session, workers.join()).await;
    session.close().await;
}

async fn cancel_during_navigation_read(closing: bool) {
    let scenario = Scenario::new().await;
    let session = &scenario.session;

    let entries = support::entries_from(session, 0).await;
    let assistant = entries[1]["id"].as_str().expect("assistant");
    session
        .navigate_tree(assistant, NavigateTreeOptions::default())
        .await
        .outcome()
        .await
        .expect("select assistant");
    let leaf = support::leaf_id(session).await;
    assert_eq!(leaf, assistant, "current assistant");
    let target = if closing {
        target(session).await
    } else {
        assistant.to_owned()
    };
    let pause = Pause::default();
    let (entered, release) = pause.arm();
    let read = session.read_session(move |_| pause.hit());
    tokio::pin!(read);
    assert!(
        read.as_mut().now_or_never().is_none(),
        "writer did not pause"
    );
    entered.await.expect("writer paused");
    let navigation = session.navigate_tree(&target, NavigateTreeOptions::default());
    tokio::pin!(navigation);
    assert!(
        navigation.as_mut().now_or_never().is_none(),
        "navigation did not read"
    );
    let close = async {
        if closing {
            session.close().await;
        } else {
            session.abort().await;
        }
    };
    tokio::pin!(close);
    assert!(
        close.as_mut().now_or_never().is_none(),
        "close skipped navigation"
    );
    release.send(()).expect("writer release");
    read.await.expect("read");
    let run = bounded(session, navigation).await;
    let outcome = bounded(session, run.outcome()).await;
    if closing {
        assert!(
            matches!(
                outcome,
                Err(ovo_harness::NavigateTreeError::Persist(
                    ovo_harness::WriteError::Closed
                ))
            ),
            "navigation crossed close"
        );
    } else {
        let result = outcome.expect("cancelled navigation");
        assert!(
            result.cancelled && result.aborted && result.summary_entry.is_none(),
            "cancelled no-op navigation"
        );
        assert_eq!(
            support::leaf_id(session).await,
            leaf,
            "changed current leaf"
        );
    }
    bounded(session, close).await;
    if !closing {
        session.close().await;
    }
    bounded(session, scenario.workers.join()).await;
}

#[tokio::test(start_paused = true)]
async fn discarded_unpolled_compaction_worker_releases_slot() {
    #[derive(Default)]
    struct DiscardFirst(std::sync::atomic::AtomicBool);

    impl ovo_agent::Spawn for DiscardFirst {
        fn spawn(&self, task: BoxFuture<'static, ()>) {
            if self.0.swap(true, Ordering::Relaxed) {
                tokio::spawn(task);
            }
        }
    }

    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![
        text_message("answer"),
        text_message("summary"),
        text_message("prefix"),
    ]);
    let store = ovo_session::SessionStore::new(temp.path().join("agent"), super::sources());
    let options = scripted_options(
        temp.path(),
        super::models_with(&faux),
        Arc::new(Shell),
        Arc::new(DiscardFirst::default()),
        super::sources(),
    );
    let session = AgentSession::new(options, seeded_manager(&store, temp.path()))
        .await
        .expect("session");
    let leaf = support::leaf_id(&session).await;
    let mut run = session.compact(None).await;
    assert!(!session.is_compacting(), "discarded worker retained slot");
    assert_eq!(bounded(&session, run.next()).await, None);
    assert!(matches!(
        run.outcome().await,
        Err(ovo_harness::CompactError::Cancelled)
    ));
    let prompt = support::prompt_run(&session, "next".into(), vec![]).await;
    bounded(&session, prompt.outcome()).await.expect("prompt");
    let navigation = session
        .navigate_tree(
            leaf.as_str().expect("seeded leaf"),
            NavigateTreeOptions::default(),
        )
        .await;
    assert!(
        !bounded(&session, navigation.outcome())
            .await
            .expect("navigation")
            .cancelled
    );
    let compact = session.compact(None).await;
    bounded(&session, compact.outcome()).await.expect("compact");
    session.close().await;
}

async fn cancel_compact(before_poll: bool) {
    let scenario = Scenario::new().await;
    let session = &scenario.session;
    let workers = &scenario.workers;
    let entered = Arc::new(Notify::new());
    let response = if before_poll {
        text_message("unexpected checkpoint")
    } else {
        waiting_step(tools(1, 1), entered.clone())
    };
    scenario
        .faux
        .set_responses(vec![response, text_message("prefix")]);

    let count = support::entry_count(session).await;
    let hold = before_poll.then(|| workers.hold_after(0));
    let mut run = bounded(session, session.compact(None)).await;
    if !before_poll {
        bounded(session, entered.notified()).await;
    }
    let cancel = session.abort();
    tokio::pin!(cancel);
    assert!(
        cancel.as_mut().now_or_never().is_none(),
        "abort skipped compact"
    );
    if let Some(hold) = hold {
        hold.release();
    }
    bounded(session, cancel).await;
    let events = bounded(session, run.by_ref().collect::<Vec<_>>()).await;
    let result = bounded(session, run.outcome()).await;
    assert!(
        matches!(result, Err(ovo_harness::CompactError::Cancelled)),
        "{result:?}"
    );
    assert!(
        matches!(
            events.as_slice(),
            [
                SessionEvent::CompactionStart { .. },
                SessionEvent::CompactionEnd {
                    aborted: true,
                    result: None,
                    ..
                }
            ]
        ),
        "expected one aborted compaction end"
    );
    assert_eq!(
        support::entry_count(session).await,
        count,
        "cancelled compact wrote checkpoint"
    );
    bounded(session, workers.join()).await;
    session.close().await;
}

async fn competing_compacts(close: bool) {
    let scenario = Scenario::new().await;
    let session = &scenario.session;
    let workers = &scenario.workers;
    let entered = Arc::new(Notify::new());
    scenario.faux.set_responses(vec![
        text_message("finish"),
        waiting_step(tools(1, 1), entered.clone()),
        text_message("prefix"),
    ]);

    let mut hold = workers.hold_after(1);
    let prompt = support::prompt_run(session, "start".into(), vec![]).await;
    bounded(session, &mut hold.entered).await.expect("post-run");
    bounded(session, workers.join_driver()).await;
    let first = session.compact(None);
    let second = session.compact(None);
    tokio::pin!(first, second);
    assert!(
        first.as_mut().now_or_never().is_none(),
        "first compact skipped prompt"
    );
    assert!(
        second.as_mut().now_or_never().is_none(),
        "second compact skipped prompt"
    );
    let closing = session.close();
    tokio::pin!(closing);
    if close {
        assert!(
            closing.as_mut().now_or_never().is_none(),
            "close skipped prompt"
        );
    }
    hold.release();
    bounded(session, prompt.outcome()).await.expect("prompt");
    let one = bounded(session, first).await;
    if close {
        bounded(session, closing).await;
        let two = bounded(session, second).await;
        for run in [one, two] {
            assert!(
                matches!(
                    bounded(session, run.outcome()).await,
                    Err(ovo_harness::CompactError::Persist(
                        ovo_harness::WriteError::Closed
                    ))
                ),
                "waiting compact crossed close"
            );
        }
    } else {
        bounded(session, entered.notified()).await;
        assert!(
            second.as_mut().now_or_never().is_none(),
            "two concurrent compact claims"
        );
        assert!(
            matches!(
                bounded(session, one.outcome()).await,
                Err(ovo_harness::CompactError::Cancelled)
            ),
            "prior compact survived supersession"
        );
        let two = bounded(session, second).await;
        assert!(
            session.is_compacting(),
            "first compact retired second claim"
        );
        bounded(session, session.abort()).await;
        assert!(
            matches!(
                bounded(session, two.outcome()).await,
                Err(ovo_harness::CompactError::Cancelled)
            ),
            "second compact lost cancellation"
        );
        session.close().await;
    }
    bounded(session, workers.join()).await;
}

async fn retry_cancellation() {
    let scenario = Scenario::new().await;
    let session = &scenario.session;
    let workers = &scenario.workers;
    scenario.faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(faux_assistant_message_with(
            Vec::new(),
            &FauxMessageOptions {
                stop_reason: Some(ovo_ai::types::content::StopReason::Error),
                error_message: Some("529 overloaded_error: Overloaded".to_owned()),
                ..FauxMessageOptions::default()
            },
        ))),
        FauxResponseStep::Message(Box::new(tools(1, 1))),
    ]);

    let mut run = support::prompt_run(session, "retry".into(), vec![]).await;
    while !matches!(
        bounded(session, run.next()).await.expect("retry"),
        SessionEvent::AutoRetryStart { .. }
    ) {}
    bounded(session, session.abort()).await;
    let rest = bounded(session, run.by_ref().collect::<Vec<_>>()).await;
    assert_settled(&rest, true);
    assert!(rest.iter().any(|event| matches!(event, SessionEvent::AutoRetryEnd{success:false,final_error:Some(error),..} if error == "Retry cancelled")), "missing retry cancellation");
    bounded(session, run.outcome()).await.expect("outcome");
    bounded(session, workers.join()).await;
    assert_eq!(
        scenario.faux.state.lock().expect("provider").call_count,
        1,
        "retry reached provider"
    );
    assert_eq!(
        scenario.gate.starts.load(Ordering::Relaxed),
        0,
        "retry started tool"
    );
    session.close().await;
}

async fn startup(action: Command) {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    faux.set_responses(vec![
        FauxResponseStep::Message(Box::new(tools(1, 2))),
        text_message("done"),
    ]);
    let gate = Arc::new(Gate::default());
    let workers = Arc::new(Workers::default());
    let session = scripted(
        temp.path(),
        super::models_with(&faux),
        gate.clone(),
        workers.clone(),
        super::sources(),
    )
    .await;
    let pause = Pause::default();
    let (entered, release) = pause.arm();
    let read = session.read_session(move |_| pause.hit());
    tokio::pin!(read);
    assert!(
        read.as_mut().now_or_never().is_none(),
        "writer did not pause"
    );
    entered.await.expect("writer paused");
    let mut prompt = Box::pin(support::prompt_run(&session, "start".into(), vec![]));
    assert!(
        prompt.as_mut().now_or_never().is_none(),
        "startup did not read"
    );
    assert!(session.is_streaming(), "prompt did not claim session");
    if action == Command::Drop {
        drop(prompt);
        release.send(()).expect("writer release");
        read.await.expect("read");
        bounded(&session, workers.join()).await;
        assert!(
            !session.is_streaming(),
            "dropped startup still owns the session"
        );
        session.close().await;
        return;
    }
    let interrupt = async {
        match action {
            Command::Abort => session.abort().await,
            Command::Close => session.close().await,
            Command::Compact => {
                let run = session.compact(None).await;
                session.abort().await;
                drop(run);
            }
            _ => panic!("unexpected startup action"),
        }
    };
    tokio::pin!(interrupt);
    let cancelled = action != Command::Prompt;
    if cancelled {
        assert!(
            interrupt.as_mut().now_or_never().is_none(),
            "{action:?} skipped startup"
        );
    }
    release.send(()).expect("writer release");
    gate.release.cancel();
    read.await.expect("read");
    let mut run = bounded(&session, prompt).await;
    if cancelled {
        bounded(&session, interrupt).await;
    }
    let events = bounded(&session, run.by_ref().collect::<Vec<_>>()).await;
    bounded(&session, run.outcome()).await.expect("outcome");
    bounded(&session, workers.join()).await;
    assert_eq!(
        gate.starts.load(Ordering::Relaxed),
        if cancelled { 0 } else { 2 },
        "{action:?} at startup"
    );
    assert_settled(&events, cancelled);
    if action != Command::Close {
        session.close().await;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PromptCut {
    Spawn,
    FirstReply,
    Tool,
    SecondReply,
}

async fn overlap(cut: PromptCut, action: Command) {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let gate = Arc::new(Gate::default());
    let workers = Arc::new(Workers::default());
    let session = scripted(
        temp.path(),
        super::models_with(&faux),
        gate.clone(),
        workers.clone(),
        super::sources(),
    )
    .await;
    let entered = Arc::new(Notify::new());
    let reply = CancellationToken::new();
    let ready = entered.clone();
    let release = reply.clone();
    let late = FauxResponseStep::Factory(Box::new(move |_, _, _, _| {
        let release = release.clone();
        let ready = ready.clone();
        Box::pin(async move {
            ready.notify_one();
            release.cancelled().await;
            Ok(tools(2, 1))
        })
    }));
    let mut responses = vec![
        FauxResponseStep::Message(Box::new(tools(1, 1))),
        late,
        text_message("done"),
    ];
    if cut == PromptCut::FirstReply {
        responses.swap(0, 1);
    }
    faux.set_responses(responses);
    let old = old_handle(&session, &workers).await;
    let hold = (cut == PromptCut::Spawn).then(|| workers.hold_after(0));
    let mut journal = Journal::new(&session).await;
    let events = session.subscribe();
    let run = support::prompt_run(&session, "cancel".into(), vec![]).await;
    if matches!(cut, PromptCut::Tool | PromptCut::SecondReply) {
        bounded(&session, gate.entered.notified()).await;
    }
    if matches!(cut, PromptCut::FirstReply | PromptCut::SecondReply) {
        gate.release.cancel();
        bounded(&session, entered.notified()).await;
    }
    let starts = gate.starts.load(Ordering::Relaxed);
    drop(old);
    let interrupt = async {
        match action {
            Command::Prompt => run.outcome().await.expect("control outcome"),
            Command::Drop | Command::CancelOutcome => Run::Prompt(run).discard(action),
            Command::Abort => {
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
                tokio::join!(first, second);
                run.outcome().await.expect("cancelled outcome");
            }
            Command::Close => session.close().await,
            Command::Compact => drop(session.compact(None).await),
            _ => panic!("cancel action"),
        }
    };
    tokio::pin!(interrupt);
    let pending = interrupt.as_mut().now_or_never().is_none();
    assert_eq!(
        pending,
        !matches!(action, Command::Drop | Command::CancelOutcome),
        "{action:?} at {cut:?}"
    );
    if let Some(hold) = hold {
        hold.release();
    }
    gate.release.cancel();
    reply.cancel();
    if pending {
        bounded(&session, interrupt).await;
    }
    bounded(&session, workers.join()).await;
    let expected = if action == Command::Prompt { 2 } else { starts };
    assert_eq!(
        gate.starts.load(Ordering::Relaxed),
        expected,
        "late executor start after {action:?} at {cut:?}"
    );
    assert_eq!(
        gate.exits.load(Ordering::Relaxed),
        expected,
        "worker still active"
    );
    assert_settled(&settlements(events).await, action != Command::Prompt);
    if matches!(action, Command::Drop | Command::CancelOutcome) {
        journal.barrier(&session, true).await;
        faux.set_responses(vec![text_message("restart")]);
        let mut next = support::prompt_run(&session, "restart".into(), vec![]).await;
        assert_settled(
            &bounded(&session, next.by_ref().collect::<Vec<_>>()).await,
            false,
        );
        bounded(&session, next.outcome()).await.expect("restart");
        bounded(&session, workers.join()).await;
    }
    if action != Command::Close {
        journal.barrier(&session, true).await;
        session.close().await;
    }
    journal.reopen(&session).await;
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

pub(super) async fn hold_writer(session: &AgentSession) -> mpsc::Sender<()> {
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
struct NavigationWorker(Mutex<Option<BoxFuture<'static, ()>>>);

impl ovo_agent::Spawn for NavigationWorker {
    fn spawn(&self, task: BoxFuture<'static, ()>) {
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
        super::models_with(&faux),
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

pub(super) struct Scenario {
    pub(super) session: Arc<AgentSession>,
    gate: Arc<Gate>,
    workers: Arc<Workers>,
    sources: Arc<TestSources>,
    pub(super) faux: ovo_testkit::faux::FauxProvider,
    requests: Arc<Mutex<Vec<Value>>>,
    _temp: tempfile::TempDir,
}

impl Scenario {
    pub(super) async fn new() -> Self {
        let temp = tempfile::tempdir().expect("tempdir");
        let faux = provider();
        let requests = recorded_answers(&faux);
        let gate = Arc::new(Gate::default());
        gate.release.cancel();
        let sources = Arc::new(TestSources::default());
        let workers = Arc::new(Workers::default());
        let session = scripted(
            temp.path(),
            super::models_with(&faux),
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

    pub(super) async fn held(&self) -> (PromptRun, support::HeldTask) {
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

    pub(super) fn calls(&self) -> usize {
        self.faux.state.lock().expect("faux").call_count
    }
}

async fn settlements(mut events: ovo_harness::SessionEvents) -> Vec<SessionEvent> {
    events.close();
    events
        .filter(|e| futures::future::ready(matches!(e, SessionEvent::AgentSettled { .. })))
        .collect()
        .await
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
        Command::Steer => {
            session
                .steer(text, images, ovo_harness::InputSource::Interactive)
                .await
        }
        Command::FollowUp => {
            session
                .follow_up(text, images, ovo_harness::InputSource::Interactive)
                .await
        }
        _ => panic!("queue command"),
    };
    assert!(
        matches!(
            result,
            Ok(ovo_harness::QueueOutcome::Queued {
                expansion_error: None
            })
        ),
        "queue expansion"
    );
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
                for cancel in [
                    Command::Abort,
                    Command::Close,
                    Command::Drop,
                    Command::CancelOutcome,
                ] {
                    for gap in 0..=gaps {
                        queue_trace(cut, &[first], gap, Some(cancel)).await;
                    }
                }
            }
        }
    }
}

async fn queue_trace(cut: Cut, order: &[Command], gap: usize, cancel: Option<Command>) -> usize {
    let scenario = Scenario::new().await;
    let session = &scenario.session;
    let mut journal = Journal::new(session).await;
    let old = old_handle(session, &scenario.workers).await;
    let mut subscription = session.subscribe();
    let (mut run, post_run) = scenario.held().await;
    let mut events = vec![];
    let mut model = Model::new(session, &scenario.gate, &scenario.faux);
    let release: Box<dyn FnOnce() + Send> = match cut {
        Cut::BeforePostRun => Box::new(move || post_run.release()),
        Cut::Flush => {
            let writer = scenario.flush(post_run).await;
            journal.shell("shell");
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
    if cancel.is_some() {
        for _ in 0..gap {
            events.push(run.next().await.expect("event before cancel"));
        }
    }
    drop(old);
    let idle = model.phase == Phase::Settled;
    if let Some(action @ (Command::Drop | Command::CancelOutcome)) = cancel {
        Run::Prompt(run).discard(action);
        release();
        scenario.workers.join().await;
        assert_eq!(
            scenario.calls(),
            1,
            "continued queued work after {action:?} during {cut:?}"
        );
        subscription.close();
        assert_settled(&subscription.collect::<Vec<_>>().await, true);
        journal.barrier(session, true).await;
        let mut restart = support::prompt_run(session, "restart".into(), vec![]).await;
        let restarted = super::collect(&mut restart).await;
        assert_settled(&restarted, false);
        restart.outcome().await.expect("restart");
        scenario.workers.join().await;
        journal.barrier(session, true).await;
        session.close().await;
        journal.reopen(session).await;
        return available;
    }
    if let Some(command) = cancel {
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
        journal.barrier(session, true).await;
        session.close().await;
    }
    journal.reopen(session).await;
    available
}

const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

fn limited_model(faux: &ovo_testkit::faux::FauxProvider) -> ovo_ai::types::model::Model {
    let mut limited = faux.get_model().clone();
    limited.id = "limited".into();
    limited.input_limits = Some(
        serde_json::from_value(serde_json::json!({
            "images": {"resize": {"maxBytes": 8}}
        }))
        .expect("image limits"),
    );
    limited
}

/// parity: EXT-COMPOSE
#[test]
fn extension_queue_selection() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(1)
        .enable_time()
        .build()
        .expect("runtime");
    for retire in [true, false] {
        runtime.block_on(queue_during_selection(retire));
    }
}

async fn queue_during_selection(retire: bool) {
    use ovo_harness::resources::{ResourceLoader, ResourceOptions};
    use ovo_harness::{InputSource, PromptError, QueueOutcome, WriteError};

    let temp = tempfile::tempdir().expect("temp");
    let cwd = temp.path();
    let agent = cwd.join("agent");
    let skill = agent.join("skills/demo/SKILL.md");
    std::fs::create_dir_all(skill.parent().expect("skill")).expect("directory");
    std::fs::write(skill, "---\nname: demo\ndescription: Demo.\n---\nBody").expect("skill");
    let sources = Arc::new(TestSources::default());
    let store = ovo_session::SessionStore::new(&agent, sources.clone());
    let faux = provider();
    let mut options = scripted_options(
        cwd,
        super::models_with(&faux),
        Arc::new(Shell),
        Arc::new(Workers::default()),
        sources,
    );
    options.model = Some(limited_model(&faux));
    options.resource_loader = ResourceLoader::load(
        ResourceOptions::new(cwd, &agent, cwd, false),
        &options.settings,
    );
    let session = AgentSession::new(options, seeded_manager(&store, cwd))
        .await
        .expect("session");
    let (open, gate) = oneshot::channel();
    let blocker = tokio::task::spawn_blocking(move || gate.blocking_recv());
    let mut steer = Box::pin(session.steer("/skill:demo".into(), vec![], InputSource::Rpc));
    let mut follow = Box::pin(session.follow_up("/skill:demo".into(), vec![], InputSource::Rpc));
    assert!(
        futures::poll!(&mut steer).is_pending(),
        "steer skipped skill read"
    );
    assert!(
        futures::poll!(&mut follow).is_pending(),
        "follow-up skipped skill read"
    );
    open.send(()).expect("release");
    blocker.await.expect("worker").expect("gate");
    if retire {
        session.close().await;
    } else {
        session.set_model("faux", "faux-1").await.expect("switch");
    }
    for (result, queue) in [
        (steer.await, session.steering_messages()),
        (follow.await, session.follow_up_messages()),
    ] {
        if retire {
            assert!(
                matches!(result, Err(PromptError::Persist(WriteError::Closed))),
                "{result:?}"
            );
            assert_eq!(queue, Vec::<String>::new(), "retired input enqueued");
        } else {
            assert!(
                matches!(
                    result,
                    Ok(QueueOutcome::Queued {
                        expansion_error: None
                    })
                ),
                "{result:?}"
            );
            assert!(
                matches!(queue.as_slice(), [body] if body.contains("Body")),
                "skill not expanded: {queue:?}"
            );
        }
    }
    if !retire {
        session.close().await;
    }
}

#[tokio::test(start_paused = true)]
async fn prompt_images_follow_selection_through_start_acknowledgement() {
    for switch_at_ack in [false, true] {
        let temp = tempfile::tempdir().expect("tempdir");
        let sources = Arc::new(TestSources::default());
        let store = ovo_session::SessionStore::new(temp.path().join("agent"), sources.clone());
        let manager = seeded_manager(&store, temp.path());
        let faux = provider();
        let requests = recorded_answers(&faux);
        let workers = Arc::new(Workers::default());
        let mut options = scripted_options(
            temp.path(),
            super::models_with(&faux),
            Arc::new(Shell),
            workers.clone(),
            sources,
        );
        options.model = Some(limited_model(&faux));
        let session = Arc::new(AgentSession::new(options, manager).await.expect("session"));
        let mut prompt = PromptOptions::default();
        prompt.images.push(image(PNG));
        let live = session.clone();
        let select = async move {
            live.set_model("faux", "faux-1").await.expect("switch");
            Ok(())
        };
        if switch_at_ack {
            prompt.on_started = Some(Box::pin(select));
        } else {
            select.await.expect("select before startup");
        }
        let Ok(PromptOutcome::Started(run)) = session.prompt("look".into(), prompt).await else {
            panic!("prompt rejected")
        };
        bounded(&session, run.outcome()).await.expect("outcome");
        bounded(&session, workers.join()).await;
        let messages = requests.lock().expect("requests")[0]["context"]["messages"].clone();
        let user = messages.as_array().expect("messages").last().expect("user");
        assert_eq!(user["content"][1]["data"], PNG);
        session.close().await;
    }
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
    session.set_steering_mode(mode).expect("save steering mode");
    session
        .set_follow_up_mode(mode)
        .expect("save follow-up mode");
    let duplicate = "queued-image";
    direct(session, command, duplicate.to_owned(), vec![image("AQ==")]).await;
    direct(session, command, duplicate.to_owned(), vec![image(PNG)]).await;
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
        serde_json::json!([{"type":"text","text":duplicate},{"type":"image","data":PNG,"mimeType":"image/png"}]),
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
