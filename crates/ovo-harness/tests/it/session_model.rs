//! Public session traces under event backpressure.

use std::sync::Arc;
use std::time::Duration;

use futures::{FutureExt, Stream, StreamExt};
use ovo_harness::{AgentSession, NavigateTreeOptions, SessionEvent};
use ovo_testkit::faux::{
    FauxMessageOptions, FauxOptions, FauxTokenSize, faux_assistant_message_with, faux_provider,
    faux_text,
};
use tokio::sync::Notify;

use super::{compacting_runtime, provider, runtime, support, text_message, waiting_step};

async fn step(session: &AgentSession) {
    session.read_session(|_| ()).await.expect("writer fence");
    tokio::time::advance(Duration::from_millis(1)).await;
}

async fn bounded<T>(session: &AgentSession, future: impl Future<Output = T>) -> T {
    tokio::pin!(future);
    for _ in 0..4096 {
        if let Some(value) = future.as_mut().now_or_never() {
            return value;
        }
        step(session).await;
    }
    panic!("exceeded 4096 steps");
}

type Events = Box<dyn Stream<Item = SessionEvent> + Send + Unpin>;

async fn pressure(stop_prompt: bool, release_by_drop: bool) {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = faux_provider(FauxOptions {
        token_size: Some(FauxTokenSize {
            min: Some(1),
            max: Some(1),
        }),
        ..FauxOptions::default()
    })
    .expect("provider");
    faux.set_responses(vec![text_message(&"x".repeat(4 * 257))]);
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
    let first = stopped.next().await.expect("release one");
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
    let count = seen.iter().filter(|event| matches!(event, SessionEvent::MessageUpdate { assistant_message_event: ovo_ai::stream::AssistantMessageEvent::TextDelta { .. }, .. })).count();
    assert_eq!(count, 257, "each single-token delta delivered once");
    if reader.is_some() {
        assert_eq!(slow, seen, "both routes must agree");
    }
    session.close().await;
}

async fn summary_pressure(navigate: bool) {
    let temp = tempfile::tempdir().expect("tempdir");
    let faux = provider();
    let entered = Arc::new(Notify::new());
    faux.set_responses(vec![waiting_step(
        faux_assistant_message_with(vec![faux_text("held")], &FauxMessageOptions::default()),
        entered.clone(),
    )]);
    let session = compacting_runtime(temp.path(), &faux).await;
    let mut run: Events = if navigate {
        let target = session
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
            .expect("target");
        let mut options = NavigateTreeOptions::default();
        options.summarize = true;
        Box::new(session.navigate_tree(&target, options).await)
    } else {
        Box::new(session.compact(None).await)
    };
    bounded(&session, entered.notified()).await;
    for index in 0..257 {
        assert!(
            bounded(&session, session.steer(index.to_string(), Vec::new()))
                .await
                .is_none(),
            "steer expansion failed"
        );
    }
    bounded(&session, session.abort()).await;
    let mut expected = Vec::new();
    while let Some(event) = bounded(&session, run.next()).await {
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
    assert_eq!(expected.len(), 257, "missing queue update");
    session.close().await;
}

#[tokio::test(start_paused = true)]
async fn session_orders() {
    pressure(false, false).await;
    pressure(true, false).await;
    pressure(false, true).await;
    summary_pressure(false).await;
    summary_pressure(true).await;
}
