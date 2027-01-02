use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use ovo_agent::{AgentTool, ToolCallRequest, ToolRun};
use ovo_ai::provider::BoxFuture;
use ovo_ai::types::tool::Tool;
use ovo_ext::{
    Command, Extension, ExtensionError, ExtensionEvent, ExtensionKind, Flag, FlagKind, Handler,
    InputAction, InputEvent, InputSource, Registrar, Runner, SessionStartEvent, SessionStartReason,
    Subscription, View,
};
use ovo_session::{NewSessionOptions, Session, SystemSources};
use proptest::prelude::*;
use serde_json::{Value, json};
use tokio::time::{self, Instant};

struct Factory<F> {
    id: String,
    kind: ExtensionKind,
    register: F,
}

impl<F> Extension for Factory<F>
where
    F: Fn(&mut Registrar) -> Result<(), ExtensionError> + Send + Sync,
{
    fn id(&self) -> &str {
        &self.id
    }

    fn kind(&self) -> ExtensionKind {
        self.kind
    }

    fn register<'a>(&'a self, r: &'a mut Registrar) -> BoxFuture<'a, Result<(), ExtensionError>> {
        Box::pin(async move {
            tokio::task::yield_now().await;
            (self.register)(r)
        })
    }
}

fn factory(
    id: &str,
    kind: ExtensionKind,
    register: impl Fn(&mut Registrar) -> Result<(), ExtensionError> + Send + Sync + 'static,
) -> Arc<dyn Extension> {
    Arc::new(Factory {
        id: id.into(),
        kind,
        register,
    })
}

fn flag(name: &str) -> Flag {
    Flag {
        name: name.into(),
        description: None,
        kind: FlagKind::Boolean(Some(true)),
    }
}

fn command(name: &str) -> Command {
    Command {
        name: name.into(),
        description: None,
        handler: Arc::new(|_, _| Box::pin(async { Ok(()) })),
    }
}

struct TestTool(Tool);

impl AgentTool for TestTool {
    fn tool(&self) -> &Tool {
        &self.0
    }
    fn label(&self) -> &str {
        &self.0.name
    }
    fn execute(&self, _: ToolCallRequest) -> ToolRun {
        panic!("registration must not execute tools")
    }
}

fn tool(schema: Value) -> Arc<dyn AgentTool> {
    let Value::Object(parameters) = schema else {
        panic!("expected a schema map")
    };
    Arc::new(TestTool(Tool {
        name: "search".into(),
        description: String::new(),
        parameters,
        constrained_sampling: None,
    }))
}

fn all(r: &mut Registrar) -> Result<(), ExtensionError> {
    r.register_tool(tool(json!({"type": "object"})))?;
    r.register_command(command("name"))?;
    r.register_flag(flag("verbose"))?;
    r.register_message_renderer("msg".into(), |_| View::Text("first".into()))?;
    r.register_entry_renderer("entry".into(), |_| View::Lines(vec![]))
}

#[tokio::test]
async fn registrar_transactions() {
    let failed = factory("broken", ExtensionKind::Linked, |r| {
        all(r)?;
        r.on(input(|_| panic!("failed subscription ran")));
        Err(ExtensionError::Failed)
    });
    let runner = Runner::load(vec![failed]).await;
    assert!(
        runner.tools().is_empty()
            && runner.commands().is_empty()
            && runner.message_renderers().is_empty()
            && runner.entry_renderers().is_empty(),
        "failed factory leaked declarations"
    );
    assert_eq!(send_input(&runner, "").await, Ok(InputAction::Continue));
    assert!(runner.flags().is_empty(), "failed factory leaked a flag");
    assert!(
        matches!(runner.diagnostics(), [ExtensionError::At { owner, event: "register", source }] if owner == "broken" && **source == ExtensionError::Failed),
        "missing registration diagnostic"
    );

    let first = factory("first", ExtensionKind::Linked, |r| {
        for schema in [
            json!({"type": "array"}),
            json!({"anyOf": [{"type": "object"}, {"type": "null"}]}),
            json!({}),
        ] {
            assert_eq!(
                r.register_tool(tool(schema)),
                Err(ExtensionError::InvalidSchema)
            );
        }
        assert_eq!(
            r.register_command(command("")),
            Err(ExtensionError::EmptyCommand)
        );
        all(r)?;
        r.register_command(command("other"))?;
        r.register_command(Command {
            description: Some("last".into()),
            ..command("name")
        })?;
        r.register_message_renderer("msg".into(), |_| View::Text("last".into()))
    });
    let second = factory("second", ExtensionKind::Builtin, all);
    let replaced = factory("replaced", ExtensionKind::Replaceable, |r| {
        all(r)?;
        r.on(input(|_| panic!("displaced subscription ran")));
        r.register_flag(flag("exclusive"))
    });
    let disabled = factory("disabled", ExtensionKind::Builtin, |_| {
        panic!("disabled factory ran")
    });
    let loaded =
        Runner::load_with_disabled(vec![replaced, second, first, disabled], &["disabled"]).await;
    assert_eq!(
        loaded
            .commands()
            .iter()
            .map(|c| (&*c.name, &*c.owner))
            .collect::<Vec<_>>(),
        [
            ("name:1", "first"),
            ("other", "first"),
            ("name:2", "second")
        ]
    );
    assert_eq!(
        loaded.commands()[0].value.description.as_deref(),
        Some("last")
    );
    assert_eq!(loaded.commands()[2].source, ExtensionKind::Builtin);
    assert!(
        matches!(loaded.flags(), [f] if f.owner == "first"),
        "flag collision"
    );
    assert!(
        matches!(loaded.tools(), [t] if t.owner == "first"),
        "tool collision"
    );
    assert_eq!(
        (loaded.message_renderers()[0].value)(&Value::Null),
        View::Text("last".into())
    );
    assert_eq!(
        (loaded.entry_renderers()[0].value)(&Value::Null),
        View::Lines(vec![])
    );
    assert_eq!(send_input(&loaded, "").await, Ok(InputAction::Continue));
    assert_eq!(loaded.diagnostics().len(), 2);
    assert!(
        loaded.diagnostics().iter().any(|error| matches!(error,
            ExtensionError::At { owner, source, .. }
                if owner == "replaced" && **source == ExtensionError::Replaced
        )),
        "missing replacement warning"
    );
    assert!(
        loaded.diagnostics().iter().any(|error| matches!(error,
            ExtensionError::At { owner, source, .. } if owner == "second" &&
                matches!(&**source, ExtensionError::ToolConflict { winner, name }
                    if winner == "first" && name == "search")
        )),
        "missing tool conflict"
    );
}

proptest! {
    #[test]
    fn registrar_replacement(
        order in Just(vec!["builtin", "optional"]).prop_shuffle(),
        collision in prop::sample::select(vec!["tool", "command", "flag", "none"]),
        failed in any::<bool>(),
    ) {
        let items = order.into_iter().map(|id| {
            if id == "optional" {
                return factory(id, ExtensionKind::Replaceable, all);
            }
            factory(id, ExtensionKind::Builtin, move |r| {
                match collision {
                    "tool" => r.register_tool(tool(json!({"type": "object"})))?,
                    "command" => r.register_command(command("name"))?,
                    "flag" => r.register_flag(flag("verbose"))?,
                    _ => r.register_command(command("verbose"))?,
                }
                if failed { Err(ExtensionError::Failed) } else { Ok(()) }
            })
        }).collect();
        let runtime = tokio::runtime::Builder::new_current_thread().build().expect("runtime");
        let loaded = runtime.block_on(Runner::load(items));
        let displaced = !failed && collision != "none";
        prop_assert_eq!(loaded.entry_renderers().is_empty(), displaced);
        prop_assert_eq!(loaded.diagnostics().len(), usize::from(failed || displaced));
    }

    #[test]
    fn registrar_suffixes(order in Just(vec!["a", "b", "literal", "failed"]).prop_shuffle(), duplicate in any::<bool>()) {
        let items = order.iter().map(|&id| factory(id, ExtensionKind::Linked, move |r| {
            r.register_command(command(if id == "literal" { "n:1" } else { "n" }))?;
            if duplicate && id == "a" { r.register_command(command("n:1"))?; }
            if id == "failed" { return Err(ExtensionError::Failed); }
            Ok(())
        })).collect();
        let runtime = tokio::runtime::Builder::new_current_thread().build().expect("runtime");
        let loaded = runtime.block_on(Runner::load(items));
        let owners = order.into_iter().filter(|id| *id != "failed").collect::<Vec<_>>();
        if duplicate {
            let mut names = loaded.commands().iter().map(|c| (c.value.name.as_str(), c.name.as_str())).collect::<Vec<_>>();
            names.sort_unstable();
            prop_assert_eq!(names, [("n", "n:1"), ("n", "n:2"), ("n:1", "n:1:1"), ("n:1", "n:1:2")]);
            return Ok(());
        }
        let expected = match owners.iter().position(|id| *id == "literal") {
            Some(0) => ["n:1","n:2","n:3"],
            Some(1) => ["n:1","n:1:2","n:2"],
            _ => ["n:1","n:2","n:1:2"],
        };
        prop_assert_eq!(loaded.commands().iter().map(|c| c.owner.as_str()).collect::<Vec<_>>(), owners);
        prop_assert_eq!(loaded.commands().iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), expected);
    }

    #[test]
    fn registrar_suffixes_match_smallest_available_oracle(
        batches in prop::collection::vec(
            prop::collection::vec(
                prop::sample::select(vec!["n", "n:1", "n:2", "n:3", "n:4", "n:1:1", "solo"]),
                1..=4,
            ),
            1..=12,
        )
    ) {
        let items = batches
            .iter()
            .enumerate()
            .map(|(fi, names)| {
                let names = names.clone();
                factory(&format!("f-{fi}"), ExtensionKind::Linked, move |r| {
                    for (ci, &name) in names.iter().enumerate() {
                        r.register_command(Command {
                            description: Some(format!("{fi}:{ci}")),
                            ..command(name)
                        })?;
                    }
                    Ok(())
                })
            })
            .collect();
        let runtime = tokio::runtime::Builder::new_current_thread().build().expect("runtime");
        let loaded = runtime.block_on(Runner::load(items));
        let expected = smallest_available_names(&batches);
        let actual = loaded
            .commands()
            .iter()
            .map(|c| {
                (
                    c.owner.clone(),
                    c.value.name.clone(),
                    c.name.clone(),
                    c.value.description.clone(),
                )
            })
            .collect::<Vec<_>>();
        prop_assert_eq!(actual, expected);
    }
}

fn smallest_available_names(
    batches: &[Vec<&str>],
) -> Vec<(String, String, String, Option<String>)> {
    let mut staged = Vec::<(String, &str, String)>::new();
    for (fi, batch) in batches.iter().enumerate() {
        let owner = format!("f-{fi}");
        let mut per_factory = Vec::<(&str, String)>::new();
        for (ci, &name) in batch.iter().enumerate() {
            let desc = format!("{fi}:{ci}");
            if let Some(slot) = per_factory.iter_mut().find(|(old, _)| *old == name) {
                slot.1 = desc;
            } else {
                per_factory.push((name, desc));
            }
        }
        for (name, desc) in per_factory {
            staged.push((owner.clone(), name, desc));
        }
    }
    let mut counts = HashMap::<&str, usize>::new();
    for (_, name, _) in &staged {
        *counts.entry(name).or_insert(0) += 1;
    }
    let mut used = HashSet::<String>::new();
    staged
        .into_iter()
        .map(|(owner, base, desc)| {
            let resolved = if counts[base] == 1 && !used.contains(base) {
                base.to_owned()
            } else {
                let start = if counts[base] == 1 { 2_usize } else { 1_usize };
                (start..=start + used.len())
                    .map(|k| format!("{base}:{k}"))
                    .find(|candidate| !used.contains(candidate))
                    .expect("pigeonhole free suffix")
            };
            used.insert(resolved.clone());
            (owner, base.to_owned(), resolved, Some(desc))
        })
        .collect()
}

#[tokio::test]
async fn registrar_suffixes_advance_past_occupied_literal_runs() {
    fn summary(runner: &Runner) -> Vec<(&str, &str, &str)> {
        runner
            .commands()
            .iter()
            .map(|c| (c.owner.as_str(), c.value.name.as_str(), c.name.as_str()))
            .collect()
    }

    let mut items = Vec::with_capacity(101);
    items.push(factory("literals", ExtensionKind::Linked, |r| {
        for i in 1..=100 {
            r.register_command(command(&format!("n:{i}")))?;
        }
        r.register_command(command("solo"))
    }));
    items.push(factory("dup-1", ExtensionKind::Linked, |r| {
        r.register_command(Command {
            description: Some("replaced".into()),
            ..command("n")
        })?;
        r.register_command(Command {
            description: Some("last".into()),
            ..command("n")
        })
    }));
    for i in 2..=100 {
        items.push(factory(&format!("dup-{i}"), ExtensionKind::Linked, |r| {
            r.register_command(command("n"))
        }));
    }
    let loaded = Runner::load(items).await;
    assert_eq!(loaded.commands().len(), 201);
    for i in 1..=100 {
        let cmd = &loaded.commands()[i - 1];
        let expected = format!("n:{i}");
        assert_eq!(
            (
                cmd.owner.as_str(),
                cmd.name.as_str(),
                cmd.value.name.as_str()
            ),
            ("literals", expected.as_str(), expected.as_str())
        );
    }
    assert_eq!(
        (
            loaded.commands()[100].name.as_str(),
            loaded.commands()[100].value.name.as_str()
        ),
        ("solo", "solo")
    );
    for i in 1..=100 {
        let cmd = &loaded.commands()[100 + i];
        assert_eq!(cmd.owner, format!("dup-{i}"));
        assert_eq!(cmd.name, format!("n:{}", 100 + i));
        assert_eq!(cmd.value.name, "n");
    }
    assert_eq!(
        loaded.commands()[101].value.description.as_deref(),
        Some("last")
    );

    let gapped = Runner::load(vec![
        factory("lit", ExtensionKind::Linked, |r| {
            r.register_command(command("n:1"))?;
            r.register_command(command("n:3"))
        }),
        factory("a", ExtensionKind::Linked, |r| {
            r.register_command(command("n"))
        }),
        factory("b", ExtensionKind::Linked, |r| {
            r.register_command(command("n"))
        }),
    ])
    .await;
    assert_eq!(
        summary(&gapped),
        [
            ("lit", "n:1", "n:1"),
            ("lit", "n:3", "n:3"),
            ("a", "n", "n:2"),
            ("b", "n", "n:4"),
        ]
    );

    let interleaved = Runner::load(vec![
        factory("f1", ExtensionKind::Linked, |r| {
            r.register_command(command("n:1"))?;
            r.register_command(command("unique-a"))
        }),
        factory("f2", ExtensionKind::Linked, |r| {
            r.register_command(command("n"))
        }),
        factory("f3", ExtensionKind::Linked, |r| {
            r.register_command(command("n:3"))
        }),
        factory("f4", ExtensionKind::Linked, |r| {
            r.register_command(command("n"))?;
            r.register_command(command("unique-b"))
        }),
    ])
    .await;
    assert_eq!(
        summary(&interleaved),
        [
            ("f1", "n:1", "n:1"),
            ("f1", "unique-a", "unique-a"),
            ("f2", "n", "n:2"),
            ("f3", "n:3", "n:3"),
            ("f4", "n", "n:4"),
            ("f4", "unique-b", "unique-b"),
        ]
    );
}

fn input(
    f: impl Fn(String) -> BoxFuture<'static, Result<String, ExtensionError>> + Send + Sync + 'static,
) -> Handler {
    Handler::Input(Box::new(move |event| {
        let fut = f(event.text);
        let images = event.images;
        Box::pin(async move {
            fut.await
                .map(|text| InputAction::Transform { text, images })
        })
    }))
}

fn edit(suffix: &'static str) -> Handler {
    input(move |mut text| {
        Box::pin(async move {
            tokio::task::yield_now().await;
            text.push_str(suffix);
            Ok(text)
        })
    })
}

fn decide(text: String) -> BoxFuture<'static, Result<String, ExtensionError>> {
    Box::pin(async move {
        match text.as_str() {
            "vetoab" => Err(ExtensionError::Veto),
            "failab" => Err(ExtensionError::Failed),
            "okab" => Ok(format!("{text}c")),
            _ => panic!("unexpected input order"),
        }
    })
}

async fn send_input(runner: &Runner, text: &str) -> Result<InputAction, ExtensionError> {
    runner
        .input(
            InputEvent {
                text: text.into(),
                images: Vec::new(),
                source: InputSource::Extension,
            },
            std::future::pending(),
        )
        .await
}

/// parity: EXT-COMPOSE
#[tokio::test]
async fn extension_input_actions() {
    let image = ovo_ai::types::content::ImageContent {
        data: "AA==".into(),
        mime_type: "image/png".into(),
    };
    let replacement = image.clone();
    let (next, delivered) = std::sync::mpsc::channel();
    let runner = Runner::load(vec![factory("actions", ExtensionKind::Linked, move |r| {
        let replacement = replacement.clone();
        r.on(Handler::Input(Box::new(move |event| {
            let action = match event.text.as_str() {
                "consume" => InputAction::Handled,
                "rewrite" => InputAction::Transform {
                    text: String::new(),
                    images: vec![],
                },
                "attach" => InputAction::Transform {
                    text: String::new(),
                    images: vec![replacement.clone()],
                },
                _ => panic!("unexpected input"),
            };
            Box::pin(std::future::ready(Ok(action)))
        })));
        let next = next.clone();
        r.on(Handler::Input(Box::new(move |event| {
            next.send(event).expect("record downstream input");
            Box::pin(std::future::ready(Ok(InputAction::Continue)))
        })));
        Ok(())
    })])
    .await;
    assert_eq!(
        send_input(&runner, "consume").await,
        Ok(InputAction::Handled)
    );
    assert_eq!(
        delivered.try_recv(),
        Err(std::sync::mpsc::TryRecvError::Empty)
    );
    for (text, images) in [("rewrite", vec![]), ("attach", vec![image])] {
        assert_eq!(
            send_input(&runner, text).await,
            Ok(InputAction::Transform {
                text: String::new(),
                images: images.clone(),
            })
        );
        assert_eq!(
            delivered.try_recv(),
            Ok(InputEvent {
                text: String::new(),
                images,
                source: InputSource::Extension,
            })
        );
    }
}

#[tokio::test(start_paused = true)]
async fn registrar_composition() {
    let first = factory("first", ExtensionKind::Linked, |r| {
        r.on(edit("a"));
        r.on(edit("b"));
        Ok(())
    });
    let second = factory("second", ExtensionKind::Builtin, |r| {
        r.on(input(decide));
        r.on(input(|text| {
            assert_eq!(text, "okabc");
            Box::pin(std::future::ready(Ok(text)))
        }));
        Ok(())
    });
    let runner = Runner::load(vec![second, first]).await;
    assert_eq!(
        send_input(&runner, "ok").await,
        Ok(InputAction::Transform {
            text: "okabc".into(),
            images: vec![]
        }),
        "chain edits"
    );
    for (input, expected) in [
        ("veto", ExtensionError::Veto),
        ("fail", ExtensionError::Failed),
    ] {
        let error = send_input(&runner, input).await.expect_err("reject input");
        assert!(
            !error.to_string().contains(&format!("{input}ab")),
            "input leaked"
        );
        assert!(
            matches!(error, ExtensionError::At { owner, event: "input", source } if owner == "second" && *source == expected),
            "wrong failure"
        );
    }
    deadline().await;
    notifications().await;
}

async fn deadline() {
    let pending = Arc::new(());
    let captured = Arc::clone(&pending);
    let slow = factory("slow", ExtensionKind::Linked, move |r| {
        let guard = Arc::clone(&captured);
        r.on(input(move |text| {
            let in_flight = Arc::clone(&guard);
            Box::pin(async move {
                let seconds = 30 + u64::from(text == "late");
                time::sleep(Duration::from_secs(seconds)).await;
                drop(in_flight);
                Ok(text)
            })
        }));
        r.on(input(|_| panic!("handler after timeout")));
        Ok(())
    });
    let runner = Runner::load(vec![slow]).await;
    let baseline = Arc::strong_count(&pending);
    for input in ["late", "exact"] {
        let start = Instant::now();
        let mut dispatch = std::pin::pin!(send_input(&runner, input));
        assert!(
            time::timeout(Duration::from_secs(29), &mut dispatch)
                .await
                .is_err(),
            "early result"
        );
        assert_eq!(Arc::strong_count(&pending), baseline + 1, "future pending");
        assert!(
            matches!(dispatch.await, Err(ExtensionError::At { source, .. }) if *source == ExtensionError::Timeout),
            "deadline"
        );
        assert_eq!(start.elapsed(), Duration::from_secs(30), "timeout instant");
        assert_eq!(Arc::strong_count(&pending), baseline, "future dropped");
    }
}

async fn notifications() {
    let later = Arc::new(OnceLock::<Subscription>::new());
    let remove = Arc::clone(&later);
    let calls = Arc::new(AtomicUsize::new(0));
    let initial = Arc::clone(&calls);
    let sender = factory("sender", ExtensionKind::Linked, move |r| {
        r.on(Handler::SessionStart(Box::new(|event, bus| {
            Box::pin(async move {
                bus.emit("ready", Value::from(event.header.id())).await;
                Ok(())
            })
        })));
        let before = Arc::clone(&initial);
        let handle = Arc::clone(&remove);
        r.on(Handler::Bus(
            "ready".into(),
            Box::new(move |_| {
                before.fetch_add(1, Ordering::Relaxed);
                let sub = handle.get().expect("listener");
                sub.unsubscribe();
                sub.unsubscribe();
                Box::pin(async { Err(ExtensionError::Failed) })
            }),
        ));
        Ok(())
    });
    let delivered = Arc::clone(&calls);
    let receiver = factory("receiver", ExtensionKind::Linked, move |r| {
        r.on(Handler::Bus(
            "other".into(),
            Box::new(|_| panic!("wrong channel")),
        ));
        let count = Arc::clone(&delivered);
        later
            .set(r.on(Handler::Bus(
                "ready".into(),
                Box::new(move |value| {
                    assert_eq!(value, "session", "bus payload");
                    assert_eq!(count.fetch_add(1, Ordering::Relaxed), 1, "delivery order");
                    Box::pin(async { Ok(()) })
                }),
            )))
            .expect("one subscription");
        Ok(())
    });
    let runner = Runner::load(vec![sender, receiver]).await;
    let errors = runner.notification_errors();
    let mut options = NewSessionOptions::default();
    options.id = Some("session".into());
    let session = Session::new("/", options, Arc::new(SystemSources)).expect("session");
    assert_eq!(calls.load(Ordering::Relaxed), 0, "no dispatch during load");
    runner
        .dispatch(ExtensionEvent::SessionStart(SessionStartEvent {
            header: session.header().clone(),
            reason: SessionStartReason::Startup,
            previous_session_file: None,
        }))
        .await;
    assert_eq!(
        calls.load(Ordering::Relaxed),
        2,
        "unsubscribe preserves snapshot"
    );
    assert!(
        matches!(errors.borrow().as_ref(), Some(ExtensionError::At { owner, event: "bus", .. }) if owner == "sender"),
        "isolated notification error"
    );
    for current in [&runner, &Runner::load(vec![]).await] {
        current
            .dispatch(ExtensionEvent::Bus("ready".into(), Value::Null))
            .await;
    }
    assert_eq!(
        calls.load(Ordering::Relaxed),
        3,
        "only the first listener remains on the original runner"
    );

    lifecycle_failure(&session).await;
}

async fn lifecycle_failure(session: &Session) {
    let failed = factory("broken", ExtensionKind::Linked, |r| {
        r.on(Handler::SessionStart(Box::new(|_, _| {
            Box::pin(std::future::ready(Err(ExtensionError::Failed)))
        })));
        Ok(())
    });
    let started = Arc::new(OnceLock::new());
    let observed = Arc::clone(&started);
    let later = factory("later", ExtensionKind::Linked, move |r| {
        let seen = Arc::clone(&observed);
        r.on(Handler::SessionStart(Box::new(move |event, _| {
            seen.set(event.header.id().to_owned()).expect("one start");
            Box::pin(std::future::ready(Ok(())))
        })));
        Ok(())
    });
    let runner = Runner::load(vec![failed, later]).await;
    let errors = runner.notification_errors();
    runner
        .dispatch(ExtensionEvent::SessionStart(SessionStartEvent {
            header: session.header().clone(),
            reason: SessionStartReason::Startup,
            previous_session_file: None,
        }))
        .await;
    assert_eq!(
        started.get().map(String::as_str),
        Some(session.header().id()),
        "later listener ran"
    );
    assert!(
        matches!(errors.borrow().as_ref(), Some(ExtensionError::At { owner, event: "session_start", source }) if owner == "broken" && **source == ExtensionError::Failed),
        "missing lifecycle failure"
    );
}

proptest! {
    #[test]
    fn registrar_order(order in Just(vec!["a", "b", "c", "discard"]).prop_shuffle()) {
        let items = order.iter().map(|&id| factory(id, ExtensionKind::Linked, move |r| {
            r.on(edit(id));
            if id == "discard" { return Err(ExtensionError::Failed); }
            Ok(())
        })).collect();
        let runtime = tokio::runtime::Builder::new_current_thread().enable_time().build().expect("runtime");
        let result = runtime.block_on(async {
            send_input(&Runner::load(items).await, "").await
        });
        let expected = order.concat().replace("discard", "");
        prop_assert_eq!(result, Ok(InputAction::Transform { text: expected, images: vec![] }));
    }
}

#[tokio::test]
async fn runner_input_headers_and_context_invariants() {
    use ovo_ai::types::content::TextOrBlocks;
    use ovo_ai::types::message::SystemMessage;
    use serde_json::Map;

    let empty = Runner::empty();
    let act = empty
        .input(
            InputEvent {
                text: "keep".into(),
                images: Vec::new(),
                source: InputSource::Interactive,
            },
            std::future::pending(),
        )
        .await
        .expect("empty input");
    assert_eq!(act, InputAction::Continue);
    assert_eq!(send_input(&empty, "keep").await, Ok(InputAction::Continue));

    // Finding 5: before_provider_headers keeps Value::Null tombstones and replaces case-insensitively.
    let hdr_runner = Runner::load(vec![factory("hdr", ExtensionKind::Linked, |r| {
        r.on(Handler::BeforeProviderHeaders(Box::new(null_model_header)));
        Ok(())
    })])
    .await;
    let mut initial = Map::new();
    initial.insert("X-Model-Default".into(), json!("1"));
    initial.insert("X-Keep".into(), json!("yes"));
    let merged = hdr_runner
        .before_provider_headers(initial)
        .await
        .expect("headers");
    assert_eq!(merged.get("x-model-default"), Some(&Value::Null));
    assert!(
        !merged.contains_key("X-Model-Default"),
        "stale casing survived: {merged:?}"
    );
    assert_eq!(merged.get("X-Keep"), Some(&json!("yes")));

    // Finding 3: transform_context hides System messages and re-attaches current System head.
    let saw_system = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let saw_sys = Arc::clone(&saw_system);
    let ctx_runner = Runner::load(vec![factory("ctx", ExtensionKind::Linked, move |r| {
        let saw_sys = Arc::clone(&saw_sys);
        r.on(Handler::Context(Box::new(move |msgs| {
            tail_context(msgs, &saw_sys)
        })));
        Ok(())
    })])
    .await;
    let transcript = vec![
        ovo_agent::AgentMessage::System(SystemMessage {
            content: TextOrBlocks::Text("SYS-HEAD".into()),
            sections: None,
            tools_added: None,
            tools_removed: None,
            timestamp: 0,
        }),
        ovo_agent::AgentMessage::User(ovo_ai::types::message::UserMessage {
            content: ovo_ai::types::content::TextOrBlocksWithImages::Text("u1".into()),
            timestamp: 1,
        }),
        ovo_agent::AgentMessage::User(ovo_ai::types::message::UserMessage {
            content: ovo_ai::types::content::TextOrBlocksWithImages::Text("u2".into()),
            timestamp: 2,
        }),
    ];
    let transformed = ctx_runner
        .transform_context(&transcript)
        .await
        .expect("context")
        .expect("modified");
    assert!(
        !saw_system.load(Ordering::SeqCst),
        "Handler::Context must not receive System messages"
    );
    assert!(
        matches!(
            transformed.first(),
            Some(ovo_agent::AgentMessage::System(sys))
                if matches!(&sys.content, TextOrBlocks::Text(t) if t == "SYS-HEAD")
        ),
        "missing leading SystemMessage after slice: {transformed:?}"
    );
}

type ExtResult<'a, T> = BoxFuture<'a, Result<T, ExtensionError>>;

fn null_model_header(
    mut headers: serde_json::Map<String, Value>,
) -> ExtResult<'static, serde_json::Map<String, Value>> {
    headers.insert("x-model-default".into(), Value::Null);
    Box::pin(async move { Ok(headers) })
}

fn tail_context<'a>(
    msgs: &'a [ovo_agent::AgentMessage],
    saw_sys: &std::sync::atomic::AtomicBool,
) -> ExtResult<'a, Option<Vec<ovo_agent::AgentMessage>>> {
    if msgs
        .iter()
        .any(|m| matches!(m, ovo_agent::AgentMessage::System(_)))
    {
        saw_sys.store(true, Ordering::SeqCst);
    }
    let tail = msgs.last().cloned().into_iter().collect();
    Box::pin(async move { Ok(Some(tail)) })
}

type ObservedFlags = Arc<std::sync::Mutex<Vec<(String, Option<ovo_ext::FlagValue>)>>>;

/// parity: EXT-FLAGS
#[tokio::test]
async fn extension_flag_resolution() {
    use ovo_ext::{FlagValue, PendingFlag, PendingFlagValue, RunnerBinding};

    let observed: ObservedFlags = Arc::default();
    let obs = Arc::clone(&observed);
    let primary = factory("primary", ExtensionKind::Linked, move |r| {
        register_primary_flags(r, &obs)
    });
    // Duplicate "shared" as string in a later extension must lose to primary's Boolean.
    let secondary = factory("secondary", ExtensionKind::Builtin, |r| {
        r.register_flag(Flag {
            name: "shared".into(),
            description: None,
            kind: FlagKind::String(Some("ignored".into())),
        })?;
        r.register_flag(Flag {
            name: "extra".into(),
            description: None,
            kind: FlagKind::String(Some("keep".into())),
        })
    });
    // Displaced because "strict" collides with primary.
    let replaceable = factory("replaceable", ExtensionKind::Replaceable, |r| {
        r.register_flag(Flag {
            name: "strict".into(),
            description: None,
            kind: FlagKind::String(Some("bad".into())),
        })?;
        r.register_flag(Flag {
            name: "only-replaceable".into(),
            description: None,
            kind: FlagKind::Boolean(Some(true)),
        })
    });
    let disabled = factory("disabled", ExtensionKind::Builtin, |r| {
        r.register_flag(Flag {
            name: "off".into(),
            description: None,
            kind: FlagKind::Boolean(Some(true)),
        })
    });
    let failed = factory("failed", ExtensionKind::Linked, |r| {
        r.register_flag(Flag {
            name: "broken".into(),
            description: None,
            kind: FlagKind::Boolean(Some(true)),
        })?;
        Err(ExtensionError::Failed)
    });

    let mut runner = Runner::load_with_disabled(
        vec![replaceable, secondary, primary, disabled, failed],
        &["disabled"],
    )
    .await;

    // Defaults seeded only from winning declarations; None defaults omitted.
    assert_eq!(runner.flag("strict"), Some(&FlagValue::Bool(false)));
    assert_eq!(runner.flag("label"), Some(&FlagValue::String("def".into())));
    assert_eq!(runner.flag("optional"), None);
    assert_eq!(runner.flag("shared"), None);
    assert_eq!(
        runner.flag("extra"),
        Some(&FlagValue::String("keep".into()))
    );
    assert_eq!(runner.flag("only-replaceable"), None);
    assert_eq!(runner.flag("off"), None);
    assert_eq!(runner.flag("broken"), None);

    let pending = |name: &str, value: PendingFlagValue| PendingFlag {
        name: name.into(),
        value,
    };

    assert_atomic_flag_errors(&mut runner);

    // Valid batch: boolean accepts Present or Value(_), string last-wins, primary kind wins.
    runner
        .resolve_flags(&[
            pending("strict", PendingFlagValue::Present),
            pending("shared", PendingFlagValue::Value("anything".into())),
            pending("label", PendingFlagValue::Value("first".into())),
            pending("label", PendingFlagValue::Value("second".into())),
        ])
        .expect("resolve");
    assert_eq!(runner.flag("strict"), Some(&FlagValue::Bool(true)));
    assert_eq!(runner.flag("shared"), Some(&FlagValue::Bool(true)));
    assert_eq!(
        runner.flag("label"),
        Some(&FlagValue::String("second".into()))
    );
    assert_eq!(runner.flag("optional"), None);
    assert_eq!(
        runner.flag("extra"),
        Some(&FlagValue::String("keep".into()))
    );

    runner
        .emit_session_start(&SessionStartEvent {
            header: Session::new("/", NewSessionOptions::default(), Arc::new(SystemSources))
                .expect("session")
                .header()
                .clone(),
            reason: SessionStartReason::Startup,
            previous_session_file: None,
        })
        .await;
    assert_eq!(
        *observed.lock().expect("obs"),
        vec![
            ("strict".into(), Some(FlagValue::Bool(true))),
            ("label".into(), Some(FlagValue::String("second".into()))),
            ("optional".into(), None),
            ("shared".into(), Some(FlagValue::Bool(true))),
        ]
    );

    // Reload preserves CLI overrides when matching flags remain registered.
    let binding = RunnerBinding::from(runner);
    let staged = binding.stage().await;
    assert_eq!(staged.flag("strict"), Some(&FlagValue::Bool(true)));
    assert_eq!(staged.flag("shared"), Some(&FlagValue::Bool(true)));
    assert_eq!(
        staged.flag("label"),
        Some(&FlagValue::String("second".into()))
    );
    assert_eq!(
        staged.flag("extra"),
        Some(&FlagValue::String("keep".into()))
    );
}

fn assert_atomic_flag_errors(runner: &mut Runner) {
    use ovo_ext::{FlagError, PendingFlag, PendingFlagValue};

    let pending = |name: &str, value: PendingFlagValue| PendingFlag {
        name: name.into(),
        value,
    };
    let snapshot = runner.flag_values().clone();
    let errs = runner
        .resolve_flags(&[
            pending("strict", PendingFlagValue::Present),
            pending("label", PendingFlagValue::Value("first".into())),
            pending("label", PendingFlagValue::Present),
            pending("only-replaceable", PendingFlagValue::Present),
            pending("off", PendingFlagValue::Present),
            pending("broken", PendingFlagValue::Present),
            pending("only-replaceable", PendingFlagValue::Present),
        ])
        .expect_err("expected errors");
    assert_eq!(
        runner.flag_values(),
        &snapshot,
        "flag resolution must be atomic on error"
    );
    assert_eq!(
        errs,
        vec![
            FlagError::MissingValue {
                name: "label".into(),
            },
            FlagError::Unknown {
                names: vec!["only-replaceable".into(), "off".into(), "broken".into()],
            },
        ],
        "expected missing value and deduplicated unknown flags"
    );
    assert_eq!(
        errs[0].to_string(),
        "Extension flag \"--label\" requires a value",
        "unexpected missing-value diagnostic"
    );
    assert_eq!(
        errs[1].to_string(),
        "Unknown options: --only-replaceable, --off, --broken",
        "unexpected plural unknown-flags diagnostic"
    );
    assert_eq!(
        FlagError::Unknown {
            names: vec!["solo".into()],
        }
        .to_string(),
        "Unknown option: --solo",
        "unexpected singular unknown-flag diagnostic"
    );
}

fn register_primary_flags(r: &mut Registrar, obs: &ObservedFlags) -> Result<(), ExtensionError> {
    r.register_flag(Flag {
        name: "strict".into(),
        description: Some("Enable strict checks".into()),
        kind: FlagKind::Boolean(Some(false)),
    })?;
    r.register_flag(Flag {
        name: "label".into(),
        description: None,
        kind: FlagKind::String(Some("def".into())),
    })?;
    r.register_flag(Flag {
        name: "optional".into(),
        description: None,
        kind: FlagKind::String(None),
    })?;
    r.register_flag(Flag {
        name: "shared".into(),
        description: None,
        kind: FlagKind::Boolean(None),
    })?;
    let obs = Arc::clone(obs);
    r.on(Handler::SessionStart(Box::new(move |_, bus| {
        let mut entries = obs.lock().expect("obs");
        for name in ["strict", "label", "optional", "shared"] {
            entries.push((name.into(), bus.flag(name).cloned()));
        }
        drop(entries);
        Box::pin(async { Ok(()) })
    })));
    Ok(())
}
