use std::sync::Arc;

use ovo_agent::{AgentTool, ToolCallRequest, ToolRun};
use ovo_ai::provider::BoxFuture;
use ovo_ai::types::tool::Tool;
use ovo_ext::{
    Command, Extension, ExtensionError, ExtensionKind, Flag, FlagKind, Registrar, Runner, View,
};
use proptest::prelude::*;
use serde_json::Value;

struct Factory<F> {
    id: &'static str,
    kind: ExtensionKind,
    register: F,
}

impl<F> Extension for Factory<F>
where
    F: Fn(&mut Registrar) -> Result<(), ExtensionError> + Send + Sync,
{
    fn id(&self) -> &str {
        self.id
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
    id: &'static str,
    kind: ExtensionKind,
    register: impl Fn(&mut Registrar) -> Result<(), ExtensionError> + Send + Sync + 'static,
) -> Arc<dyn Extension> {
    Arc::new(Factory { id, kind, register })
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
        handler: Arc::new(|_| Box::pin(async { Ok(()) })),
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

fn tool(kind: &str) -> Arc<dyn AgentTool> {
    Arc::new(TestTool(Tool {
        name: "search".into(),
        description: String::new(),
        parameters: std::iter::once(("type".into(), Value::from(kind))).collect(),
        constrained_sampling: None,
    }))
}

fn all(r: &mut Registrar) -> Result<(), ExtensionError> {
    r.register_tool(tool("object"))?;
    r.register_command(command("name"))?;
    r.register_flag(flag("verbose"))?;
    r.register_message_renderer("msg".into(), |_| View::Text("first".into()))?;
    r.register_entry_renderer("entry".into(), |_| View::Lines(vec![]))
}

#[tokio::test]
async fn registrar_transactions() {
    let failed = factory("broken", ExtensionKind::Linked, |r| {
        all(r)?;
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
    assert!(runner.flags().is_empty(), "failed factory leaked a flag");
    assert!(
        matches!(runner.diagnostics(), [ExtensionError::At { owner, event: "register", source }] if owner == "broken" && **source == ExtensionError::Failed),
        "missing registration diagnostic"
    );

    let first = factory("first", ExtensionKind::Linked, |r| {
        assert_eq!(
            r.register_tool(tool("array")),
            Err(ExtensionError::InvalidSchema)
        );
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
    assert_eq!(loaded.diagnostics().len(), 2);
    assert!(loaded.diagnostics().iter().any(|e| matches!(e, ExtensionError::At { owner, source, .. } if owner == "replaced" && **source == ExtensionError::Replaced)), "missing replacement warning");
    assert!(loaded.diagnostics().iter().any(|e| matches!(e, ExtensionError::At { owner, source, .. } if owner == "second" && matches!(**source, ExtensionError::ToolConflict { .. }))), "missing tool conflict");
}

proptest! {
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
}
