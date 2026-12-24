use std::sync::Arc;

use ovo_ai::provider::BoxFuture;
use ovo_ext::{Extension, ExtensionError, ExtensionKind, Flag, FlagKind, Registrar, Runner};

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

#[tokio::test]
async fn registrar_transactions() {
    let failed = factory("broken", ExtensionKind::Linked, |r| {
        r.register_flag(flag("discard"))?;
        Err(ExtensionError::Failed)
    });
    let runner = Runner::load(vec![failed]).await;
    assert!(runner.flags().is_empty(), "failed factory leaked a flag");
    assert!(
        matches!(runner.diagnostics(), [ExtensionError::At { owner, event: "register", source }] if owner == "broken" && **source == ExtensionError::Failed),
        "missing registration diagnostic"
    );
}
