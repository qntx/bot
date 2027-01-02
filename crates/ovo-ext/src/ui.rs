//! Interactive extension UI traits, non-interactive double, and prompt-depth wrapper.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use ovo_ai::provider::BoxFuture;

use crate::{ObservedEvent, RunnerBinding};

/// Notification severity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NotifyKind {
    /// Informational message.
    Info,
    /// Non-fatal warning.
    Warning,
    /// Error message.
    Error,
}

/// Preferred placement for an extension widget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WidgetPlacement {
    /// Render above the editor.
    AboveEditor,
    /// Render below the editor.
    BelowEditor,
}

/// Kind of interactive dialog tracked by prompt-depth observers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UiPromptKind {
    /// Option picker.
    Select,
    /// Yes/no confirmation.
    Confirm,
    /// Single-line text prompt.
    Input,
    /// Multi-line text editor.
    Editor,
}

/// Answer delivered to an interactive dialog waiter.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DialogAnswer {
    /// Text answer for `select`, `input`, or `editor`.
    Text(String),
    /// Boolean answer for `confirm`.
    Confirmed(bool),
}

/// Request payload for a `select` dialog.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SelectRequest {
    /// Dialog title.
    pub title: String,
    /// Choices presented to the user.
    pub options: Vec<String>,
    /// Optional timeout.
    pub timeout: Option<Duration>,
}

/// Request payload for a `confirm` dialog.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConfirmRequest {
    /// Dialog title.
    pub title: String,
    /// Confirmation prompt message.
    pub message: String,
    /// Optional timeout.
    pub timeout: Option<Duration>,
}

/// Request payload for an `input` dialog.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InputRequest {
    /// Dialog title.
    pub title: String,
    /// Optional placeholder text.
    pub placeholder: Option<String>,
    /// Optional timeout.
    pub timeout: Option<Duration>,
}

/// Request payload for an `editor` dialog.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EditorRequest {
    /// Dialog title.
    pub title: String,
    /// Optional prefilled buffer text.
    pub prefill: Option<String>,
}

/// Restricted UI surface passed to `project_trust` handlers.
pub trait TrustUi: Send + Sync {
    /// Whether an interactive UI is available.
    fn has_ui(&self) -> bool;

    /// Ask the user to confirm an action. Returns `None` when cancelled or unavailable.
    fn confirm(&self, req: ConfirmRequest) -> BoxFuture<'_, Option<bool>>;

    /// Show a non-blocking notification.
    fn notify(&self, message: String, kind: NotifyKind);
}

/// Full extension UI surface exposed through [`crate::ExtensionContext`].
pub trait ExtensionUi: TrustUi {
    /// Present a choice picker. Returns `None` when cancelled or unavailable.
    fn select(&self, req: SelectRequest) -> BoxFuture<'_, Option<String>>;

    /// Prompt for single-line text. Returns `None` when cancelled or unavailable.
    fn input(&self, req: InputRequest) -> BoxFuture<'_, Option<String>>;

    /// Prompt for multi-line text. Returns `None` when cancelled or unavailable.
    fn editor(&self, req: EditorRequest) -> BoxFuture<'_, Option<String>>;

    /// Set or clear a status entry.
    fn set_status(&self, key: String, text: Option<String>);

    /// Set or clear a widget block.
    fn set_widget(
        &self,
        key: String,
        lines: Option<Vec<String>>,
        placement: Option<WidgetPlacement>,
    );

    /// Update the window or terminal title.
    fn set_title(&self, title: String);

    /// Replace the editor draft text.
    fn set_editor_text(&self, text: String);
}

/// Non-interactive UI double used in `Mode::Print`, `Mode::Json`, and stale contexts.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopUi;

impl TrustUi for NoopUi {
    fn has_ui(&self) -> bool {
        false
    }

    fn confirm(&self, _req: ConfirmRequest) -> BoxFuture<'_, Option<bool>> {
        Box::pin(async { None })
    }

    fn notify(&self, _message: String, _kind: NotifyKind) {}
}

impl ExtensionUi for NoopUi {
    fn select(&self, _req: SelectRequest) -> BoxFuture<'_, Option<String>> {
        Box::pin(async { None })
    }

    fn input(&self, _req: InputRequest) -> BoxFuture<'_, Option<String>> {
        Box::pin(async { None })
    }

    fn editor(&self, _req: EditorRequest) -> BoxFuture<'_, Option<String>> {
        Box::pin(async { None })
    }

    fn set_status(&self, _key: String, _text: Option<String>) {}

    fn set_widget(
        &self,
        _key: String,
        _lines: Option<Vec<String>>,
        _placement: Option<WidgetPlacement>,
    ) {
    }

    fn set_title(&self, _title: String) {}

    fn set_editor_text(&self, _text: String) {}
}

struct PromptGuard {
    depth: Arc<AtomicUsize>,
    runner: RunnerBinding,
    kind: UiPromptKind,
}

impl PromptGuard {
    fn enter(depth: &Arc<AtomicUsize>, runner: &RunnerBinding, kind: UiPromptKind) -> Self {
        if depth.fetch_add(1, Ordering::AcqRel) == 0 {
            runner
                .current()
                .publish_observed(&ObservedEvent::UiPromptStart { kind });
        }
        Self {
            depth: Arc::clone(depth),
            runner: runner.clone(),
            kind,
        }
    }
}

impl Drop for PromptGuard {
    fn drop(&mut self) {
        if self.depth.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.runner
                .current()
                .publish_observed(&ObservedEvent::UiPromptEnd { kind: self.kind });
        }
    }
}

/// Decorates an interactive [`ExtensionUi`] to emit balanced prompt-depth
/// events (`0 -> 1` start, `1 -> 0` end) even when an inner dialog is dropped.
pub struct PromptDepthUi {
    inner: Arc<dyn ExtensionUi>,
    runner: RunnerBinding,
    depth: Arc<AtomicUsize>,
}

impl std::fmt::Debug for PromptDepthUi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PromptDepthUi")
            .field("has_ui", &self.inner.has_ui())
            .field("depth", &self.depth())
            .finish_non_exhaustive()
    }
}

impl PromptDepthUi {
    /// Wrap `inner` and publish prompt-depth transitions on `runner`.
    #[must_use]
    pub fn new(inner: Arc<dyn ExtensionUi>, runner: RunnerBinding) -> Self {
        Self {
            inner,
            runner,
            depth: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Current number of active overlapping dialogs.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.depth.load(Ordering::Acquire)
    }
}

impl TrustUi for PromptDepthUi {
    fn has_ui(&self) -> bool {
        self.inner.has_ui()
    }

    fn confirm(&self, req: ConfirmRequest) -> BoxFuture<'_, Option<bool>> {
        Box::pin(async move {
            if !self.inner.has_ui() {
                return None;
            }
            let _guard = PromptGuard::enter(&self.depth, &self.runner, UiPromptKind::Confirm);
            self.inner.confirm(req).await
        })
    }

    fn notify(&self, message: String, kind: NotifyKind) {
        if self.inner.has_ui() {
            self.inner.notify(message, kind);
        }
    }
}

impl ExtensionUi for PromptDepthUi {
    fn select(&self, req: SelectRequest) -> BoxFuture<'_, Option<String>> {
        Box::pin(async move {
            if !self.inner.has_ui() {
                return None;
            }
            let _guard = PromptGuard::enter(&self.depth, &self.runner, UiPromptKind::Select);
            self.inner.select(req).await
        })
    }

    fn input(&self, req: InputRequest) -> BoxFuture<'_, Option<String>> {
        Box::pin(async move {
            if !self.inner.has_ui() {
                return None;
            }
            let _guard = PromptGuard::enter(&self.depth, &self.runner, UiPromptKind::Input);
            self.inner.input(req).await
        })
    }

    fn editor(&self, req: EditorRequest) -> BoxFuture<'_, Option<String>> {
        Box::pin(async move {
            if !self.inner.has_ui() {
                return None;
            }
            let _guard = PromptGuard::enter(&self.depth, &self.runner, UiPromptKind::Editor);
            self.inner.editor(req).await
        })
    }

    fn set_status(&self, key: String, text: Option<String>) {
        if self.inner.has_ui() {
            self.inner.set_status(key, text);
        }
    }

    fn set_widget(
        &self,
        key: String,
        lines: Option<Vec<String>>,
        placement: Option<WidgetPlacement>,
    ) {
        if self.inner.has_ui() {
            self.inner.set_widget(key, lines, placement);
        }
    }

    fn set_title(&self, title: String) {
        if self.inner.has_ui() {
            self.inner.set_title(title);
        }
    }

    fn set_editor_text(&self, text: String) {
        if self.inner.has_ui() {
            self.inner.set_editor_text(text);
        }
    }
}
