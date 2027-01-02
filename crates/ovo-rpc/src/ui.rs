// Ported from earendil-works/pi packages/coding-agent/src/modes/rpc/rpc-mode.ts (MIT).
// Ported from earendil-works/pi packages/coding-agent/src/modes/rpc/rpc-types.ts (MIT).
//! RPC extension UI request hub, waiter registry, and wire payloads.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ovo_ai::provider::BoxFuture;
use ovo_ext::{
    ConfirmRequest, DialogAnswer, EditorRequest, ExtensionUi, InputRequest, NotifyKind,
    SelectRequest, TrustUi, WidgetPlacement,
};
use serde::Serialize;
use tokio::sync::{mpsc, oneshot, watch};

use crate::jsonl::JsonlEncoder;

/// Maximum number of concurrent interactive extension UI dialogs.
pub(crate) const MAX_IN_FLIGHT_UI: usize = 256;

/// Notification severity on the RPC extension UI wire format.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "lowercase")]
pub(crate) enum RpcNotifyType {
    Info,
    Warning,
    Error,
}

impl From<NotifyKind> for RpcNotifyType {
    fn from(kind: NotifyKind) -> Self {
        match kind {
            NotifyKind::Info => Self::Info,
            NotifyKind::Warning => Self::Warning,
            NotifyKind::Error => Self::Error,
        }
    }
}

/// Widget placement on the RPC extension UI wire format.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(rename_all = "camelCase")]
pub(crate) enum RpcWidgetPlacement {
    AboveEditor,
    BelowEditor,
}

impl From<WidgetPlacement> for RpcWidgetPlacement {
    fn from(placement: WidgetPlacement) -> Self {
        match placement {
            WidgetPlacement::AboveEditor => Self::AboveEditor,
            WidgetPlacement::BelowEditor => Self::BelowEditor,
        }
    }
}

/// Validated answer inside an inbound `extension_ui_response` record.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum RpcExtensionUiAnswer {
    Value(String),
    Confirmed(bool),
    Cancelled,
}

/// Validated inbound `extension_ui_response` record.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct RpcExtensionUiResponse {
    pub(crate) id: String,
    pub(crate) answer: RpcExtensionUiAnswer,
}

#[derive(Serialize)]
struct OutboundUiRequest {
    r#type: &'static str,
    id: String,
    #[serde(flatten)]
    request: RpcExtensionUiPayload,
}

#[derive(Serialize)]
#[serde(tag = "method")]
enum RpcExtensionUiPayload {
    #[serde(rename = "select")]
    Select {
        title: String,
        options: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        timeout: Option<u64>,
    },
    #[serde(rename = "confirm")]
    Confirm {
        title: String,
        message: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        timeout: Option<u64>,
    },
    #[serde(rename = "input")]
    Input {
        title: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        placeholder: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        timeout: Option<u64>,
    },
    #[serde(rename = "editor")]
    Editor {
        title: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        prefill: Option<String>,
    },
    #[serde(rename = "notify", rename_all = "camelCase")]
    Notify {
        message: String,
        notify_type: RpcNotifyType,
    },
    #[serde(rename = "setStatus", rename_all = "camelCase")]
    SetStatus {
        status_key: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        status_text: Option<String>,
    },
    #[serde(rename = "setWidget", rename_all = "camelCase")]
    SetWidget {
        widget_key: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        widget_lines: Option<Vec<String>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        widget_placement: Option<RpcWidgetPlacement>,
    },
    #[serde(rename = "setTitle")]
    SetTitle { title: String },
    #[serde(rename = "set_editor_text")]
    SetEditorText { text: String },
}

fn timeout_ms(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn encode_request(id: String, request: RpcExtensionUiPayload) -> Option<String> {
    JsonlEncoder::encode(&OutboundUiRequest {
        r#type: "extension_ui_request",
        id,
        request,
    })
    .ok()
}

struct UiInner {
    closed: bool,
    pending: HashMap<String, oneshot::Sender<Option<DialogAnswer>>>,
}

struct RpcUiState {
    inner: Mutex<UiInner>,
    closed_tx: watch::Sender<bool>,
    dialogs_tx: mpsc::Sender<String>,
    notices_tx: mpsc::Sender<String>,
}

impl RpcUiState {
    fn lock_inner(&self) -> std::sync::MutexGuard<'_, UiInner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

struct WaiterGuard {
    state: Arc<RpcUiState>,
    id: String,
}

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        self.state.lock_inner().pending.remove(&self.id);
    }
}

/// Outbound queue draining dialog requests ahead of fire-and-forget notices.
pub(crate) struct UiOutbound {
    dialogs_rx: mpsc::Receiver<String>,
    notices_rx: mpsc::Receiver<String>,
}

impl UiOutbound {
    pub(crate) async fn recv(&mut self) -> Option<String> {
        tokio::select! {
            biased;
            dialog = self.dialogs_rx.recv() => match dialog {
                Some(frame) => Some(frame),
                None => self.notices_rx.recv().await,
            },
            notice = self.notices_rx.recv() => match notice {
                Some(frame) => Some(frame),
                None => self.dialogs_rx.recv().await,
            },
        }
    }

    pub(crate) fn try_recv(&mut self) -> Option<String> {
        self.dialogs_rx
            .try_recv()
            .ok()
            .or_else(|| self.notices_rx.try_recv().ok())
    }
}

/// Host-side controller for matching responses and cancelling pending dialogs.
#[derive(Clone)]
pub(crate) struct RpcUiHost {
    state: Arc<RpcUiState>,
}

impl RpcUiHost {
    pub(crate) fn respond(&self, response: RpcExtensionUiResponse) {
        let sender = self.state.lock_inner().pending.remove(&response.id);
        let Some(sender) = sender else {
            return;
        };
        let answer = match response.answer {
            RpcExtensionUiAnswer::Value(value) => Some(DialogAnswer::Text(value)),
            RpcExtensionUiAnswer::Confirmed(confirmed) => Some(DialogAnswer::Confirmed(confirmed)),
            RpcExtensionUiAnswer::Cancelled => None,
        };
        drop(sender.send(answer));
    }

    /// Cancel all currently pending dialogs without closing future sessions.
    pub(crate) fn cancel_all(&self) {
        let drained = {
            let mut inner = self.state.lock_inner();
            std::mem::take(&mut inner.pending)
        };
        drop(drained);
    }

    /// Permanently close the UI bridge and cancel every pending dialog.
    pub(crate) fn close(&self) {
        let drained = {
            let mut inner = self.state.lock_inner();
            inner.closed = true;
            std::mem::take(&mut inner.pending)
        };
        self.state.closed_tx.send_replace(true);
        drop(drained);
    }
}

/// [`ExtensionUi`] implementation backed by the RPC stdin/stdout protocol.
pub(crate) struct RpcExtensionUi {
    state: Arc<RpcUiState>,
}

impl RpcExtensionUi {
    fn send_notice(&self, payload: RpcExtensionUiPayload) {
        if self.state.lock_inner().closed {
            return;
        }
        let id = uuid::Uuid::new_v4().to_string();
        let Some(frame) = encode_request(id, payload) else {
            return;
        };
        drop(self.state.notices_tx.try_send(frame));
    }

    async fn wait_for_permit(
        &self,
        closed_rx: &mut watch::Receiver<bool>,
        deadline: Option<&mut std::pin::Pin<Box<tokio::time::Sleep>>>,
    ) -> Option<mpsc::Permit<'_, String>> {
        match deadline {
            Some(sleep) => {
                tokio::select! {
                    biased;
                    _ = closed_rx.wait_for(|closed| *closed) => None,
                    () = sleep.as_mut() => None,
                    permit = self.state.dialogs_tx.reserve() => permit.ok(),
                }
            }
            None => {
                tokio::select! {
                    biased;
                    _ = closed_rx.wait_for(|closed| *closed) => None,
                    permit = self.state.dialogs_tx.reserve() => permit.ok(),
                }
            }
        }
    }

    async fn ask(
        &self,
        payload: RpcExtensionUiPayload,
        timeout: Option<Duration>,
    ) -> Option<DialogAnswer> {
        {
            let inner = self.state.lock_inner();
            if inner.closed || inner.pending.len() >= MAX_IN_FLIGHT_UI {
                return None;
            }
        }
        let id = uuid::Uuid::new_v4().to_string();
        let frame = encode_request(id.clone(), payload)?;
        let mut closed_rx = self.state.closed_tx.subscribe();
        let mut sleep = timeout.map(|duration| Box::pin(tokio::time::sleep(duration)));
        let permit = self.wait_for_permit(&mut closed_rx, sleep.as_mut()).await?;

        let (tx, rx) = oneshot::channel();
        {
            let mut inner = self.state.lock_inner();
            if inner.closed || inner.pending.len() >= MAX_IN_FLIGHT_UI {
                drop(permit);
                return None;
            }
            inner.pending.insert(id.clone(), tx);
        }
        let _guard = WaiterGuard {
            state: Arc::clone(&self.state),
            id,
        };
        permit.send(frame);

        match sleep {
            Some(deadline) => {
                tokio::select! {
                    biased;
                    () = deadline => None,
                    result = rx => result.ok().flatten(),
                }
            }
            None => rx.await.ok().flatten(),
        }
    }
}

impl TrustUi for RpcExtensionUi {
    fn has_ui(&self) -> bool {
        true
    }

    fn confirm(&self, req: ConfirmRequest) -> BoxFuture<'_, Option<bool>> {
        Box::pin(async move {
            let payload = RpcExtensionUiPayload::Confirm {
                title: req.title,
                message: req.message,
                timeout: req.timeout.map(timeout_ms),
            };
            match self.ask(payload, req.timeout).await {
                Some(DialogAnswer::Confirmed(confirmed)) => Some(confirmed),
                _ => None,
            }
        })
    }

    fn notify(&self, message: String, kind: NotifyKind) {
        self.send_notice(RpcExtensionUiPayload::Notify {
            message,
            notify_type: kind.into(),
        });
    }
}

impl ExtensionUi for RpcExtensionUi {
    fn select(&self, req: SelectRequest) -> BoxFuture<'_, Option<String>> {
        Box::pin(async move {
            let payload = RpcExtensionUiPayload::Select {
                title: req.title,
                options: req.options,
                timeout: req.timeout.map(timeout_ms),
            };
            match self.ask(payload, req.timeout).await {
                Some(DialogAnswer::Text(value)) => Some(value),
                _ => None,
            }
        })
    }

    fn input(&self, req: InputRequest) -> BoxFuture<'_, Option<String>> {
        Box::pin(async move {
            let payload = RpcExtensionUiPayload::Input {
                title: req.title,
                placeholder: req.placeholder,
                timeout: req.timeout.map(timeout_ms),
            };
            match self.ask(payload, req.timeout).await {
                Some(DialogAnswer::Text(value)) => Some(value),
                _ => None,
            }
        })
    }

    fn editor(&self, req: EditorRequest) -> BoxFuture<'_, Option<String>> {
        Box::pin(async move {
            let payload = RpcExtensionUiPayload::Editor {
                title: req.title,
                prefill: req.prefill,
            };
            match self.ask(payload, None).await {
                Some(DialogAnswer::Text(value)) => Some(value),
                _ => None,
            }
        })
    }

    fn set_status(&self, key: String, text: Option<String>) {
        self.send_notice(RpcExtensionUiPayload::SetStatus {
            status_key: key,
            status_text: text,
        });
    }

    fn set_widget(
        &self,
        key: String,
        lines: Option<Vec<String>>,
        placement: Option<WidgetPlacement>,
    ) {
        self.send_notice(RpcExtensionUiPayload::SetWidget {
            widget_key: key,
            widget_lines: lines,
            widget_placement: placement.map(Into::into),
        });
    }

    fn set_title(&self, title: String) {
        self.send_notice(RpcExtensionUiPayload::SetTitle { title });
    }

    fn set_editor_text(&self, text: String) {
        self.send_notice(RpcExtensionUiPayload::SetEditorText { text });
    }
}

/// Construct a fresh `(host, outbound, ui)` triple for one RPC session loop.
pub(crate) fn create_ui_bridge() -> (RpcUiHost, UiOutbound, Arc<dyn ExtensionUi>) {
    let (dialogs_tx, dialogs_rx) = mpsc::channel(MAX_IN_FLIGHT_UI);
    let (notices_tx, notices_rx) = mpsc::channel(MAX_IN_FLIGHT_UI);
    let (closed_tx, _closed_rx) = watch::channel(false);
    let state = Arc::new(RpcUiState {
        inner: Mutex::new(UiInner {
            closed: false,
            pending: HashMap::new(),
        }),
        closed_tx,
        dialogs_tx,
        notices_tx,
    });
    let host = RpcUiHost {
        state: Arc::clone(&state),
    };
    let outbound = UiOutbound {
        dialogs_rx,
        notices_rx,
    };
    let ui: Arc<dyn ExtensionUi> = Arc::new(RpcExtensionUi { state });
    (host, outbound, ui)
}
