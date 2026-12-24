//! Typed commands exposed to the frontend over tauri-specta IPC.

use serde::Serialize;

/// Identity reported by the backend at startup.
#[derive(Serialize, specta::Type)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AppInfo {
    /// Product name from the app package metadata.
    pub name: String,
    /// Version from the app package metadata.
    pub version: String,
}

/// Returns the app name and version from the app package metadata.
#[expect(
    clippy::needless_pass_by_value,
    reason = "Tauri injects AppHandle by value into command signatures"
)]
#[tauri::command]
#[specta::specta]
pub(crate) fn app_info(app: tauri::AppHandle) -> AppInfo {
    let info = app.package_info();
    AppInfo {
        name: info.name.clone(),
        version: info.version.to_string(),
    }
}

/// Open the one agent session in a folder, streaming updates on `channel`.
#[tauri::command]
#[specta::specta]
pub(crate) async fn session_open(
    folder: String,
    channel: tauri::ipc::Channel<crate::session::SessionUpdate>,
    state: tauri::State<'_, crate::session::SessionHost>,
) -> Result<crate::session::SessionState, crate::session::SessionError> {
    state.open(std::path::PathBuf::from(folder), channel).await
}

/// Send a prompt to the open session.
#[tauri::command]
#[specta::specta]
pub(crate) async fn session_send(
    text: String,
    state: tauri::State<'_, crate::session::SessionHost>,
) -> Result<(), crate::session::SessionError> {
    state.send(text).await
}

/// Steer the active run of the open session.
#[tauri::command]
#[specta::specta]
pub(crate) async fn session_steer(
    text: String,
    state: tauri::State<'_, crate::session::SessionHost>,
) -> Result<(), crate::session::SessionError> {
    state.steer(text).await
}

/// Stop the active run of the open session.
#[tauri::command]
#[specta::specta]
pub(crate) async fn session_stop(
    state: tauri::State<'_, crate::session::SessionHost>,
) -> Result<(), crate::session::SessionError> {
    state.stop().await
}

/// Close the open session.
#[tauri::command]
#[specta::specta]
pub(crate) async fn session_close(
    state: tauri::State<'_, crate::session::SessionHost>,
) -> Result<(), crate::session::SessionError> {
    state.close().await
}

/// Read the open session's state.
#[tauri::command]
#[specta::specta]
pub(crate) async fn session_state(
    state: tauri::State<'_, crate::session::SessionHost>,
) -> Result<crate::session::SessionState, crate::session::SessionError> {
    Ok(state.state().await)
}
