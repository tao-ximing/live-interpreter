// TechBridge desktop shell: hosts the UI (ui/) and the Python engine sidecar.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod sidecar;

use std::sync::Arc;

use serde_json::Value;
use sidecar::Sidecar;
use tauri::{Manager, RunEvent, State, WebviewWindow};

/// Start (or restart) the engine; resolves to `{port, token}` for the WebSocket.
#[tauri::command]
async fn start_engine(state: State<'_, Arc<Sidecar>>) -> Result<Value, String> {
    let sidecar = Arc::clone(&state);
    tauri::async_runtime::spawn_blocking(move || sidecar.start())
        .await
        .map_err(|e| format!("engine start task failed: {e}"))?
}

/// Keep the window out of screen shares and recordings (PLAN §5.4).
#[tauri::command]
fn set_capture_hidden(window: WebviewWindow, hidden: bool) -> Result<(), String> {
    capture_hidden(&window, hidden)
}

#[tauri::command]
fn set_always_on_top(window: WebviewWindow, on: bool) -> Result<(), String> {
    window.set_always_on_top(on).map_err(|e| e.to_string())
}

#[cfg(windows)]
fn capture_hidden(window: &WebviewWindow, hidden: bool) -> Result<(), String> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        SetWindowDisplayAffinity, WDA_EXCLUDEFROMCAPTURE, WDA_NONE,
    };
    let hwnd = window.hwnd().map_err(|e| e.to_string())?;
    let affinity = if hidden {
        WDA_EXCLUDEFROMCAPTURE
    } else {
        WDA_NONE
    };
    // SAFETY: `hwnd` is the live top-level window handle this process owns (from Tauri);
    // SetWindowDisplayAffinity only changes how the compositor captures it.
    let ok = unsafe { SetWindowDisplayAffinity(hwnd.0 as _, affinity) };
    if ok == 0 {
        Err("Windows refused to change the capture setting".into())
    } else {
        Ok(())
    }
}

#[cfg(not(windows))]
fn capture_hidden(_window: &WebviewWindow, _hidden: bool) -> Result<(), String> {
    Ok(())
}

fn main() {
    let sidecar = Arc::new(Sidecar::default());
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Arc::clone(&sidecar))
        .setup(|app| {
            if let Some(window) = app.get_webview_window("main") {
                // Best effort: older Windows builds lack WDA_EXCLUDEFROMCAPTURE.
                let _ = capture_hidden(&window, true);
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            start_engine,
            set_capture_hidden,
            set_always_on_top
        ])
        .build(tauri::generate_context!())
        .expect("TechBridge failed to initialise its window");
    app.run(move |_handle, event| {
        if let RunEvent::Exit = event {
            sidecar.stop();
        }
    });
}
