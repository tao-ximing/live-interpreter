//! The Python engine process (techbridge.engine.server).
//!
//! Packaged: `engine\engine.exe` next to the app executable — the PyInstaller one-folder
//! build shipped as the "engine" bundle resource (packaging/build.ps1).
//! Development: the repository's `.venv` Python running `-m techbridge.engine.server`
//! (repository root from `TECHBRIDGE_REPO`, else three levels above this crate).
//! The engine prints one `TECHBRIDGE_READY {"port":..,"token":..}` line; that JSON is handed
//! to the page, which then talks to the engine over the WebSocket directly.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Mutex};
use std::thread;
use std::time::Duration;

use serde_json::Value;

const READY_PREFIX: &str = "TECHBRIDGE_READY ";
const READY_TIMEOUT: Duration = Duration::from_secs(90);
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Default)]
pub struct Sidecar {
    child: Mutex<Option<Child>>,
}

fn app_data_dir() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("TechBridge")
}

fn engine_command() -> Result<Command, String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot locate the app: {e}"))?;
    let packaged = exe.with_file_name("engine").join("engine.exe");
    if packaged.exists() {
        return Ok(Command::new(packaged));
    }
    let repo = std::env::var_os("TECHBRIDGE_REPO")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.."));
    let python = repo.join(".venv").join("Scripts").join("python.exe");
    if !python.exists() {
        return Err(format!(
            "engine not found: no engine.exe and no {}",
            python.display()
        ));
    }
    let mut cmd = Command::new(python);
    cmd.args(["-m", "techbridge.engine.server"])
        .current_dir(repo);
    Ok(cmd)
}

impl Sidecar {
    /// (Re)start the engine and return its `{port, token}` once it is listening.
    pub fn start(&self) -> Result<Value, String> {
        self.stop();
        let mut cmd = engine_command()?;
        let log_dir = app_data_dir();
        std::fs::create_dir_all(&log_dir)
            .map_err(|e| format!("cannot create {}: {e}", log_dir.display()))?;
        let log = File::create(log_dir.join("engine.log"))
            .map_err(|e| format!("cannot open engine.log: {e}"))?;
        cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(log);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("cannot start the engine: {e}"))?;
        let stdout = child.stdout.take().ok_or("engine has no stdout")?;
        let (tx, rx) = mpsc::channel::<Value>();
        thread::spawn(move || {
            let mut ready_sent = false;
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if !ready_sent {
                    if let Some(json) = line.strip_prefix(READY_PREFIX) {
                        if let Ok(info) = serde_json::from_str::<Value>(json) {
                            ready_sent = tx.send(info).is_ok();
                        }
                    }
                }
                // keep draining so the engine never blocks on a full pipe
            }
        });
        *self.child.lock().map_err(|_| "engine state poisoned")? = Some(child);
        rx.recv_timeout(READY_TIMEOUT).map_err(|_| {
            self.stop();
            format!(
                "the engine did not start (see {})",
                log_dir.join("engine.log").display()
            )
        })
    }

    pub fn stop(&self) {
        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut child) = guard.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}
