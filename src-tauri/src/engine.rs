use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    os::windows::process::CommandExt,
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::Mutex,
    thread,
    time::Duration,
};
use tauri::{AppHandle, Emitter, Manager};

const CREATE_NO_WINDOW: u32 = 0x08000000;
const HF_REPO: &str = "alisharjeell/silent-whisper-v1";
const MODEL_BYTES: u64 = 570_074_673;

#[derive(Clone)]
struct RuntimePaths {
    code_dir: PathBuf,
    data_dir: PathBuf,
    models_dir: PathBuf,
    venv_dir: PathBuf,
}

#[derive(Default)]
pub struct Engine {
    child: Option<Child>,
    ready: bool,
    loaded: bool,
    loading: bool,
    replay: bool,
    onboarding: bool,
    needs_python: bool,
    downloading: bool,
    download_file: String,
    download_pct: u64,
    download_done: u64,
    download_total: u64,
    onboarding_error: Option<String>,
    pub mode: String,
    pub stopping: bool,
    pub generation: u64,
    failure: Option<String>,
}

pub type Shared = Mutex<Engine>;

fn locate(app: &AppHandle) -> Result<RuntimePaths, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    if let Some(repo) = exe
        .ancestors()
        .find(|dir| dir.join("lipreader/bridge.py").is_file())
    {
        let root = repo.to_path_buf();
        return Ok(RuntimePaths {
            code_dir: root.clone(),
            data_dir: root.clone(),
            models_dir: root.join("models"),
            venv_dir: root.join(".venv"),
        });
    }
    let res = app
        .path()
        .resource_dir()
        .map_err(|e| format!("Resource folder missing: {e}"))?;
    let data = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("App data folder unavailable: {e}"))?;
    // Tauri flattens "../lipreader/*" resources under "_up_/lipreader" or "lipreader"
    let code_dir = if res.join("lipreader/bridge.py").is_file() {
        res
    } else if res.join("_up_/lipreader/bridge.py").is_file() {
        res.join("_up_")
    } else {
        return Err("Silent Whisper runtime files are missing. Reinstall the app.".into());
    };
    Ok(RuntimePaths {
        code_dir,
        models_dir: data.join("models"),
        venv_dir: data.join(".venv"),
        data_dir: data,
    })
}

impl Engine {
    pub fn info(&self) -> Value {
        json!({
            "ready": self.ready,
            "loaded": self.loaded,
            "loading": self.loading,
            "replay": self.replay,
            "onboarding": self.onboarding,
            "needsPython": self.needs_python,
            "downloading": self.downloading,
            "downloadFile": self.download_file,
            "downloadPct": self.download_pct,
            "downloadDone": self.download_done,
            "downloadTotal": self.download_total,
            "onboardingError": self.onboarding_error,
            "repo": HF_REPO,
            "mode": self.mode,
            "stopping": self.stopping,
            "failure": self.failure
        })
    }

    fn write(&mut self, msg: Value) -> Result<(), String> {
        let pipe = self
            .child
            .as_mut()
            .and_then(|c| c.stdin.as_mut())
            .ok_or("Model offline")?;
        writeln!(pipe, "{msg}").map_err(|e| e.to_string())
    }

    pub fn install_models(&mut self) -> Result<(), String> {
        self.downloading = true;
        self.onboarding_error = None;
        self.write(json!({"action":"install_models"}))
    }

    pub fn start(
        &mut self,
        mode: &str,
        hwnd: isize,
        settings: &crate::Settings,
    ) -> Result<(), String> {
        if !self.ready || !self.mode.is_empty() {
            return Err("Wait for the model to be ready.".into());
        }
        if mode == "replay" && !self.replay {
            return Err("No local test.mp4 found".into());
        }
        self.write(json!({
            "action": "start",
            "mode": mode,
            "hwnd": hwnd,
            "whisper": settings.whisper,
            "camera": settings.camera,
            "vocabulary": settings.vocabulary,
            "unloadMinutes": settings.unload_minutes
        }))?;
        self.mode = mode.into();
        self.generation += 1;
        Ok(())
    }

    pub fn configure(&mut self, settings: &crate::Settings) -> Result<(), String> {
        if !self.ready {
            return Ok(());
        }
        self.write(json!({
            "action": "configure",
            "unloadMinutes": settings.unload_minutes,
            "camera": settings.camera
        }))
    }

    pub fn stop(&mut self) -> Result<(), String> {
        if !self.mode.is_empty() && !self.stopping {
            self.write(json!({"action":"stop"}))?;
            self.stopping = true;
        }
        Ok(())
    }

    pub fn correct(&mut self, text: &str) -> Result<(), String> {
        if !self.mode.is_empty() || text.trim().is_empty() || text.len() > 300 {
            return Err("Edit one short phrase after stopping your test.".into());
        }
        self.write(json!({"action":"correct", "text":text}))
    }

    pub fn shutdown(&mut self) {
        if let Some(mut child) = self.child.take() {
            drop(child.stdin.take());
            for _ in 0..25 {
                if let Ok(Some(_)) = child.try_wait() {
                    return;
                }
                thread::sleep(Duration::from_millis(40));
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

pub fn broadcast(app: &AppHandle, event: Value) {
    if event["type"] != "preview" {
        let _ = app.emit_to("notch", "engine", &event);
    }
    let _ = app.emit_to("main", "engine", &event);
}

fn receive(app: &AppHandle, event: Value) {
    let mut hide = None;
    let mut sync_prefs = false;
    {
        let shared = app.state::<Shared>();
        let mut engine = shared.lock().unwrap();
        match event["type"].as_str() {
            Some("onboarding") => {
                engine.onboarding = true;
                engine.needs_python = event["needsPython"].as_bool().unwrap_or(false);
                engine.downloading = false;
                engine.download_total = event["missingBytes"].as_u64().unwrap_or(MODEL_BYTES);
                engine.onboarding_error = None;
            }
            Some("download") => {
                engine.onboarding = true;
                engine.downloading = true;
                engine.onboarding_error = None;
                engine.download_file = event["file"].as_str().unwrap_or("").to_owned();
                engine.download_pct = event["pct"].as_u64().unwrap_or(0);
                engine.download_done = event["done"].as_u64().unwrap_or(0);
                engine.download_total = event["total"].as_u64().unwrap_or(engine.download_total);
            }
            Some("onboarding_error") => {
                engine.onboarding = true;
                engine.downloading = false;
                engine.onboarding_error = event["message"].as_str().map(str::to_owned);
            }
            Some("ready") => {
                sync_prefs = !engine.ready;
                engine.ready = true;
                engine.onboarding = false;
                engine.needs_python = false;
                engine.downloading = false;
                engine.onboarding_error = None;
                engine.loaded = event["loaded"].as_bool().unwrap_or(true);
                engine.loading = false;
                engine.replay = event["replay"].as_bool().unwrap_or(false);
            }
            Some("loading") => {
                engine.loading = true;
            }
            Some("unloaded") => {
                engine.loaded = false;
                engine.loading = false;
            }
            Some("done" | "offline") => {
                if event["type"] == "offline" {
                    engine.ready = false;
                    engine.loaded = false;
                    engine.loading = false;
                    engine.failure = event["message"].as_str().map(str::to_owned);
                }
                if engine.mode == "live" {
                    hide = Some(engine.generation);
                }
                engine.mode.clear();
                engine.stopping = false;
            }
            _ => {}
        }
    }
    if sync_prefs {
        let prefs = app
            .state::<Mutex<crate::Settings>>()
            .lock()
            .unwrap()
            .clone();
        let _ = app.state::<Shared>().lock().unwrap().configure(&prefs);
    }
    broadcast(app, event);
    if let Some(generation) = hide {
        let app = app.clone();
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(1300));
            let handle = app.clone();
            let _ = app.run_on_main_thread(move || {
                if handle.state::<Shared>().lock().unwrap().generation == generation {
                    crate::hide_notch(&handle);
                }
            });
        });
    }
}

fn spawn_bridge(app: &AppHandle, paths: &RuntimePaths, auto_install: bool) -> Result<(), String> {
    let local_dir = paths.data_dir.join(".local");
    let _ = fs::create_dir_all(&local_dir);
    let log = fs::File::create(local_dir.join("engine.log")).map_err(|e| e.to_string())?;
    let mut cmd = Command::new(paths.venv_dir.join("Scripts/python.exe"));
    cmd.args(["-u", "-m", "lipreader.bridge"])
        .current_dir(&paths.code_dir)
        .env("SILENT_WHISPER_MODELS_DIR", &paths.models_dir)
        .env("PYTHONPATH", &paths.code_dir)
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(log);
    let mut child = cmd
        .spawn()
        .map_err(|_| "Python runtime missing. Click Download & Set Up to install.".to_string())?;
    if auto_install {
        if let Some(pipe) = child.stdin.as_mut() {
            let _ = writeln!(pipe, "{{\"action\":\"install_models\"}}");
        }
    }
    let reader = BufReader::new(child.stdout.take().unwrap());
    app.state::<Shared>().lock().unwrap().child = Some(child);
    for line in reader.lines().map_while(Result::ok) {
        if let Ok(event) = serde_json::from_str(&line) {
            receive(app, event);
        }
    }
    Err("Decoder stopped. Check engine.log and restart the app.".into())
}

pub fn begin_install(app: AppHandle) -> Result<(), String> {
    let paths = locate(&app)?;
    let python = paths.venv_dir.join("Scripts/python.exe");
    if python.is_file() {
        let has_child = {
            let shared = app.state::<Shared>();
            let mut engine = shared.lock().unwrap();
            if engine.child.is_some() {
                return engine.install_models();
            }
            false
        };
        let _ = has_child;
        thread::spawn(move || {
            if let Err(message) = spawn_bridge(&app, &paths, true) {
                receive(&app, json!({"type":"offline","message":message}));
            }
        });
        return Ok(());
    }
    // Fresh installer PC: bootstrap Python 3.12 environment via uv, then pull models from HF.
    receive(
        &app,
        json!({
            "type": "download",
            "file": "Installing local Python runtime (uv sync)…",
            "done": 0,
            "total": MODEL_BYTES,
            "pct": 5
        }),
    );
    thread::spawn(move || {
        let _ = fs::create_dir_all(&paths.data_dir);
        let status = Command::new("uv")
            .args(["sync", "--frozen", "--python", "3.12", "--no-dev"])
            .current_dir(&paths.code_dir)
            .env("UV_PROJECT_ENVIRONMENT", &paths.venv_dir)
            .creation_flags(CREATE_NO_WINDOW)
            .status();
        match status {
            Ok(code) if code.success() && paths.venv_dir.join("Scripts/python.exe").is_file() => {
                if let Err(message) = spawn_bridge(&app, &paths, true) {
                    receive(&app, json!({"type":"offline","message":message}));
                }
            }
            _ => {
                receive(
                    &app,
                    json!({
                        "type": "onboarding_error",
                        "message": "Install uv (https://docs.astral.sh/uv/) then click Retry to finish local runtime setup."
                    }),
                );
            }
        }
    });
    Ok(())
}

pub fn launch(app: AppHandle) {
    thread::spawn(move || match locate(&app) {
        Ok(paths) => {
            if !paths.venv_dir.join("Scripts/python.exe").is_file() {
                receive(
                    &app,
                    json!({
                        "type": "onboarding",
                        "needsPython": true,
                        "missingBytes": MODEL_BYTES,
                        "repo": HF_REPO
                    }),
                );
                return;
            }
            if let Err(message) = spawn_bridge(&app, &paths, false) {
                receive(&app, json!({"type":"offline","message":message}));
            }
        }
        Err(message) => receive(&app, json!({"type":"offline","message":message})),
    });
}
