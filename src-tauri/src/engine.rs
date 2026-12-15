use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    os::windows::process::CommandExt,
    path::{Path, PathBuf},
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
    needs_uv: bool,
    downloading: bool,
    stage: String,
    download_file: String,
    download_pct: u64,
    download_done: u64,
    download_total: u64,
    download_speed: u64,
    download_eta: Option<u64>,
    onboarding_error: Option<String>,
    pub mode: String,
    pub stopping: bool,
    pub generation: u64,
    failure: Option<String>,
    cameras: Vec<Value>,
    microphones: Vec<Value>,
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

fn find_uv(data_dir: &Path) -> Option<PathBuf> {
    let local_bin = data_dir.join("bin/uv.exe");
    if local_bin.is_file() {
        return Some(local_bin);
    }
    if let Ok(home) = std::env::var("USERPROFILE") {
        let home_path = PathBuf::from(home);
        for candidate in [
            home_path.join(".local/bin/uv.exe"),
            home_path.join(".cargo/bin/uv.exe"),
        ] {
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let ok = Command::new("uv")
        .arg("--version")
        .creation_flags(CREATE_NO_WINDOW)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if ok {
        Some(PathBuf::from("uv"))
    } else {
        None
    }
}

fn install_uv(data_dir: &Path) -> Result<PathBuf, String> {
    let bin_dir = data_dir.join("bin");
    let _ = fs::create_dir_all(&bin_dir);
    let output = Command::new("powershell.exe")
        .args([
            "-NoProfile",
            "-ExecutionPolicy",
            "ByPass",
            "-Command",
            "irm https://astral.sh/uv/install.ps1 | iex",
        ])
        .env("UV_INSTALL_DIR", &bin_dir)
        .env("UV_NO_MODIFY_PATH", "1")
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("Couldn't start PowerShell to install uv: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("");
        return Err(if detail.is_empty() {
            "Couldn't download uv. Check your internet connection and click Retry.".into()
        } else {
            format!("uv install failed: {detail}")
        });
    }
    find_uv(data_dir).ok_or_else(|| {
        "uv installed but couldn't be located. Click Retry to continue setup.".into()
    })
}

fn sync_python(app: &AppHandle, uv_exe: &Path, paths: &RuntimePaths) -> Result<(), String> {
    let _ = fs::create_dir_all(&paths.data_dir);
    let mut child = Command::new(uv_exe)
        .args([
            "sync",
            "--frozen",
            "--python",
            "3.12",
            "--no-dev",
            "--no-install-project",
        ])
        .current_dir(&paths.code_dir)
        .env("UV_PROJECT_ENVIRONMENT", &paths.venv_dir)
        .env("UV_CACHE_DIR", paths.data_dir.join("uv-cache"))
        .env("UV_PYTHON_INSTALL_DIR", paths.data_dir.join("python"))
        .env("UV_LINK_MODE", "copy")
        .creation_flags(CREATE_NO_WINDOW)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Couldn't start uv sync: {e}"))?;

    let mut pct: u64 = 18;
    let mut last_err = String::new();
    if let Some(stderr) = child.stderr.take() {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            last_err = trimmed.to_owned();
            let label = if trimmed.contains("cpython") || trimmed.contains("Python") {
                pct = pct.max(24);
                "Installing Python 3.12 runtime…"
            } else if trimmed.contains("Downloading") || trimmed.contains("Downloaded") {
                pct = (pct + 2).min(68);
                "Downloading AI runtime packages…"
            } else if trimmed.contains("Installed") || trimmed.contains("Prepared") {
                pct = (pct + 6).min(92);
                "Installing local ONNX & vision engine…"
            } else {
                continue;
            };
            receive(
                app,
                json!({
                    "type": "download",
                    "stage": "python",
                    "file": label,
                    "done": 0,
                    "total": MODEL_BYTES,
                    "pct": pct,
                    "speedBps": 0
                }),
            );
        }
    }

    let status = child.wait().map_err(|e| format!("uv sync failed: {e}"))?;
    if status.success() && paths.venv_dir.join("Scripts/python.exe").is_file() {
        Ok(())
    } else if last_err.is_empty() {
        Err("Local Python runtime setup failed. Check your connection and click Retry.".into())
    } else {
        Err(format!("Python setup failed: {last_err}"))
    }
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
            "needsUv": self.needs_uv,
            "downloading": self.downloading,
            "stage": self.stage,
            "downloadFile": self.download_file,
            "downloadPct": self.download_pct,
            "downloadDone": self.download_done,
            "downloadTotal": self.download_total,
            "downloadSpeed": self.download_speed,
            "downloadEta": self.download_eta,
            "onboardingError": self.onboarding_error,
            "repo": HF_REPO,
            "mode": self.mode,
            "stopping": self.stopping,
            "failure": self.failure,
            "modelName": "Silent Whisper 2"
        })
    }

    pub fn devices(&self) -> Value {
        json!({
            "cameras": self.cameras,
            "microphones": self.microphones
        })
    }

    pub fn request_devices(&mut self) -> Result<(), String> {
        if self.child.is_none() {
            return Ok(());
        }
        self.write(json!({"action": "list_devices"}))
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
        self.stage = "models".into();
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
            "whisper": false,
            "faintWhisper": settings.faint_whisper,
            "camera": settings.camera,
            "microphone": settings.microphone,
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
            Some("devices") => {
                if let Some(cams) = event["cameras"].as_array() {
                    engine.cameras = cams.clone();
                }
                if let Some(mics) = event["microphones"].as_array() {
                    engine.microphones = mics.clone();
                }
            }
            Some("onboarding") => {
                engine.onboarding = true;
                engine.needs_python = event["needsPython"].as_bool().unwrap_or(false);
                engine.needs_uv = event["needsUv"].as_bool().unwrap_or(false);
                engine.downloading = false;
                engine.stage = "idle".into();
                engine.download_total = event["missingBytes"].as_u64().unwrap_or(MODEL_BYTES);
                engine.download_speed = 0;
                engine.download_eta = None;
                engine.onboarding_error = None;
            }
            Some("download") => {
                engine.onboarding = true;
                engine.downloading = true;
                engine.onboarding_error = None;
                if let Some(st) = event["stage"].as_str() {
                    engine.stage = st.to_owned();
                    if st == "python" {
                        engine.needs_uv = false;
                    } else if st == "models" {
                        engine.needs_uv = false;
                        engine.needs_python = false;
                    }
                }
                engine.download_file = event["file"].as_str().unwrap_or("").to_owned();
                engine.download_pct = event["pct"].as_u64().unwrap_or(0);
                engine.download_done = event["done"].as_u64().unwrap_or(0);
                engine.download_total = event["total"].as_u64().unwrap_or(engine.download_total);
                engine.download_speed = event["speedBps"].as_u64().unwrap_or(0);
                engine.download_eta = event["etaSec"].as_u64();
            }
            Some("onboarding_error") => {
                engine.onboarding = true;
                engine.downloading = false;
                engine.download_speed = 0;
                engine.download_eta = None;
                engine.onboarding_error = event["message"].as_str().map(str::to_owned);
            }
            Some("ready") => {
                sync_prefs = !engine.ready;
                engine.ready = true;
                engine.onboarding = false;
                engine.needs_python = false;
                engine.needs_uv = false;
                engine.downloading = false;
                engine.stage.clear();
                engine.download_speed = 0;
                engine.download_eta = None;
                engine.onboarding_error = None;
                engine.loaded = event["loaded"].as_bool().unwrap_or(true);
                engine.loading = false;
                engine.replay = event["replay"].as_bool().unwrap_or(false);
            }
            Some("loading") => {
                engine.loading = true;
                if engine.onboarding {
                    engine.stage = "loading".into();
                    engine.download_file = "Starting local AI engine…".into();
                    engine.download_pct = 100;
                    engine.download_speed = 0;
                    engine.download_eta = None;
                }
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
        .map_err(|_| "Python runtime missing. Click Set up & Download to install.".to_string())?;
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
        {
            let shared = app.state::<Shared>();
            let mut engine = shared.lock().unwrap();
            if engine.child.is_some() {
                return engine.install_models();
            }
        }
        thread::spawn(move || {
            if let Err(message) = spawn_bridge(&app, &paths, true) {
                receive(&app, json!({"type":"offline","message":message}));
            }
        });
        return Ok(());
    }

    // Fresh installer PC: auto-install uv if missing, sync Python 3.12 + deps, then pull models.
    thread::spawn(move || {
        let uv_exe = match find_uv(&paths.data_dir) {
            Some(found) => found,
            None => {
                receive(
                    &app,
                    json!({
                        "type": "download",
                        "stage": "uv",
                        "file": "Installing uv runtime manager…",
                        "done": 0,
                        "total": MODEL_BYTES,
                        "pct": 12,
                        "speedBps": 0
                    }),
                );
                match install_uv(&paths.data_dir) {
                    Ok(installed) => installed,
                    Err(message) => {
                        receive(
                            &app,
                            json!({"type": "onboarding_error", "message": message}),
                        );
                        return;
                    }
                }
            }
        };

        receive(
            &app,
            json!({
                "type": "download",
                "stage": "python",
                "file": "Setting up local Python 3.12 & AI runtime…",
                "done": 0,
                "total": MODEL_BYTES,
                "pct": 18,
                "speedBps": 0
            }),
        );
        if let Err(message) = sync_python(&app, &uv_exe, &paths) {
            receive(
                &app,
                json!({"type": "onboarding_error", "message": message}),
            );
            return;
        }

        receive(
            &app,
            json!({
                "type": "download",
                "stage": "models",
                "file": "Connecting to HuggingFace…",
                "done": 0,
                "total": MODEL_BYTES,
                "pct": 0,
                "speedBps": 0
            }),
        );
        if let Err(message) = spawn_bridge(&app, &paths, true) {
            receive(&app, json!({"type":"offline","message":message}));
        }
    });
    Ok(())
}

pub fn launch(app: AppHandle) {
    thread::spawn(move || match locate(&app) {
        Ok(paths) => {
            if !paths.venv_dir.join("Scripts/python.exe").is_file() {
                let needs_uv = find_uv(&paths.data_dir).is_none();
                receive(
                    &app,
                    json!({
                        "type": "onboarding",
                        "needsPython": true,
                        "needsUv": needs_uv,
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
