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

#[derive(Default)]
pub struct Engine {
    child: Option<Child>,
    ready: bool,
    loaded: bool,
    loading: bool,
    replay: bool,
    pub mode: String,
    pub stopping: bool,
    pub generation: u64,
    failure: Option<String>,
}

pub type Shared = Mutex<Engine>;

fn root() -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    exe.ancestors()
        .find(|dir| dir.join("lipreader/bridge.py").is_file())
        .map(PathBuf::from)
        .ok_or_else(|| "Keep the app inside the Silent Whisper project folder.".into())
}

impl Engine {
    pub fn info(&self) -> Value {
        json!({"ready":self.ready,"loaded":self.loaded,"loading":self.loading,
               "replay":self.replay,"mode":self.mode,
               "stopping":self.stopping,"failure":self.failure})
    }

    fn write(&mut self, msg: Value) -> Result<(), String> {
        let pipe = self
            .child
            .as_mut()
            .and_then(|c| c.stdin.as_mut())
            .ok_or("Model offline")?;
        writeln!(pipe, "{msg}").map_err(|e| e.to_string())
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
        self.write(json!({"action":"start","mode":mode,"hwnd":hwnd,
            "whisper":settings.whisper,"camera":settings.camera,
            "vocabulary":settings.vocabulary,
            "unloadMinutes":settings.unload_minutes}))?;
        self.mode = mode.into();
        self.generation += 1;
        Ok(())
    }

    pub fn configure(&mut self, settings: &crate::Settings) -> Result<(), String> {
        if !self.ready {
            return Ok(());
        }
        self.write(json!({"action":"configure",
            "unloadMinutes":settings.unload_minutes,
            "camera":settings.camera}))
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
            Some("ready") => {
                sync_prefs = !engine.ready;
                engine.ready = true;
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

fn spawn(app: &AppHandle) -> Result<(), String> {
    let dir = root()?;
    let _ = fs::create_dir_all(dir.join(".local"));
    let log = fs::File::create(dir.join(".local/engine.log")).map_err(|e| e.to_string())?;
    let mut child = Command::new(dir.join(".venv/Scripts/python.exe"))
        .args(["-u", "-m", "lipreader.bridge"])
        .current_dir(dir)
        .creation_flags(0x08000000) // CREATE_NO_WINDOW
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(log)
        .spawn()
        .map_err(|_| "Python environment missing. Run the Windows launcher.".to_string())?;
    let reader = BufReader::new(child.stdout.take().unwrap());
    app.state::<Shared>().lock().unwrap().child = Some(child);
    for line in reader.lines().map_while(Result::ok) {
        if let Ok(event) = serde_json::from_str(&line) {
            receive(app, event);
        }
    }
    Err("Decoder stopped. Check .local/engine.log and restart the app.".into())
}

pub fn launch(app: AppHandle) {
    thread::spawn(move || {
        if let Err(message) = spawn(&app) {
            receive(&app, json!({"type":"offline","message":message}));
        }
    });
}
