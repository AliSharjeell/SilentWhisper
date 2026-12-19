use serde::{Deserialize, Serialize};
use std::{fs, path::PathBuf, sync::Mutex};
use tauri::{AppHandle, Manager, Theme};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, Shortcut};

fn default_unload() -> i32 {
    5
}

fn default_auto_update() -> bool {
    true
}

fn default_faint_whisper() -> bool {
    true
}

pub fn default_model() -> String {
    "sw35".into()
}

pub fn valid_model_id(id: &str) -> bool {
    matches!(id, "sw35" | "sw3-pro" | "sw3-flash" | "sw2" | "sw1")
}

#[derive(Clone, Deserialize, Serialize)]
pub struct Settings {
    pub shortcut: String,
    #[serde(default)]
    pub whisper: bool,
    #[serde(rename = "faintWhisper", default = "default_faint_whisper")]
    pub faint_whisper: bool,
    #[serde(default = "default_model")]
    pub model: String,
    pub camera: u8,
    #[serde(default)]
    pub microphone: String,
    pub theme: String,
    pub mirror: bool,
    #[serde(default)]
    pub vocabulary: Vec<String>,
    #[serde(rename = "unloadMinutes", default = "default_unload")]
    pub unload_minutes: i32,
    #[serde(rename = "autoUpdate", default = "default_auto_update")]
    pub auto_update: bool,
}

pub fn apply_theme(app: &AppHandle, theme: &str) {
    if let Some(window) = app.get_webview_window("main") {
        let mode = match theme {
            "dark" => Some(Theme::Dark),
            "light" => Some(Theme::Light),
            _ => None,
        };
        let _ = window.set_theme(mode);
    }
}

fn path(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app.path().app_config_dir().map_err(|e| e.to_string())?;
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    Ok(dir.join("settings.json"))
}

pub fn load(app: &AppHandle) -> Settings {
    let mut settings: Settings = path(app)
        .ok()
        .and_then(|p| fs::read(p).ok())
        .and_then(|v| serde_json::from_slice(&v).ok())
        .unwrap_or(Settings {
            shortcut: "Ctrl+Space".into(),
            whisper: false,
            faint_whisper: default_faint_whisper(),
            model: default_model(),
            camera: 0,
            microphone: String::new(),
            theme: "dark".into(),
            mirror: true,
            vocabulary: Vec::new(),
            unload_minutes: default_unload(),
            auto_update: default_auto_update(),
        });
    // Legacy Whisper mode is retired and hidden from the UI.
    settings.whisper = false;
    if !valid_model_id(&settings.model) {
        settings.model = default_model();
    }
    let requested = settings.shortcut.clone();
    settings.shortcut = [
        requested.as_str(),
        "Ctrl+Space",
        "Ctrl+Shift+Space",
        "Alt+Shift+Space",
    ]
    .into_iter()
    .find(|s| !s.is_empty() && app.global_shortcut().register(*s).is_ok())
    .unwrap_or_default()
    .to_string();
    settings
}

#[tauri::command]
pub fn save(app: AppHandle, mut settings: Settings) -> Result<Settings, String> {
    settings.whisper = false;
    if settings.vocabulary.len() > 256
        || settings.vocabulary.iter().any(|word| {
            !(2..=48).contains(&word.len())
                || !word.starts_with(|c: char| c.is_ascii_alphabetic())
                || word.split_whitespace().count() > 4
                || !word
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || " '-".contains(c))
        })
    {
        return Err(
            "Use up to 256 English terms, each with 2–48 characters and up to four words.".into(),
        );
    }
    if settings.camera > 32
        || settings.microphone.len() > 256
        || !valid_model_id(&settings.model)
        || !matches!(settings.theme.as_str(), "light" | "dark" | "system")
        || !matches!(settings.unload_minutes, -1 | 0 | 1 | 5 | 15 | 30)
    {
        return Err("Invalid preferences.".into());
    }
    let prefs = app.state::<Mutex<Settings>>();
    let mut previous = prefs.lock().unwrap();
    let changed = settings.shortcut != previous.shortcut;
    let file = path(&app)?;
    if changed {
        let key: Shortcut = settings
            .shortcut
            .parse()
            .map_err(|_| "Choose another shortcut.")?;
        if key.mods.is_empty() {
            return Err("Include Ctrl, Shift or Alt.".into());
        }
        app.global_shortcut()
            .register(key)
            .map_err(|_| "That shortcut is already in use.")?;
    }
    if let Err(error) = fs::write(file, serde_json::to_vec(&settings).unwrap()) {
        if changed {
            let _ = app.global_shortcut().unregister(settings.shortcut.as_str());
        }
        return Err(error.to_string());
    }
    if changed && !previous.shortcut.is_empty() {
        let _ = app.global_shortcut().unregister(previous.shortcut.as_str());
    }
    *previous = settings.clone();
    drop(previous);
    apply_theme(&app, &settings.theme);
    let _ = app
        .state::<crate::engine::Shared>()
        .lock()
        .unwrap()
        .configure(&settings);
    Ok(settings)
}

pub fn set_model_pref(app: &AppHandle, model_id: &str) -> Result<Settings, String> {
    if !valid_model_id(model_id) {
        return Err(format!("Unsupported model: {model_id}"));
    }
    let prefs = app.state::<Mutex<Settings>>();
    let mut guard = prefs.lock().unwrap();
    guard.model = model_id.to_owned();
    let updated = guard.clone();
    let file = path(app)?;
    fs::write(file, serde_json::to_vec(&updated).unwrap()).map_err(|e| e.to_string())?;
    Ok(updated)
}
