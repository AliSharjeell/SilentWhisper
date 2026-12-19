#![windows_subsystem = "windows"]

mod engine;
mod preferences;
mod updater;

use engine::{broadcast, Shared};
use preferences::Settings;
use updater::SharedUpdater;
use serde_json::{json, Value};
use std::sync::Mutex;
use tauri::{
    menu::MenuBuilder,
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    AppHandle, Manager, PhysicalPosition, RunEvent, WindowEvent,
};
use tauri_plugin_global_shortcut::ShortcutState;
use windows_sys::Win32::{
    Foundation::RECT,
    UI::Controls::Dialogs::{
        GetOpenFileNameW, OPENFILENAMEW, OFN_EXPLORER, OFN_FILEMUSTEXIST, OFN_NOCHANGEDIR,
        OFN_PATHMUSTEXIST,
    },
    UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowRect, ShowWindow, SW_HIDE, SW_SHOWNOACTIVATE,
    },
};

fn reveal(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
    }
}

fn hide_notch(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("notch") {
        if let Ok(hwnd) = window.hwnd() {
            // The notch also uses ShowWindow to open without activation.
            unsafe {
                ShowWindow(hwnd.0 as _, SW_HIDE);
            }
        }
    }
}

fn notch(app: &AppHandle, target: isize) -> tauri::Result<()> {
    let window = app.get_webview_window("notch").unwrap();
    let mut rect = RECT::default();
    unsafe {
        GetWindowRect(target as _, &mut rect);
    }
    let monitor = window
        .monitor_from_point(
            (rect.left + rect.right) as f64 / 2.0,
            (rect.top + rect.bottom) as f64 / 2.0,
        )?
        .or(window.primary_monitor()?);
    if let Some(display) = monitor {
        let size = (550.0 * display.scale_factor()).round() as i32;
        let x = display.position().x + (display.size().width as i32 - size) / 2;
        window.set_position(PhysicalPosition::new(x, display.position().y))?;
    }
    window.set_ignore_cursor_events(true)?;
    // Keep keyboard focus in the original editor even on the first show.
    unsafe {
        ShowWindow(window.hwnd()?.0 as _, SW_SHOWNOACTIVATE);
    }
    Ok(())
}

#[tauri::command]
fn snapshot(app: AppHandle) -> Value {
    let prefs = app.state::<Mutex<Settings>>().lock().unwrap().clone();
    let (engine, devices) = {
        let shared = app.state::<Shared>();
        let guard = shared.lock().unwrap();
        (guard.info(), guard.devices())
    };
    let update = app.state::<SharedUpdater>().lock().unwrap().snapshot();
    json!({"settings":prefs, "engine":engine, "devices":devices, "update":update})
}

#[tauri::command]
fn list_devices(app: AppHandle) -> Result<(), String> {
    app.state::<Shared>().lock().unwrap().request_devices()
}

#[tauri::command]
fn list_capture_sources(app: AppHandle) -> Result<(), String> {
    app.state::<Shared>().lock().unwrap().request_capture_sources()
}

#[tauri::command]
fn pick_video(app: AppHandle) -> Result<Option<String>, String> {
    let mut buffer = vec![0u16; 32768];
    let filter: Vec<u16> = "Video files\0*.mp4;*.mov;*.mkv;*.webm;*.avi;*.m4v;*.wmv\0All files\0*.*\0\0"
        .encode_utf16()
        .collect();
    let title: Vec<u16> = "Choose a video\0".encode_utf16().collect();
    let owner = app
        .get_webview_window("main")
        .and_then(|window| window.hwnd().ok())
        .map(|hwnd| hwnd.0 as *mut std::ffi::c_void)
        .unwrap_or(std::ptr::null_mut());
    let mut dialog: OPENFILENAMEW = unsafe { std::mem::zeroed() };
    dialog.lStructSize = std::mem::size_of::<OPENFILENAMEW>() as u32;
    dialog.hwndOwner = owner;
    dialog.lpstrFilter = filter.as_ptr();
    dialog.lpstrFile = buffer.as_mut_ptr();
    dialog.nMaxFile = buffer.len() as u32;
    dialog.lpstrTitle = title.as_ptr();
    dialog.Flags = OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    let picked = unsafe { GetOpenFileNameW(&mut dialog) };
    if picked == 0 {
        return Ok(None);
    }
    let length = buffer.iter().position(|&unit| unit == 0).unwrap_or(buffer.len());
    let path = String::from_utf16_lossy(&buffer[..length]);
    app.asset_protocol_scope().allow_file(&path).map_err(|e| e.to_string())?;
    Ok(Some(path))
}

#[tauri::command]
fn start_video(app: AppHandle, source: Value) -> Result<(), String> {
    let source = match source["kind"].as_str() {
        Some("file") => {
            let path = source["videoPath"].as_str().ok_or("Choose a video first.")?;
            if !app.asset_protocol_scope().is_allowed(std::path::Path::new(path)) {
                return Err("Choose this file in the video picker first.".into());
            }
            json!({"kind":"file","videoPath":path,"startTime":source["startTime"].as_f64().unwrap_or(0.0)})
        }
        Some("window") => json!({"kind":"window","windowId":source["windowId"]}),
        Some("monitor") => json!({"kind":"monitor","monitorId":source["monitorId"]}),
        _ => return Err("Unsupported capture source.".into()),
    };
    let prefs = app.state::<Mutex<Settings>>().lock().unwrap().clone();
    {
        let shared = app.state::<Shared>();
        let mut engine = shared.lock().unwrap();
        engine.start("video", 0, &prefs, source)?;
        broadcast(
            &app,
            json!({"type":"started","mode":"video","shortcut":prefs.shortcut}),
        );
    }
    hide_notch(&app);
    Ok(())
}

#[tauri::command]
fn correct(app: AppHandle, text: String) -> Result<(), String> {
    app.state::<Shared>().lock().unwrap().correct(&text)
}

#[tauri::command]
fn stop(app: AppHandle) -> Result<(), String> {
    let stopping = {
        let shared = app.state::<Shared>();
        let mut engine = shared.lock().unwrap();
        let requested = !engine.mode.is_empty() && !engine.stopping;
        engine.stop()?;
        requested
    };
    if stopping {
        broadcast(&app, json!({"type":"stopping"}));
    }
    Ok(())
}

fn begin(app: &AppHandle, mode: &str, hwnd: isize) -> Result<(), String> {
    let prefs = app.state::<Mutex<Settings>>().lock().unwrap().clone();
    {
        let shared = app.state::<Shared>();
        let mut engine = shared.lock().unwrap();
        engine.start(mode, hwnd, &prefs, json!({}))?;
        broadcast(
            app,
            json!({"type":"started","mode":mode,"shortcut":prefs.shortcut}),
        );
    }
    if mode == "live" {
        let _ = notch(app, hwnd);
    } else {
        hide_notch(app);
    }
    Ok(())
}

#[tauri::command]
fn test(app: AppHandle, replay: bool) -> Result<(), String> {
    begin(&app, if replay { "replay" } else { "test" }, 0)
}

fn toggle(app: &AppHandle) -> Result<(), String> {
    let hwnd = unsafe { GetForegroundWindow() } as isize;
    if !app.state::<Shared>().lock().unwrap().mode.is_empty() {
        return stop(app.clone());
    }
    let main = app.get_webview_window("main").unwrap();
    if main.hwnd().map_err(|e| e.to_string())?.0 as isize == hwnd {
        test(app.clone(), false)
    } else {
        begin(app, "live", hwnd)
    }
}

#[tauri::command]
fn install_models(app: AppHandle, model_id: Option<String>) -> Result<(), String> {
    engine::begin_install(app, model_id)
}

#[tauri::command]
fn select_model(app: AppHandle, model_id: String) -> Result<(), String> {
    if !preferences::valid_model_id(&model_id) {
        return Err(format!("Unsupported model: {model_id}"));
    }
    app.state::<Shared>()
        .lock()
        .unwrap()
        .select_model(&model_id)?;
    let _ = preferences::set_model_pref(&app, &model_id);
    Ok(())
}

#[tauri::command]
fn delete_model(app: AppHandle, model_id: String) -> Result<(), String> {
    app.state::<Shared>().lock().unwrap().delete_model(&model_id)
}

#[tauri::command]
fn quit(app: AppHandle) {
    app.exit(0);
}

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _, _| reveal(app)))
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(|app, _, event| {
                    if event.state == ShortcutState::Pressed {
                        if let Err(message) = toggle(app) {
                            broadcast(app, json!({"type":"error","message":message}));
                        }
                    }
                })
                .build(),
        )
        .manage(Shared::default())
        .setup(|app| {
            let prefs = preferences::load(app.handle());
            preferences::apply_theme(app.handle(), &prefs.theme);
            app.manage(Mutex::new(prefs));
            let version = app.package_info().version.to_string();
            app.manage(SharedUpdater::new(updater::UpdateState::new(version)));
            let menu = MenuBuilder::new(app)
                .text("show", "Open Silent Whisper")
                .separator()
                .text("quit", "Quit")
                .build()?;
            TrayIconBuilder::new()
                .icon(app.default_window_icon().unwrap().clone())
                .tooltip("Silent Whisper")
                .menu(&menu)
                .show_menu_on_left_click(false)
                .on_menu_event(|app, event| match event.id().as_ref() {
                    "show" => reveal(app),
                    "quit" => app.exit(0),
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        reveal(tray.app_handle());
                    }
                })
                .build(app)?;
            engine::launch(app.handle().clone());
            updater::spawn(app.handle().clone());
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            snapshot,
            preferences::save,
            install_models,
            select_model,
            delete_model,
            list_devices,
            list_capture_sources,
            pick_video,
            start_video,
            updater::update_status,
            updater::open_update_page,
            updater::check_for_updates,
            updater::install_update,
            correct,
            test,
            stop,
            quit
        ])
        .on_window_event(|window, event| {
            if window.label() == "main" {
                if let WindowEvent::CloseRequested { api, .. } = event {
                    api.prevent_close();
                    let _ = window.hide();
                }
                if matches!(event, WindowEvent::CloseRequested { .. }) {
                    let app = window.app_handle();
                    let mode = app.state::<Shared>().lock().unwrap().mode.clone();
                    if matches!(mode.as_str(), "test" | "replay" | "video") {
                        let _ = stop(app.clone());
                    }
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("Unable to open Silent Whisper");
    app.run(|app, event| {
        if matches!(event, RunEvent::Exit) {
            app.state::<Shared>().lock().unwrap().shutdown();
        }
    });
}
