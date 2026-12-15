use crate::{engine::Shared, preferences::Settings};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Write},
    os::windows::process::CommandExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tauri::{AppHandle, Emitter, Manager};

const CREATE_NO_WINDOW: u32 = 0x08000000;
const DETACHED_PROCESS: u32 = 0x00000008;
const GITHUB_LATEST_URL: &str =
    "https://api.github.com/repos/AliSharjeell/SilentWhisper/releases/latest";
const GITHUB_RELEASES_PAGE: &str = "https://github.com/AliSharjeell/SilentWhisper/releases";
const INITIAL_CHECK_DELAY: Duration = Duration::from_secs(8);
const CHECK_INTERVAL: Duration = Duration::from_secs(2 * 60 * 60);

#[derive(Clone, Deserialize)]
struct GithubAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    digest: Option<String>,
}

#[derive(Clone, Deserialize)]
struct GithubRelease {
    tag_name: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    html_url: Option<String>,
    #[serde(default)]
    published_at: Option<String>,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    assets: Vec<GithubAsset>,
}

#[derive(Clone)]
pub struct UpdateState {
    pub status: String,
    pub current_version: String,
    pub latest_version: Option<String>,
    pub release_name: Option<String>,
    pub release_notes: Option<String>,
    pub release_url: String,
    pub published_at: Option<String>,
    pub asset_name: Option<String>,
    pub asset_url: Option<String>,
    pub asset_size: u64,
    pub asset_sha256: Option<String>,
    pub download_pct: u64,
    pub download_done: u64,
    pub download_total: u64,
    pub download_speed: u64,
    pub downloaded_path: Option<PathBuf>,
    pub last_checked: Option<u64>,
    pub error: Option<String>,
    pub in_flight: bool,
}

pub type SharedUpdater = Mutex<UpdateState>;

impl UpdateState {
    pub fn new(current_version: String) -> Self {
        Self {
            status: "idle".into(),
            current_version,
            latest_version: None,
            release_name: None,
            release_notes: None,
            release_url: GITHUB_RELEASES_PAGE.into(),
            published_at: None,
            asset_name: None,
            asset_url: None,
            asset_size: 0,
            asset_sha256: None,
            download_pct: 0,
            download_done: 0,
            download_total: 0,
            download_speed: 0,
            downloaded_path: None,
            last_checked: None,
            error: None,
            in_flight: false,
        }
    }

    pub fn snapshot(&self) -> Value {
        json!({
            "status": self.status,
            "currentVersion": self.current_version,
            "latestVersion": self.latest_version,
            "releaseName": self.release_name,
            "releaseNotes": self.release_notes,
            "releaseUrl": self.release_url,
            "publishedAt": self.published_at,
            "assetName": self.asset_name,
            "assetSize": self.asset_size,
            "downloadPct": self.download_pct,
            "downloadDone": self.download_done,
            "downloadTotal": self.download_total,
            "downloadSpeed": self.download_speed,
            "readyToInstall": self.downloaded_path.as_ref().is_some_and(|p| p.is_file()),
            "lastChecked": self.last_checked,
            "error": self.error,
        })
    }
}

fn with_state<R>(app: &AppHandle, f: impl FnOnce(&mut UpdateState) -> R) -> R {
    let shared = app.state::<SharedUpdater>();
    let mut guard = shared.lock().unwrap();
    f(&mut guard)
}

fn emit_state(app: &AppHandle) {
    let payload = with_state(app, |s| s.snapshot());
    let _ = app.emit_to("main", "app-update", payload);
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn parse_version(raw: &str) -> Option<(u64, u64, u64, bool)> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    let (core, has_pre) = match trimmed.split_once('-') {
        Some((c, _)) => (c, true),
        None => (trimmed, false),
    };
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    Some((major, minor, patch, has_pre))
}

pub fn is_newer(latest: &str, current: &str) -> bool {
    match (parse_version(latest), parse_version(current)) {
        (Some((l_maj, l_min, l_pat, l_pre)), Some((c_maj, c_min, c_pat, c_pre))) => {
            match (l_maj, l_min, l_pat).cmp(&(c_maj, c_min, c_pat)) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Less => false,
                std::cmp::Ordering::Equal => !l_pre && c_pre,
            }
        }
        _ => false,
    }
}

fn pick_windows_installer(assets: &[GithubAsset]) -> Option<&GithubAsset> {
    assets
        .iter()
        .find(|a| {
            let lower = a.name.to_ascii_lowercase();
            lower.ends_with("x64-setup.exe") || lower.ends_with("_x64.exe")
        })
        .or_else(|| {
            assets
                .iter()
                .find(|a| a.name.to_ascii_lowercase().ends_with("setup.exe"))
        })
        .or_else(|| {
            assets
                .iter()
                .find(|a| a.name.to_ascii_lowercase().ends_with(".exe"))
        })
}

fn extract_sha256(digest: &Option<String>) -> Option<String> {
    let raw = digest.as_deref()?.trim();
    let hex = raw
        .strip_prefix("sha256:")
        .or_else(|| raw.strip_prefix("SHA256:"))
        .unwrap_or(raw);
    if hex.len() == 64 && hex.chars().all(|c| c.is_ascii_hexdigit()) {
        Some(hex.to_ascii_lowercase())
    } else {
        None
    }
}

fn file_sha256(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = file.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

fn updates_dir(app: &AppHandle) -> Result<PathBuf, String> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("App data directory unavailable: {e}"))?;
    let dir = base.join("updates");
    fs::create_dir_all(&dir).map_err(|e| format!("Couldn't create updates folder: {e}"))?;
    Ok(dir)
}

fn http_client(version: &str) -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .user_agent(format!("SilentWhisper/{version}"))
        .timeout(Duration::from_secs(20))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))
}

fn download_installer(app: &AppHandle) -> Result<PathBuf, String> {
    let (current_version, url, asset_name, expected_size, expected_sha) = with_state(app, |s| {
        let url = s
            .asset_url
            .clone()
            .ok_or_else(|| "No Windows installer asset found in this GitHub release.".to_string())?;
        let name = s
            .asset_name
            .clone()
            .unwrap_or_else(|| "SilentWhisper-setup.exe".into());
        Ok::<_, String>((
            s.current_version.clone(),
            url,
            name,
            s.asset_size,
            s.asset_sha256.clone(),
        ))
    })?;

    let dir = updates_dir(app)?;
    let safe_name: String = asset_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let final_path = dir.join(&safe_name);

    // Reuse previously downloaded & verified installer if already on disk
    if final_path.is_file() {
        let valid = if let Some(ref want) = expected_sha {
            file_sha256(&final_path).ok().as_deref() == Some(want.as_str())
        } else if expected_size > 0 {
            fs::metadata(&final_path)
                .map(|m| m.len() == expected_size)
                .unwrap_or(false)
        } else {
            false
        };
        if valid {
            with_state(app, |s| {
                s.downloaded_path = Some(final_path.clone());
                s.status = "ready".into();
                s.download_pct = 100;
                s.download_done = expected_size;
                s.download_total = expected_size;
                s.download_speed = 0;
                s.error = None;
            });
            emit_state(app);
            return Ok(final_path);
        }
        let _ = fs::remove_file(&final_path);
    }

    with_state(app, |s| {
        s.status = "downloading".into();
        s.download_pct = 0;
        s.download_done = 0;
        s.download_total = expected_size;
        s.download_speed = 0;
        s.error = None;
    });
    emit_state(app);

    let client = reqwest::blocking::Client::builder()
        .user_agent(format!("SilentWhisper/{current_version}"))
        .connect_timeout(Duration::from_secs(20))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let mut resp = client
        .get(&url)
        .send()
        .map_err(|e| format!("Update download failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!(
            "GitHub returned HTTP {} while downloading update.",
            resp.status()
        ));
    }
    let total = resp.content_length().unwrap_or(expected_size);
    let tmp_path = dir.join(format!("{safe_name}.part"));
    let mut out =
        File::create(&tmp_path).map_err(|e| format!("Couldn't create installer file: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    let mut done: u64 = 0;
    let mut last_emit = Instant::now();
    let mut prev_done: u64 = 0;
    let mut prev_time = Instant::now();
    let mut ema_speed: f64 = 0.0;

    loop {
        let n = resp
            .read(&mut buf)
            .map_err(|e| format!("Interrupted while downloading update: {e}"))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])
            .map_err(|e| format!("Disk write error: {e}"))?;
        hasher.update(&buf[..n]);
        done += n as u64;

        let now = Instant::now();
        let dt = now.duration_since(prev_time).as_secs_f64();
        if dt >= 0.15 && done > prev_done {
            let inst = (done - prev_done) as f64 / dt;
            ema_speed = if ema_speed <= 0.0 {
                inst
            } else {
                0.35 * inst + 0.65 * ema_speed
            };
            prev_done = done;
            prev_time = now;
        }
        if now.duration_since(last_emit) >= Duration::from_millis(120) || (total > 0 && done >= total)
        {
            last_emit = now;
            let pct = if total > 0 {
                (done.saturating_mul(100) / total).min(100)
            } else {
                0
            };
            with_state(app, |s| {
                s.download_done = done;
                s.download_total = total;
                s.download_pct = pct;
                s.download_speed = ema_speed as u64;
            });
            emit_state(app);
        }
    }
    out.flush().map_err(|e| e.to_string())?;
    drop(out);

    if let Some(ref want) = expected_sha {
        let actual: String = hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if actual != *want {
            let _ = fs::remove_file(&tmp_path);
            return Err("Downloaded update failed SHA-256 verification. Please retry.".into());
        }
    }

    if final_path.exists() {
        let _ = fs::remove_file(&final_path);
    }
    fs::rename(&tmp_path, &final_path)
        .map_err(|e| format!("Couldn't finalize update file: {e}"))?;

    with_state(app, |s| {
        s.downloaded_path = Some(final_path.clone());
        s.status = "ready".into();
        s.download_done = done;
        s.download_total = total.max(done);
        s.download_pct = 100;
        s.download_speed = 0;
        s.error = None;
    });
    emit_state(app);
    Ok(final_path)
}

fn check_internal(app: &AppHandle, manual: bool) {
    let current_version = match with_state(app, |s| {
        if s.in_flight {
            return None;
        }
        s.in_flight = true;
        if manual {
            s.status = "checking".into();
            s.error = None;
        }
        Some(s.current_version.clone())
    }) {
        Some(v) => v,
        None => return,
    };
    if manual {
        emit_state(app);
    }

    let result: Result<Option<GithubRelease>, String> = (|| {
        let client = http_client(&current_version)?;
        let resp = client
            .get(GITHUB_LATEST_URL)
            .header("Accept", "application/vnd.github+json")
            .send()
            .map_err(|e| format!("Couldn't reach GitHub releases: {e}"))?;
        if resp.status().as_u16() == 404 {
            return Ok(None);
        }
        if !resp.status().is_success() {
            return Err(format!("GitHub returned HTTP {}.", resp.status()));
        }
        let release: GithubRelease = resp
            .json()
            .map_err(|e| format!("Unexpected GitHub release payload: {e}"))?;
        Ok(Some(release))
    })();

    let mut should_auto_download = false;

    match result {
        Ok(Some(release))
            if !release.draft
                && !release.prerelease
                && is_newer(&release.tag_name, &current_version) =>
        {
            let clean_latest = release
                .tag_name
                .trim()
                .trim_start_matches(['v', 'V'])
                .to_string();
            let asset = pick_windows_installer(&release.assets).cloned();
            let auto_enabled = {
                let prefs = app.state::<Mutex<Settings>>();
                let enabled = prefs.lock().map(|s| s.auto_update).unwrap_or(true);
                enabled
            };
            let idle = {
                let eng = app.state::<Shared>();
                let is_idle = eng.lock().map(|e| e.mode.is_empty()).unwrap_or(true);
                is_idle
            };

            with_state(app, |s| {
                let same_ready = s.latest_version.as_deref() == Some(clean_latest.as_str())
                    && s.downloaded_path.as_ref().is_some_and(|p| p.is_file());
                s.latest_version = Some(clean_latest);
                s.release_name = release.name.filter(|v| !v.trim().is_empty());
                s.release_notes = release.body.filter(|v| !v.trim().is_empty());
                s.release_url = release
                    .html_url
                    .filter(|v| !v.trim().is_empty())
                    .unwrap_or_else(|| GITHUB_RELEASES_PAGE.into());
                s.published_at = release.published_at;
                if let Some(ref a) = asset {
                    s.asset_name = Some(a.name.clone());
                    s.asset_url = Some(a.browser_download_url.clone());
                    s.asset_size = a.size;
                    s.asset_sha256 = extract_sha256(&a.digest);
                } else {
                    s.asset_name = None;
                    s.asset_url = None;
                    s.asset_size = 0;
                    s.asset_sha256 = None;
                }
                s.last_checked = Some(unix_now());
                s.error = None;
                if same_ready {
                    s.status = "ready".into();
                } else {
                    s.status = "available".into();
                    s.downloaded_path = None;
                    should_auto_download = auto_enabled && idle && asset.is_some();
                }
            });
            emit_state(app);

            if should_auto_download {
                if let Err(err) = download_installer(app) {
                    with_state(app, |s| {
                        s.status = "available".into();
                        s.download_speed = 0;
                        if manual {
                            s.error = Some(err);
                        }
                    });
                    emit_state(app);
                }
            }
        }
        Ok(_) => {
            with_state(app, |s| {
                s.last_checked = Some(unix_now());
                s.error = None;
                if manual {
                    s.status = "up_to_date".into();
                } else if s.status == "checking" {
                    s.status = "idle".into();
                }
            });
            emit_state(app);
        }
        Err(err) => {
            with_state(app, |s| {
                s.last_checked = Some(unix_now());
                if manual {
                    s.status = "error".into();
                    s.error = Some(err);
                }
            });
            if manual {
                emit_state(app);
            }
        }
    }

    with_state(app, |s| s.in_flight = false);
}

fn spawn_installer_and_exit(app: &AppHandle, installer: &Path) -> Result<(), String> {
    let dir = updates_dir(app)?;
    let script_path = dir.join("apply-update.ps1");
    let pid = std::process::id();
    let current_exe = std::env::current_exe()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();
    let installer_str = installer.to_string_lossy().replace('\'', "''");
    let current_str = current_exe.replace('\'', "''");

    let script = format!(
        r#"$ErrorActionPreference = 'SilentlyContinue'
$targetPid = {pid}
for ($i = 0; $i -lt 40; $i++) {{
    if (-not (Get-Process -Id $targetPid -ErrorAction SilentlyContinue)) {{ break }}
    Start-Sleep -Milliseconds 500
}}
$installer = '{installer_str}'
$proc = Start-Process -FilePath $installer -ArgumentList '/S' -Wait -PassThru
if (-not $proc -or $proc.ExitCode -ne 0) {{
    Start-Process -FilePath $installer -Wait
}}
$candidates = @(
    (Join-Path $env:LOCALAPPDATA 'Silent Whisper\Silent Whisper.exe'),
    (Join-Path $env:LOCALAPPDATA 'Silent Whisper\webcam-to-text.exe'),
    '{current_str}'
)
foreach ($exe in $candidates) {{
    if ($exe -and (Test-Path -LiteralPath $exe)) {{
        Start-Process -FilePath $exe
        break
    }}
}}
"#
    );

    fs::write(&script_path, script)
        .map_err(|e| format!("Couldn't prepare update script: {e}"))?;

    Command::new("powershell.exe")
        .args([
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-WindowStyle",
            "Hidden",
            "-File",
        ])
        .arg(&script_path)
        .creation_flags(CREATE_NO_WINDOW | DETACHED_PROCESS)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("Couldn't launch update installer: {e}"))?;

    app.exit(0);
    Ok(())
}

pub fn spawn(app: AppHandle) {
    thread::spawn(move || {
        thread::sleep(INITIAL_CHECK_DELAY);
        loop {
            check_internal(&app, false);
            thread::sleep(CHECK_INTERVAL);
        }
    });
}

#[tauri::command]
pub fn update_status(app: AppHandle) -> Value {
    with_state(&app, |s| s.snapshot())
}

#[tauri::command]
pub fn check_for_updates(app: AppHandle) -> Result<(), String> {
    thread::spawn(move || {
        check_internal(&app, true);
    });
    Ok(())
}

#[tauri::command]
pub fn install_update(app: AppHandle) -> Result<(), String> {
    {
        let eng = app.state::<Shared>();
        if !eng.lock().unwrap().mode.is_empty() {
            return Err("Stop active dictation before installing the update.".into());
        }
    }
    with_state(&app, |s| -> Result<(), String> {
        if s.in_flight {
            return Err("An update operation is already in progress.".into());
        }
        if s.asset_url.is_none() && s.downloaded_path.is_none() {
            return Err("No downloadable update is ready yet. Check for updates first.".into());
        }
        s.in_flight = true;
        s.error = None;
        Ok(())
    })?;

    thread::spawn(move || {
        let installer_res = download_installer(&app);
        match installer_res {
            Ok(path) => {
                with_state(&app, |s| s.status = "installing".into());
                emit_state(&app);
                if let Err(err) = spawn_installer_and_exit(&app, &path) {
                    with_state(&app, |s| {
                        s.status = "error".into();
                        s.error = Some(err);
                        s.in_flight = false;
                    });
                    emit_state(&app);
                }
            }
            Err(err) => {
                with_state(&app, |s| {
                    s.status = "error".into();
                    s.error = Some(err);
                    s.in_flight = false;
                });
                emit_state(&app);
            }
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compares_semver_versions() {
        assert!(is_newer("v2.0.0", "1.0.1"));
        assert!(is_newer("1.0.2", "1.0.1"));
        assert!(is_newer("v1.1.0", "1.0.9"));
        assert!(!is_newer("v1.0.1", "1.0.1"));
        assert!(!is_newer("v1.0.0", "1.0.1"));
        assert!(is_newer("2.0.0", "2.0.0-beta.1"));
        assert!(!is_newer("2.0.0-beta.1", "2.0.0"));
    }

    #[test]
    fn picks_nsis_setup_exe() {
        let assets = vec![
            GithubAsset {
                name: "checksums.txt".into(),
                browser_download_url: "https://example.com/checksums.txt".into(),
                size: 100,
                digest: None,
            },
            GithubAsset {
                name: "Silent.Whisper_2.0.0_x64-setup.exe".into(),
                browser_download_url: "https://example.com/setup.exe".into(),
                size: 7_500_000,
                digest: Some(
                    "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
                        .into(),
                ),
            },
        ];
        let picked = pick_windows_installer(&assets).unwrap();
        assert_eq!(picked.name, "Silent.Whisper_2.0.0_x64-setup.exe");
        assert!(extract_sha256(&picked.digest).is_some());
    }
}
