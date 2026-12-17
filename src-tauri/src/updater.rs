use crate::{engine::Shared, preferences::Settings};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    process::Command,
    sync::Mutex,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tauri::{AppHandle, Emitter, Manager};

const GITHUB_LATEST_URL: &str =
    "https://api.github.com/repos/AliSharjeell/SilentWhisper/releases/latest";
const GITHUB_RELEASES_PAGE: &str = "https://github.com/AliSharjeell/SilentWhisper/releases";
const INSTALL_ARGS: [&str; 3] = ["/P", "/UPDATE", "/R"];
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
    assets.iter().find(|a| {
        a.name.to_ascii_lowercase().ends_with("_x64-setup.exe")
            && a.size > 0
            && extract_sha256(&a.digest).is_some()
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

fn verified_cache(path: &Path, size: u64, digest: &str) -> bool {
    size > 0
        && fs::metadata(path).is_ok_and(|m| m.len() == size)
        && file_sha256(path).as_deref() == Ok(digest)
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

// Only touch installers in this app's private download cache. Keep later versions
// available for retry if the last install failed or was cancelled.
fn obsolete_setup(name: &str, current: &str) -> bool {
    let name = name.strip_suffix(".part").unwrap_or(name);
    let Some(version) = name
        .strip_prefix("Silent.Whisper_")
        .or_else(|| name.strip_prefix("Silent_Whisper_"))
        .and_then(|s| s.strip_suffix("_x64-setup.exe"))
    else {
        return false;
    };
    let Some((major, minor, patch, false)) = parse_version(version) else {
        return false;
    };
    version == format!("{major}.{minor}.{patch}")
        && (version == current || is_newer(current, version))
}

fn clean_downloads(app: &AppHandle) {
    let Ok(dir) = updates_dir(app) else { return };
    let Ok(files) = fs::read_dir(dir) else { return };
    let current = app.package_info().version.to_string();
    for entry in files.flatten() {
        if entry.file_type().is_ok_and(|kind| kind.is_file())
            && obsolete_setup(&entry.file_name().to_string_lossy(), &current)
        {
            let _ = fs::remove_file(entry.path());
        }
    }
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
        let url = s.asset_url.clone().ok_or_else(|| {
            "No Windows installer asset found in this GitHub release.".to_string()
        })?;
        let name = s
            .asset_name
            .clone()
            .unwrap_or_else(|| "SilentWhisper-setup.exe".into());
        Ok::<_, String>((
            s.current_version.clone(),
            url,
            name,
            s.asset_size,
            s.asset_sha256
                .clone()
                .ok_or("Missing installer SHA-256. Check for updates again.")?,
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
        if verified_cache(&final_path, expected_size, &expected_sha) {
            with_state(app, |s| {
                s.downloaded_path = Some(final_path.clone());
                s.status = "ready".into();
                s.download_pct = 100;
                s.download_done = expected_size;
                s.download_total = expected_size;
                s.download_speed = 0;
                s.error = None;
            });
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
        .timeout(Duration::from_secs(600))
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
        if now.duration_since(last_emit) >= Duration::from_millis(120)
            || (total > 0 && done >= total)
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

    if done != expected_size || format!("{:x}", hasher.finalize()) != expected_sha {
        let _ = fs::remove_file(&tmp_path);
        return Err("Installer size or SHA-256 mismatch. Please retry.".into());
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
    Ok(final_path)
}

fn check_internal(app: &AppHandle) {
    let current_version = match with_state(app, |s| {
        if s.in_flight {
            return None;
        }
        s.in_flight = true;
        s.status = "checking".into();
        s.error = None;
        Some(s.current_version.clone())
    }) {
        Some(v) => v,
        None => return,
    };
    emit_state(app);

    let result: Result<GithubRelease, String> = (|| {
        let client = http_client(&current_version)?;
        let resp = client
            .get(GITHUB_LATEST_URL)
            .header("Accept", "application/vnd.github+json")
            .send()
            .map_err(|e| format!("Couldn't reach GitHub releases: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("GitHub returned HTTP {}.", resp.status()));
        }
        let release: GithubRelease = resp
            .json()
            .map_err(|e| format!("Unexpected GitHub release payload: {e}"))?;
        Ok(release)
    })();

    let mut should_auto_download = false;

    match result {
        Ok(release)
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
                let is_idle = eng.lock().map(|e| !e.update_blocked()).unwrap_or(true);
                is_idle
            };

            with_state(app, |s| {
                let same_ready = s.latest_version.as_deref() == Some(clean_latest.as_str())
                    && asset
                        .as_ref()
                        .is_some_and(|a| s.asset_sha256 == extract_sha256(&a.digest))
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
                if asset.is_none() {
                    s.downloaded_path = None;
                    s.status = "error".into();
                    s.error = Some(
                        "No verified Windows x64 installer in this release. Check again later."
                            .into(),
                    );
                } else if same_ready {
                    s.status = "ready".into();
                } else {
                    s.downloaded_path = None;
                    should_auto_download = auto_enabled && idle;
                    s.status = if should_auto_download {
                        "downloading"
                    } else {
                        "available"
                    }
                    .into();
                }
            });
            if should_auto_download {
                if let Err(err) = download_installer(app) {
                    with_state(app, |s| {
                        s.status = "available".into();
                        s.download_speed = 0;
                        s.error = Some(err);
                    });
                }
            }
        }
        Ok(_) => {
            with_state(app, |s| {
                *s = UpdateState::new(current_version);
                s.last_checked = Some(unix_now());
                s.status = "up_to_date".into();
            });
        }
        Err(err) => {
            with_state(app, |s| {
                s.last_checked = Some(unix_now());
                s.status = if s.asset_url.is_some() {
                    "available"
                } else {
                    "error"
                }
                .into();
                s.error = Some(err);
            });
        }
    }

    // Never advertise a ready button while this operation still owns the lock.
    with_state(app, |s| s.in_flight = false);
    emit_state(app);
}

fn spawn_installer_and_exit(app: &AppHandle, installer: &Path) -> Result<(), String> {
    if app.state::<Shared>().lock().unwrap().update_blocked() {
        return Err("Finish dictation or model setup, then retry the update.".into());
    }
    // Tauri's NSIS installer restores the registered installation directory.
    // Only .onInstSuccess launches the new executable from that directory.
    Command::new(installer)
        .args(INSTALL_ARGS)
        .current_dir(updates_dir(app)?)
        .spawn()
        .map_err(|e| format!("Couldn't start Windows setup: {e}"))?;

    app.exit(0);
    Ok(())
}

pub fn spawn(app: AppHandle) {
    thread::spawn(move || {
        thread::sleep(INITIAL_CHECK_DELAY);
        clean_downloads(&app);
        loop {
            check_internal(&app);
            thread::sleep(CHECK_INTERVAL);
        }
    });
}

#[tauri::command]
pub fn update_status(app: AppHandle) -> Value {
    with_state(&app, |s| s.snapshot())
}

#[tauri::command]
pub fn open_update_page() -> Result<(), String> {
    // Keep the manual recovery URL fixed, independent of webview input or release notes.
    let windows = std::env::var_os("SystemRoot").ok_or("Windows folder unavailable")?;
    Command::new(PathBuf::from(windows).join("explorer.exe"))
        .arg(format!("{GITHUB_RELEASES_PAGE}/latest"))
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("Could not open GitHub Releases: {e}"))
}

#[tauri::command]
pub fn check_for_updates(app: AppHandle) -> Result<(), String> {
    thread::spawn(move || {
        check_internal(&app);
    });
    Ok(())
}

#[tauri::command]
pub fn install_update(app: AppHandle) -> Result<(), String> {
    {
        let eng = app.state::<Shared>();
        if eng.lock().unwrap().update_blocked() {
            return Err("Finish dictation or model setup before installing the update.".into());
        }
    }
    with_state(&app, |s| -> Result<(), String> {
        if s.in_flight {
            return Err("An update operation is already in progress.".into());
        }
        if s.asset_url.is_none() || s.asset_sha256.is_none() {
            return Err("No downloadable update is ready yet. Check for updates first.".into());
        }
        s.in_flight = true;
        s.status = "downloading".into();
        s.error = None;
        Ok(())
    })?;
    emit_state(&app);

    thread::spawn(move || {
        let installer_res = download_installer(&app);
        match installer_res {
            Ok(path) => {
                with_state(&app, |s| s.status = "installing".into());
                emit_state(&app);
                if let Err(err) = spawn_installer_and_exit(&app, &path) {
                    with_state(&app, |s| {
                        s.status = "ready".into();
                        s.error = Some(err);
                        s.in_flight = false;
                    });
                    emit_state(&app);
                }
            }
            Err(err) => {
                with_state(&app, |s| {
                    s.status = "available".into();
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
    fn cleanup_is_limited_to_completed_or_older_versions() {
        let current = "3.0.1";
        assert!(obsolete_setup(
            "Silent.Whisper_2.0.0_x64-setup.exe",
            current
        ));
        assert!(obsolete_setup(
            "Silent_Whisper_3.0.1_x64-setup.exe.part",
            current
        ));
        for keep in [
            "Silent.Whisper_3.0.2_x64-setup.exe",
            "Silent.Whisper_2.0.0.extra_x64-setup.exe",
            "webcam-to-text.exe",
            "settings.json",
            "uninstall.exe",
        ] {
            assert!(!obsolete_setup(keep, current));
        }
    }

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

    #[test]
    fn rejects_unverified_and_wrong_architecture_assets() {
        let mut asset = GithubAsset {
            name: "Silent.Whisper_3.0.1_x64-setup.exe".into(),
            browser_download_url: String::new(),
            size: 100,
            digest: None,
        };
        assert!(pick_windows_installer(std::slice::from_ref(&asset)).is_none());
        asset.digest = Some("sha256:xyz".into());
        assert!(pick_windows_installer(std::slice::from_ref(&asset)).is_none());
        asset.digest = Some("a".repeat(64));
        asset.name = "Silent.Whisper_3.0.1_arm64-setup.exe".into();
        assert!(pick_windows_installer(&[asset]).is_none());
    }

    #[test]
    fn rejects_truncated_or_tampered_cached_setup() {
        let path = std::env::temp_dir().join(format!("sw-cache-{}.tmp", std::process::id()));
        fs::write(&path, b"abc").unwrap();
        let digest = file_sha256(&path).unwrap();
        assert!(verified_cache(&path, 3, &digest));
        assert!(!verified_cache(&path, 4, &digest));
        fs::write(&path, b"bad").unwrap();
        assert!(!verified_cache(&path, 3, &digest));
        fs::remove_file(&path).unwrap();
        assert!(!verified_cache(&path, 3, &digest));
    }
}
