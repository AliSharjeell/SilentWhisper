import { Button } from "glisse"
import { ArrowRight, CircleAlert, Download, LoaderCircle, RefreshCw, Sparkles, X, Zap } from "lucide-react"
import logoUrl from "../docs/logo.png"
import type { Session } from "./engine"

function mb(bytes: number) {
  if (!bytes) return ""
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function speedLabel(bps: number) {
  if (!bps || bps < 1024) return ""
  return `${(bps / (1024 * 1024)).toFixed(1)} MB/s`
}

function formatReleaseNotes(raw: string | null): string[] {
  if (!raw) return []
  return raw
    .split(/\r?\n/)
    .map(line =>
      line
        .trim()
        .replace(/^#{1,6}\s+/, "")
        .replace(/^[-*]\s+/, "• ")
        .replace(/\*\*(.*?)\*\*/g, "$1")
        .replace(/`([^`]+)`/g, "$1")
        .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    )
    .filter(Boolean)
    .slice(0, 12)
}

export function UpdateModal({ session: s }: { session: Session }) {
  const u = s.appUpdate
  if (!s.updatePopupOpen || !u.latestVersion) return null

  const downloading = u.status === "downloading"
  const installing = u.status === "installing"
  const checking = u.status === "checking"
  const busy = downloading || installing || checking
  const blocked = !!s.engine.mode || s.engine.stopping || s.engine.downloading || !!s.engine.modelDownload
  const lines = formatReleaseNotes(u.releaseNotes)
  const pct = Math.min(100, Math.max(0, u.downloadPct || 0))
  const speed = speedLabel(u.downloadSpeed)
  const size = mb(u.assetSize || u.downloadTotal)

  const title = installing
    ? "Installing update…"
    : downloading
      ? "Downloading update…"
      : u.readyToInstall
        ? "Update ready to install"
        : "New update available"

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="update-modal-title">
      <div className="update-modal">
        <header className="update-modal-head">
          <img className="brand-logo" src={logoUrl} alt="" width={34} height={34} />
          <div>
            <h2 id="update-modal-title">{title}</h2>
            <div className="version-pill">
              <span>v{u.currentVersion}</span>
              <ArrowRight size={13} />
              <strong>v{u.latestVersion}</strong>
              {size && <small>· {size}</small>}
            </div>
          </div>
          {!installing && (
            <button
              className="icon"
              aria-label="Close update dialog"
              onClick={() => s.dismissUpdate()}
            >
              <X size={16} />
            </button>
          )}
        </header>

        {lines.length > 0 && (
          <div className="update-notes">
            {lines.map((line, i) => (
              <p key={i}>{line}</p>
            ))}
          </div>
        )}

        {(downloading || installing) && (
          <div className="onboarding-progress">
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{ width: `${installing ? 100 : Math.max(4, pct)}%` }}
              />
            </div>
            <div className="progress-info">
              <span>
                {installing ? (
                  <>
                    <LoaderCircle size={13} className="spin" /> Running installer &amp; restarting…
                  </>
                ) : speed ? (
                  <>
                    <Zap size={13} /> {speed}
                  </>
                ) : (
                  <>
                    <LoaderCircle size={13} className="spin" /> Pulling from GitHub Releases…
                  </>
                )}
              </span>
              <strong>{installing ? "100%" : `${pct}%`}</strong>
            </div>
          </div>
        )}

        {u.error && (
          <div className="onboarding-err">
            <CircleAlert size={15} /> {u.error}
          </div>
        )}

        <footer className="update-actions">
          {u.error && !busy && (
            <button className="update-later" onClick={s.openUpdatePage}>GitHub Releases</button>
          )}
          <button
            className="update-later"
            disabled={installing}
            onClick={() => s.dismissUpdate()}
          >
            Later
          </button>
          <Button
            icon={
              busy ? (
                <LoaderCircle size={15} className="spin" />
              ) : u.readyToInstall ? (
                <RefreshCw size={15} />
              ) : (
                <Download size={15} />
              )
            }
            disabled={busy || blocked || !u.assetName}
            onClick={() => s.installUpdate()}
          >
            {checking ? "Checking…" : installing
              ? "Restarting…"
              : downloading
                ? "Downloading…"
                : u.readyToInstall
                  ? "Restart & Install"
                  : "Download & Install"}
          </Button>
        </footer>
        {blocked && (
          <small className="update-busy-note">Finish dictation or model setup before updating.</small>
        )}
      </div>
    </div>
  )
}

export function SidebarUpdatePill({ session: s }: { session: Session }) {
  const u = s.appUpdate
  if (!u.latestVersion || s.updatePopupOpen) return null
  if (!["available", "downloading", "ready"].includes(u.status)) return null

  return (
    <button
      className="sidebar-update"
      onClick={() => s.setUpdatePopupOpen(true)}
      title={`Silent Whisper v${u.latestVersion} is available`}
    >
      <Sparkles size={15} />
      <span>
        {u.status === "downloading"
          ? `Updating ${u.downloadPct}%`
          : u.readyToInstall
            ? `Install v${u.latestVersion}`
            : `Update v${u.latestVersion}`}
      </span>
    </button>
  )
}
