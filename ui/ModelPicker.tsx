import { Check, ChevronUp, Cpu, Download, LoaderCircle, Trash2 } from "lucide-react"
import { useEffect, useRef, useState } from "react"
import { DEFAULT_MODELS, formatBytes, type ModelInfo, type Session } from "./engine"

function speedLabel(bps?: number) {
  if (!bps || bps < 1024) return ""
  return `${(bps / (1024 * 1024)).toFixed(1)} MB/s`
}

export function ModelPicker({ session: s }: { session: Session }) {
  const e = s.engine
  const [open, setOpen] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null)
  const rootRef = useRef<HTMLDivElement>(null)

  const models: ModelInfo[] = e.models.length > 0 ? e.models : DEFAULT_MODELS
  const dl = e.modelDownload
  const dictating = !!e.mode
  const switchingLocked = dictating || !!dl || e.loading || e.onboarding || !!e.failure
  const triggerDisabled = dictating || e.onboarding || !!e.failure

  useEffect(() => {
    if (!open) {
      setConfirmDelete(null)
      return
    }
    function onPointerDown(ev: MouseEvent) {
      if (rootRef.current && !rootRef.current.contains(ev.target as Node)) {
        setOpen(false)
      }
    }
    function onKeyDown(ev: KeyboardEvent) {
      if (ev.key === "Escape") setOpen(false)
    }
    document.addEventListener("mousedown", onPointerDown)
    window.addEventListener("keydown", onKeyDown)
    return () => {
      document.removeEventListener("mousedown", onPointerDown)
      window.removeEventListener("keydown", onKeyDown)
    }
  }, [open])

  useEffect(() => {
    if (dictating && open) setOpen(false)
  }, [dictating, open])

  useEffect(() => {
    if (!confirmDelete) return
    const timer = window.setTimeout(() => setConfirmDelete(null), 3500)
    return () => window.clearTimeout(timer)
  }, [confirmDelete])

  const modelName = e.modelName || "Silent Whisper 3 Pro"
  const modelSubtitle = dl
    ? `Downloading ${dl.modelName.replace("Silent Whisper ", "SW ")} · ${dl.pct}%`
    : e.failure
      ? "Offline"
      : e.onboarding
        ? "Setup required"
        : !e.ready || e.loading
          ? "Loading…"
          : e.loaded
            ? "On this device"
            : "Sleeping · wakes on shortcut"

  function handleSelect(m: ModelInfo) {
    if (switchingLocked || m.active) return
    setConfirmDelete(null)
    s.selectModel(m.id)
    if (m.installed) {
      setOpen(false)
    }
  }

  function handleDelete(m: ModelInfo) {
    if (switchingLocked || !m.canDelete) return
    if (confirmDelete !== m.id) {
      setConfirmDelete(m.id)
      return
    }
    setConfirmDelete(null)
    s.deleteModel(m.id)
  }

  return (
    <div ref={rootRef} className={"model-picker" + (open ? " open" : "")}>
      {open && (
        <div className="model-menu" role="dialog" aria-label="Select Silent Whisper model">
          <div className="model-menu-head">
            <strong>Models</strong>
            <span>Switch, download or free disk space</span>
          </div>

          <div className="model-list">
            {models.map(m => {
              const isDownloading = dl?.modelId === m.id
              const isConfirming = confirmDelete === m.id
              const freeLabel = m.uniqueBytes > 0 ? formatBytes(m.uniqueBytes) : "files"
              const badgeAccent = m.id === "sw3-pro"

              return (
                <div
                  key={m.id}
                  className={
                    "model-row" +
                    (m.active ? " active" : "") +
                    (isDownloading ? " downloading" : "")
                  }
                >
                  <button
                    type="button"
                    className="model-option"
                    disabled={switchingLocked || m.active}
                    onClick={() => handleSelect(m)}
                  >
                    <div className="model-option-main">
                      <div className="model-option-top">
                        <strong>{m.name}</strong>
                        <span className={"model-badge" + (badgeAccent ? " accent" : "")}>
                          {m.badge}
                        </span>
                      </div>
                      <span className="model-option-desc">{m.description}</span>

                      {isDownloading && dl ? (
                        <div className="model-inline-progress">
                          <div className="progress-track">
                            <div
                              className="progress-fill"
                              style={{ width: `${Math.max(4, dl.pct || 0)}%` }}
                            />
                          </div>
                          <small>
                            {dl.pct}%{speedLabel(dl.speedBps) ? ` · ${speedLabel(dl.speedBps)}` : ""}
                            {dl.file ? ` · ${dl.file}` : ""}
                          </small>
                        </div>
                      ) : (
                        <small className="model-option-status">
                          {m.active
                            ? `Active · ${formatBytes(m.totalBytes)}`
                            : m.installed
                              ? "Installed · click to switch"
                              : `Download +${formatBytes(m.missingBytes || m.totalBytes)}`}
                        </small>
                      )}
                    </div>

                    <span className="model-option-state">
                      {isDownloading ? (
                        <LoaderCircle size={15} className="spin" />
                      ) : m.active ? (
                        <Check size={15} className="model-check" />
                      ) : !m.installed ? (
                        <Download size={14} className="model-dl-icon" />
                      ) : null}
                    </span>
                  </button>

                  {m.canDelete && !isDownloading && (
                    <button
                      type="button"
                      className={"model-delete" + (isConfirming ? " confirm" : "")}
                      disabled={switchingLocked}
                      title={
                        isConfirming
                          ? `Click again to delete ${m.shortName} (frees ${freeLabel})`
                          : `Delete ${m.shortName} (frees ${freeLabel}; shared files stay intact)`
                      }
                      aria-label={
                        isConfirming
                          ? `Confirm delete ${m.name}`
                          : `Delete ${m.name}`
                      }
                      onClick={ev => {
                        ev.stopPropagation()
                        handleDelete(m)
                      }}
                    >
                      {isConfirming ? (
                        <>Delete {m.uniqueBytes > 0 ? freeLabel : ""}</>
                      ) : (
                        <Trash2 size={14} />
                      )}
                    </button>
                  )}
                </div>
              )
            })}
          </div>

          <div className="model-menu-foot">
            {e.modelId === "sw1"
              ? "SW 1 runs camera-only (no Faint Whisper Boost)."
              : "Shared visual & language weights are preserved on delete."}
          </div>
        </div>
      )}

      <button
        type="button"
        className="model model-trigger"
        disabled={triggerDisabled}
        aria-expanded={open}
        aria-haspopup="dialog"
        title={
          dictating
            ? "Stop dictation before switching models"
            : "Switch, download, or manage local models"
        }
        onClick={() => setOpen(v => !v)}
      >
        <div className="chip">
          {dl || e.loading ? <LoaderCircle size={17} className="spin" /> : <Cpu size={18} />}
          <i className={"dot" + (e.ready && e.loaded && !e.loading && !dl ? "" : " idle")} />
        </div>
        <div className="model-copy">
          <strong>{modelName}</strong>
          <small>{modelSubtitle}</small>
          {dl && (
            <div className="model-mini-bar">
              <div style={{ width: `${Math.max(4, dl.pct || 0)}%` }} />
            </div>
          )}
        </div>
        <ChevronUp size={15} className="model-caret" />
      </button>
    </div>
  )
}
