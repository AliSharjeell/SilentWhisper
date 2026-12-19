import { invoke } from "@tauri-apps/api/core"
import { Button, SegmentedControl, Switch } from "glisse"
import {
  BookOpen, Camera, ChevronDown, Download, FlipHorizontal2, Keyboard, LoaderCircle,
  Mic, Monitor, Moon, Pencil, Plus, Power, RefreshCw, Sparkles, Sun, Timer, X
} from "lucide-react"
import { useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react"
import type { Preferences, Session } from "./engine"

export function Keys({shortcut}: {shortcut:string}) {
  return <span className="keys">{shortcut ? shortcut.split("+").map(key =>
    <kbd key={key}>{key.replace(/^(Key|Digit)/,"")}</kbd>) : "Set shortcut"}</span>
}

export function Recorder({session}: {session:Session}) {
  const [armed, setArmed] = useState(false)
  const control = useRef<HTMLButtonElement>(null)
  function record(e: KeyboardEvent) {
    if (!armed) return
    e.preventDefault()
    e.stopPropagation()
    if (e.code === "Escape") { control.current?.blur(); return }
    if (e.repeat || /^(Alt|Shift|Control|Meta)/.test(e.code)) return
    if (!e.ctrlKey && !e.altKey && !e.shiftKey || e.metaKey ||
        !/^(Key[A-Z]|Digit[0-9]|Space|F([1-9]|1[0-9]|2[0-4])|Arrow(Up|Down|Left|Right)|Enter|Tab)$/.test(e.code)) {
      session.setNotice("Press Ctrl, Shift or Alt with a letter, number, function key or Space.")
      return
    }
    const chord = [e.ctrlKey && "Ctrl", e.altKey && "Alt", e.shiftKey && "Shift", e.code].filter(Boolean).join("+")
    setArmed(false)
    session.save({shortcut:chord})
  }
  return <button ref={control} className="shortcut" aria-label="Record shortcut"
    title={armed ? "Escape to cancel" : "Change shortcut"} disabled={!!session.engine.mode}
    onBlur={() => setArmed(false)} onClick={() => setArmed(!armed)} onKeyDown={record}>
    {armed ? <span className="recording">Press keys…</span> :
      <><Keys shortcut={session.settings.shortcut}/><Pencil size={14}/></>}
  </button>
}

export function Theme({session}: {session:Session}) {
  return <SegmentedControl aria-label="Color theme" value={session.settings.theme}
    onValueChange={v => session.save({theme:v as Preferences["theme"]})}
    items={[{value:"light", label:<Sun size={16} aria-label="Light"/>},
      {value:"dark",label:<Moon size={16} aria-label="Dark"/>},
      {value:"system",label:<Monitor size={16} aria-label="System"/>}]}/>
}

function Row({icon, label, hint, children}: {
  icon:ReactNode, label:string, hint:string, children:ReactNode
}) {
  return <div className="row">{icon}<div><strong>{label}</strong><p>{hint}</p></div>{children}</div>
}

function Vocabulary({session:s}: {session:Session}) {
  const [draft, setDraft] = useState("")
  const [saving, setSaving] = useState(false)
  const words = s.settings.vocabulary
  const disabled = saving || !!s.engine.mode
  async function add() {
    const combined = new Map<string, string>()
    for (const word of [...words, ...draft.split(/[,\n]+/)]) {
      const term = word.trim().replace(/\s+/g, " ")
      if (term) combined.set(term.toLowerCase().replaceAll(" ", ""), term)
    }
    setSaving(true)
    if (await s.save({vocabulary:[...combined.values()]})) setDraft("")
    setSaving(false)
  }
  return <div className="group vocabulary">
    <Row icon={<BookOpen/>} label="Personal vocabulary"
      hint="Give names and technical terms priority when your lip movements match.">
      <small>{words.length} / 256</small>
    </Row>
    <form onSubmit={event => { event.preventDefault(); void add() }}>
      <input aria-label="Add personal vocabulary" value={draft} disabled={disabled}
        placeholder="Add words separated by commas, e.g. GitHub, Figma"
        maxLength={12544} spellCheck={false} onChange={e => setDraft(e.target.value)}/>
      <Button type="submit" icon={<Plus size={16}/>} disabled={disabled || !draft.trim()}>Add</Button>
    </form>
    {words.length > 0 && <div className="terms">{words.map(word =>
      <button key={word} disabled={disabled} title={"Remove " + word}
        aria-label={"Remove " + word} onClick={() => s.save({vocabulary:words.filter(w => w !== word)})}>
        {word}<X size={13}/>
      </button>)}</div>}
  </div>
}

export function Settings({session:s}: {session:Session}) {
  const busy = !!s.engine.mode
  const cameras = s.devices.cameras
  const microphones = s.devices.microphones
  const u = s.appUpdate

  useEffect(() => {
    s.refreshDevices()
  }, [])

  const defaultMic = microphones.find(m => m.isDefault) || microphones[0]
  const selectedCamera = cameras.some(c => c.index === s.settings.camera)
    ? s.settings.camera
    : (cameras[0]?.index ?? 0)
  const selectedMic = s.settings.microphone && microphones.some(m => m.name === s.settings.microphone)
    ? s.settings.microphone
    : ""

  const updateBusy = u.status === "checking" || u.status === "downloading" || u.status === "installing"
  const hasUpdate = !!u.latestVersion && ["available", "downloading", "ready"].includes(u.status)

  const updateHint = u.status === "checking"
    ? "Checking GitHub releases…"
    : u.status === "downloading"
      ? `Downloading v${u.latestVersion} (${u.downloadPct}%)…`
      : u.status === "installing"
        ? `Installing v${u.latestVersion}…`
        : u.status === "ready"
          ? `v${u.latestVersion} downloaded and ready to install.`
          : u.status === "available"
            ? `v${u.latestVersion} is available (currently v${u.currentVersion}).`
            : u.status === "up_to_date"
              ? `You're on the latest version (v${u.currentVersion}).`
              : u.status === "error" && u.error
                ? u.error
                : `Current version v${u.currentVersion} · checks GitHub automatically.`

  return <div className="settings">
    <h2>Dictation</h2>
    <div className="group">
      <Row icon={<Keyboard/>} label="Global shortcut" hint="Press once to start and again to finish.">
        <Recorder session={s}/>
      </Row>
      <Row icon={<Mic/>} label="Faint Whisper Boost · Audio-Visual"
        hint={s.engine.modelId === "sw1"
          ? "Unavailable on Silent Whisper 1 (camera-only). Switch to SW 3.5, 3 Pro, 3 Flash, or SW 2 to enable."
          : "On by default. Fuses local faint whispers with lip & jaw reading. Turn off for camera-only mode."}>
        <Switch aria-label="Faint Whisper Boost"
          checked={s.engine.modelId !== "sw1" && !!s.settings.faintWhisper}
          disabled={busy || s.engine.modelId === "sw1"}
          onCheckedChange={faintWhisper => s.save({faintWhisper})}/>
      </Row>
    </div>

    <h2>Vocabulary</h2>
    <Vocabulary session={s}/>

    <div className="section-head">
      <h2>Camera &amp; Microphone</h2>
      <button className="refresh-btn" title="Refresh detected devices" disabled={busy}
        onClick={() => s.refreshDevices()}>
        <RefreshCw size={13}/> Refresh
      </button>
    </div>
    <div className="group">
      <Row icon={<Camera/>} label="Camera" hint="Only cameras detected by Windows are listed.">
        <div className="select">
          <select aria-label="Camera" disabled={busy || cameras.length === 0} value={selectedCamera}
            onChange={e => s.save({camera:Number(e.target.value)})}>
            {cameras.length === 0 ? (
              <option value={0}>No camera detected</option>
            ) : (
              cameras.map(cam => (
                <option key={cam.index} value={cam.index}>
                  {cam.name}{cam.isDefault ? " (Default)" : ""}
                </option>
              ))
            )}
          </select>
          <ChevronDown size={14}/>
        </div>
      </Row>
      <Row icon={<Mic/>} label="Microphone" hint="Used only when Faint Whisper Boost is enabled.">
        <div className="select">
          <select aria-label="Microphone" disabled={busy || microphones.length === 0} value={selectedMic}
            onChange={e => s.save({microphone:e.target.value})}>
            {microphones.length === 0 ? (
              <option value="">No microphone detected</option>
            ) : (
              <>
                <option value="">
                  {defaultMic ? `Default (${defaultMic.name})` : "System default"}
                </option>
                {microphones.map(mic => (
                  <option key={mic.name} value={mic.name}>
                    {mic.name}
                  </option>
                ))}
              </>
            )}
          </select>
          <ChevronDown size={14}/>
        </div>
      </Row>
      <Row icon={<FlipHorizontal2/>} label="Mirror preview" hint="Only changes the image you see.">
        <Switch aria-label="Mirror preview" checked={s.settings.mirror}
          onCheckedChange={mirror => s.save({mirror})}/>
      </Row>
      <Row icon={<Timer/>} label="Unload camera &amp; model"
        hint="Keep warm for fast shortcuts, then release when unused.">
        <div className="select"><select aria-label="Unload delay" disabled={busy}
          value={s.settings.unloadMinutes}
          onChange={e => s.save({unloadMinutes:Number(e.target.value)})}>
          <option value={0}>Immediately</option>
          <option value={1}>After 1 minute</option>
          <option value={5}>After 5 minutes</option>
          <option value={15}>After 15 minutes</option>
          <option value={30}>After 30 minutes</option>
          <option value={-1}>Never</option>
        </select><ChevronDown size={14}/></div>
      </Row>
    </div>

    <h2>Updates</h2>
    <div className="group">
      <Row icon={<Sparkles/>} label="Silent Whisper updates" hint={u.error || updateHint}>
        <div className="update-row-actions">
          {u.error && !hasUpdate && !updateBusy && (
            <button className="update-later" onClick={s.openUpdatePage}>GitHub Releases</button>
          )}
          {hasUpdate && (
            <Button
              icon={u.readyToInstall ? <RefreshCw size={15}/> : <Download size={15}/>}
              disabled={busy || u.status === "downloading" || u.status === "installing"}
              onClick={() => u.readyToInstall ? s.installUpdate() : s.setUpdatePopupOpen(true)}
            >
              {u.readyToInstall ? `Restart & install v${u.latestVersion}` : `Update v${u.latestVersion}`}
            </Button>
          )}
          <Button
            icon={u.status === "checking" ? <LoaderCircle size={15} className="spin"/> : <RefreshCw size={15}/>}
            disabled={updateBusy}
            onClick={() => s.checkForUpdates()}
          >
            {u.status === "checking" ? "Checking…" : "Check for updates"}
          </Button>
        </div>
      </Row>
      <Row icon={<Download/>} label="Automatic updates"
        hint="Check GitHub every 2 hours and pre-download new releases automatically.">
        <Switch aria-label="Automatic updates" checked={s.settings.autoUpdate}
          onCheckedChange={autoUpdate => s.save({autoUpdate})}/>
      </Row>
    </div>

    <h2>Appearance</h2>
    <div className="group">
      <Row icon={<Sun/>} label="Theme" hint="Light, dark or match Windows."><Theme session={s}/></Row>
    </div>
    <div className="quit"><span>Closing the window keeps the shortcut active in the tray.</span>
      <Button icon={<Power size={15}/>} onClick={() => invoke("quit")} disabled={busy}>Quit app</Button>
    </div>
  </div>
}
