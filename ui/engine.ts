import { invoke } from "@tauri-apps/api/core"
import { listen } from "@tauri-apps/api/event"
import { useEffect, useRef, useState } from "react"

export type ModelId = "sw35" | "sw3-pro" | "sw3-flash" | "sw2" | "sw1"

export type ModelInfo = {
  id: ModelId
  name: string
  shortName: string
  badge: string
  description: string
  repo: string
  installed: boolean
  active: boolean
  selected: boolean
  totalBytes: number
  missingBytes: number
  uniqueBytes: number
  canDelete: boolean
  supportsFaintWhisper: boolean
}

export type ModelDownload = {
  modelId: string
  modelName: string
  file: string
  done: number
  total: number
  pct: number
  speedBps?: number
  etaSec?: number
}

export const DEFAULT_MODELS: ModelInfo[] = [
  {
    id: "sw35",
    name: "Silent Whisper 3.5",
    shortName: "SW 3.5",
    badge: "Recommended",
    description: "Grid1 visual model with Pro whisper recognition",
    repo: "alisharjeell/SilentWhisper3.5",
    installed: false,
    active: false,
    selected: true,
    totalBytes: 1_260_251_218,
    missingBytes: 1_260_251_218,
    uniqueBytes: 0,
    canDelete: false,
    supportsFaintWhisper: true,
  },
  {
    id: "sw3-pro",
    name: "Silent Whisper 3 Pro",
    shortName: "SW 3 Pro",
    badge: "Pro",
    description: "Original 3 Pro visual and whisper models",
    repo: "alisharjeell/SilentWhisper3",
    installed: false,
    active: false,
    selected: false,
    totalBytes: 1_150_658_157,
    missingBytes: 1_150_658_157,
    uniqueBytes: 0,
    canDelete: false,
    supportsFaintWhisper: true,
  },
  {
    id: "sw3-flash",
    name: "Silent Whisper 3 Flash",
    shortName: "SW 3 Flash",
    badge: "Fast <1s",
    description: "Fastest SW 3 · 9.3% Whisper WER at 763 ms CPU",
    repo: "alisharjeell/SilentWhisper3",
    installed: false,
    active: false,
    selected: false,
    totalBytes: 860_795_894,
    missingBytes: 860_795_894,
    uniqueBytes: 0,
    canDelete: false,
    supportsFaintWhisper: true,
  },
  {
    id: "sw2",
    name: "Silent Whisper 2",
    shortName: "SW 2",
    badge: "Legacy",
    description: "v2 hybrid Conformer + Tiny Faint Whisper",
    repo: "alisharjeell/SilentWhisper2",
    installed: false,
    active: false,
    selected: false,
    totalBytes: 742_271_906,
    missingBytes: 742_271_906,
    uniqueBytes: 0,
    canDelete: false,
    supportsFaintWhisper: true,
  },
  {
    id: "sw1",
    name: "Silent Whisper 1",
    shortName: "SW 1",
    badge: "Classic",
    description: "Original v1 camera-only CTC · lightest install",
    repo: "alisharjeell/SilentWhisper1",
    installed: false,
    active: false,
    selected: false,
    totalBytes: 570_074_785,
    missingBytes: 570_074_785,
    uniqueBytes: 0,
    canDelete: false,
    supportsFaintWhisper: false,
  },
]

export function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 MB"
  const gib = bytes / (1024 * 1024 * 1024)
  if (gib >= 1) return `${gib.toFixed(2)} GB`
  const mib = bytes / (1024 * 1024)
  if (mib >= 10) return `${Math.round(mib)} MB`
  return `${Math.max(1, Math.round(mib))} MB`
}

export function modelNameFor(id: string | undefined, list: ModelInfo[] = DEFAULT_MODELS): string {
  const hit = list.find(m => m.id === id) || DEFAULT_MODELS.find(m => m.id === id)
  return hit ? hit.name : "Silent Whisper 3.5"
}

export type Preferences = {
  shortcut: string
  whisper: boolean
  faintWhisper: boolean
  model: string
  camera: number
  microphone: string
  theme: "light" | "dark" | "system"
  mirror: boolean
  vocabulary: string[]
  unloadMinutes: number
  autoUpdate: boolean
}

export type CameraDevice = {
  index: number
  name: string
  isDefault: boolean
}

export type MicrophoneDevice = {
  name: string
  isDefault: boolean
}

export type Devices = {
  cameras: CameraDevice[]
  microphones: MicrophoneDevice[]
}

export type AppUpdateStatus =
  | "idle"
  | "checking"
  | "available"
  | "downloading"
  | "ready"
  | "installing"
  | "up_to_date"
  | "error"

export type AppUpdate = {
  status: AppUpdateStatus
  currentVersion: string
  latestVersion: string | null
  releaseName: string | null
  releaseNotes: string | null
  releaseUrl: string
  publishedAt: string | null
  assetName: string | null
  assetSize: number
  downloadPct: number
  downloadDone: number
  downloadTotal: number
  downloadSpeed: number
  readyToInstall: boolean
  lastChecked: number | null
  error: string | null
}

type Mode = "" | "test" | "live" | "replay" | "video"
export type CaptureMonitor = { id: string, name: string, width: number, height: number, primary: boolean }
export type CaptureWindow = { id: number, title: string }
export type CaptureSources = { monitors: CaptureMonitor[], windows: CaptureWindow[] }
type Stage = "" | "idle" | "uv" | "python" | "models" | "loading"
type Engine = {
  ready: boolean
  loaded: boolean
  loading: boolean
  onboarding: boolean
  needsPython: boolean
  needsUv: boolean
  downloading: boolean
  stage: Stage
  downloadFile: string
  downloadPct: number
  downloadDone: number
  downloadTotal: number
  downloadSpeed: number
  downloadEta: number | null
  onboardingError: string | null
  repo: string
  mode: Mode
  stopping: boolean
  replay: boolean
  failure: string | null
  modelId: string
  modelName: string
  models: ModelInfo[]
  modelDownload: ModelDownload | null
}
export type Frame = {
  type: "preview"
  jpg: string
  center: [number, number] | null
  fps: number
  active: boolean
}
export type Update = Frame |
  { type: "devices", cameras: CameraDevice[], microphones: MicrophoneDevice[] } |
  { type: "models", activeModel: string, models: ModelInfo[] } |
  { type: "model_download", stage?: Stage, modelId: string, modelName: string, file: string, done: number, total: number, pct: number, speedBps?: number, etaSec?: number } |
  { type: "model_download_done", modelId: string } |
  { type: "model_download_error", modelId: string, message: string } |
  { type: "model_deleted", modelId: string, freedBytes: number } |
  { type: "ready", replay: boolean, loaded?: boolean, modelId?: string, modelName?: string } |
  { type: "onboarding", needsPython?: boolean, needsUv?: boolean, missingBytes?: number, repo?: string, defaultModel?: string, models?: ModelInfo[] } |
  { type: "download", stage?: Stage, modelId?: string, modelName?: string, file: string, done: number, total: number, pct: number, speedBps?: number, etaSec?: number } |
  { type: "onboarding_error", message: string } |
  { type: "started", mode: Mode, shortcut: string } |
  { type: "caption", text: string, final: boolean, ms: number } |
  { type: "done", text: string, canLearn: boolean } |
  { type: "learned" | "loading" | "unloaded" } |
  { type: "warning" | "error" | "offline", message: string } |
  { type: "bound" | "stopping" | "tracking" } |
  { type: "capture_sources", monitors: CaptureMonitor[], windows: CaptureWindow[] }

export function useEvents(callback: (event: Update) => void, mount?: () => void) {
  useEffect(() => {
    let active = true
    const release = listen<Update>("engine", ({payload}) => { if (active) callback(payload) })
    release.then(() => { if (active) mount?.() })
    return () => { active = false; release.then(fn => fn()) }
  }, [])
}

const DEFAULT_UPDATE: AppUpdate = {
  status: "idle",
  currentVersion: "3.5.0",
  latestVersion: null,
  releaseName: null,
  releaseNotes: null,
  releaseUrl: "https://github.com/AliSharjeell/SilentWhisper/releases",
  publishedAt: null,
  assetName: null,
  assetSize: 0,
  downloadPct: 0,
  downloadDone: 0,
  downloadTotal: 0,
  downloadSpeed: 0,
  readyToInstall: false,
  lastChecked: null,
  error: null,
}

export function useEngine() {
  const [settings, setSettings] = useState<Preferences>({
    shortcut: "", camera: 0, microphone: "", whisper: false, faintWhisper: true, model: "sw35",
    mirror: true, theme: "dark", vocabulary: [], unloadMinutes: 5, autoUpdate: true
  })
  const [engine, setEngine] = useState<Engine>({
    ready: false, loaded: false, loading: false, onboarding: false, needsPython: false, needsUv: false,
    downloading: false, stage: "", downloadFile: "", downloadPct: 0, downloadDone: 0, downloadTotal: 0,
    downloadSpeed: 0, downloadEta: null, onboardingError: null, repo: "alisharjeell/SilentWhisper3",
    mode: "", stopping: false, replay: false, failure: null,
    modelId: "sw35", modelName: "Silent Whisper 3.5", models: DEFAULT_MODELS, modelDownload: null
  })
  const [devices, setDevices] = useState<Devices>({ cameras: [], microphones: [] })
  const [captureSources, setCaptureSources] = useState<CaptureSources>({ monitors: [], windows: [] })
  const [appUpdate, setAppUpdate] = useState<AppUpdate>(DEFAULT_UPDATE)
  const [updatePopupOpen, setUpdatePopupOpen] = useState(false)
  const dismissedVersionRef = useRef<string | null>(null)
  const [notice, setNotice] = useState("")
  const [frame, setFrame] = useState<Frame>()
  const [text, setText] = useState("")
  const [draft, setDraft] = useState(false)
  const [latency, setLatency] = useState(0)
  const [since, setSince] = useState(0)
  const [writing, setWriting] = useState(false)
  const [example, setExample] = useState("")
  const [learned, setLearned] = useState(false)

  function applyAppUpdate(next: AppUpdate) {
    setAppUpdate(next)
    if (!next.latestVersion || next.status === "up_to_date") setUpdatePopupOpen(false)
    if (
      next.latestVersion &&
      (next.status === "available" || next.status === "ready") &&
      dismissedVersionRef.current !== next.latestVersion
    ) {
      setUpdatePopupOpen(true)
    }
  }

  useEffect(() => {
    let active = true
    const release = listen<AppUpdate>("app-update", ({payload}) => {
      if (active) applyAppUpdate(payload)
    })
    return () => { active = false; release.then(fn => fn()) }
  }, [])

  useEvents(event => {
    switch(event.type) {
      case "devices":
        setDevices({
          cameras: Array.isArray(event.cameras) ? event.cameras : [],
          microphones: Array.isArray(event.microphones) ? event.microphones : [],
        })
        break
      case "models": {
        const list = Array.isArray(event.models) && event.models.length > 0 ? event.models : DEFAULT_MODELS
        const activeId = event.activeModel || "sw35"
        setEngine(s => ({
          ...s,
          modelId: activeId,
          modelName: modelNameFor(activeId, list),
          models: list,
        }))
        setSettings(p => (p.model === activeId ? p : { ...p, model: activeId }))
        break
      }
      case "model_download":
        setEngine(s => ({
          ...s,
          modelDownload: {
            modelId: event.modelId,
            modelName: event.modelName || modelNameFor(event.modelId, s.models),
            file: event.file,
            done: event.done,
            total: event.total,
            pct: event.pct,
            speedBps: event.speedBps ?? 0,
            etaSec: event.etaSec,
          },
        }))
        break
      case "model_download_done":
        setEngine(s => ({ ...s, modelDownload: null }))
        break
      case "model_download_error":
        setEngine(s => ({ ...s, modelDownload: null }))
        setNotice(event.message)
        break
      case "model_deleted":
        setNotice("")
        break
      case "onboarding":
        setEngine(s => ({
          ...s,
          onboarding: true,
          needsPython: !!event.needsPython,
          needsUv: !!event.needsUv,
          downloading: false,
          stage: "idle",
          downloadTotal: event.missingBytes ?? s.downloadTotal,
          downloadSpeed: 0,
          downloadEta: null,
          onboardingError: null,
          repo: event.repo ?? s.repo,
          models: Array.isArray(event.models) && event.models.length > 0 ? event.models : s.models,
        }))
        break
      case "download":
        setEngine(s => {
          const nextStage = event.stage ?? s.stage
          return {
            ...s,
            onboarding: true,
            downloading: true,
            stage: nextStage,
            needsUv: nextStage === "python" || nextStage === "models" || nextStage === "loading" ? false : s.needsUv,
            needsPython: nextStage === "models" || nextStage === "loading" ? false : s.needsPython,
            onboardingError: null,
            downloadFile: event.file,
            downloadDone: event.done,
            downloadTotal: event.total || s.downloadTotal,
            downloadPct: event.pct,
            downloadSpeed: event.speedBps ?? 0,
            downloadEta: event.etaSec ?? null,
            ...(event.modelId ? { modelId: event.modelId, modelName: event.modelName || modelNameFor(event.modelId, s.models) } : {}),
          }
        })
        break
      case "onboarding_error":
        setEngine(s => ({
          ...s,
          onboarding: true,
          downloading: false,
          downloadSpeed: 0,
          downloadEta: null,
          onboardingError: event.message
        }))
        break
      case "ready":
        setEngine(s => {
          const nextId = event.modelId || s.modelId || "sw35"
          return {
            ...s,
            ready: true,
            onboarding: false,
            needsPython: false,
            needsUv: false,
            downloading: false,
            stage: "",
            downloadSpeed: 0,
            downloadEta: null,
            onboardingError: null,
            loaded: event.loaded ?? true,
            loading: false,
            replay: event.replay,
            modelId: nextId,
            modelName: event.modelName || modelNameFor(nextId, s.models),
            modelDownload: null,
          }
        })
        if (event.modelId) {
          const nextId = event.modelId
          setSettings(p => (p.model === nextId ? p : { ...p, model: nextId }))
        }
        break
      case "loading":
        setEngine(s => ({
          ...s,
          loading: true,
          ...(s.onboarding ? { stage: "loading" as Stage, downloadFile: "Starting local AI engine…", downloadPct: 100, downloadSpeed: 0, downloadEta: null } : {})
        }))
        break
      case "unloaded":
        setEngine(s => ({...s, loaded: false, loading: false}))
        break
      case "started":
        setExample("")
        setLearned(false)
        setNotice("")
        setText("")
        setFrame(undefined)
        setLatency(0)
        setSince(Date.now())
        setWriting(false)
        setEngine(s => ({...s, mode: event.mode, stopping: false}))
        break
      case "bound": setWriting(true); break
      case "tracking": break
      case "learned":
        setNotice("")
        setLearned(true)
        setExample("")
        break
      case "capture_sources":
        setCaptureSources({
          monitors: Array.isArray(event.monitors) ? event.monitors : [],
          windows: Array.isArray(event.windows) ? event.windows : [],
        })
        break
      case "preview": setFrame(event); break
      case "caption":
        setText(event.text)
        setDraft(!event.final)
        setLatency(event.ms)
        break
      case "stopping": setEngine(s => ({...s, stopping: true})); break
      case "offline":
      case "done":
        if (event.type === "done") {
          setText(event.text)
          if (event.canLearn) setExample(event.text)
        }
        setDraft(false)
        setWriting(false)
        setFrame(undefined)
        setEngine(s => ({...s, mode: "", stopping: false,
          ...event.type === "offline" ? {ready: false, loaded: false, loading: false, failure: event.message} : {}}))
        break
      default: setNotice(event.message); setWriting(false)
    }
  }, () => {
    invoke<{settings: Preferences, engine: Engine, devices?: Devices, update?: AppUpdate}>("snapshot").then(snapshot => {
      setSettings({ ...snapshot.settings, model: snapshot.settings.model || "sw35" })
      const models = Array.isArray(snapshot.engine.models) && snapshot.engine.models.length > 0
        ? snapshot.engine.models
        : DEFAULT_MODELS
      const modelId = snapshot.engine.modelId || snapshot.settings.model || "sw35"
      setEngine({
        ...snapshot.engine,
        modelId,
        modelName: snapshot.engine.modelName || modelNameFor(modelId, models),
        models,
        modelDownload: snapshot.engine.modelDownload ?? null,
      })
      if (snapshot.devices) setDevices(snapshot.devices)
      if (snapshot.update) applyAppUpdate(snapshot.update)
    }).catch(error => setNotice(String(error)))
  })
  useEffect(() => {
    const match = matchMedia("(prefers-color-scheme: dark)")
    const apply = () => {
      document.documentElement.dataset.theme = settings.theme === "system"
        ? (match.matches ? "dark" : "light") : settings.theme
    }
    apply()
    match.addEventListener("change", apply)
    return () => match.removeEventListener("change", apply)
  }, [settings.theme])

  async function save(patch: Partial<Preferences>) {
    try {
      const result = await invoke<Preferences>("save", {settings: {...settings, ...patch, whisper: false}})
      setSettings(result)
      setNotice("")
      return true
    } catch (error) { setNotice(String(error)); return false }
  }
  function toggle(replay = false) {
    const request = engine.mode ? invoke("stop") : invoke("test", {replay})
    request.catch(error => setNotice(String(error)))
  }
  function correct() {
    invoke("correct", {text}).catch(error => setNotice(String(error)))
  }
  function installModels(modelId?: string) {
    const chosen = modelId || engine.modelId || "sw35"
    setEngine(s => ({
      ...s,
      downloading: true,
      onboardingError: null,
      modelId: chosen,
      modelName: modelNameFor(chosen, s.models),
    }))
    invoke("install_models", { modelId: chosen }).catch(error =>
      setEngine(s => ({...s, downloading: false, onboardingError: String(error)}))
    )
  }
  function selectModel(modelId: string) {
    setNotice("")
    invoke("select_model", { modelId }).catch(error => setNotice(String(error)))
  }
  function deleteModel(modelId: string) {
    setNotice("")
    invoke("delete_model", { modelId }).catch(error => setNotice(String(error)))
  }
  function refreshDevices() {
    invoke("list_devices").catch(() => {})
  }
  function refreshCaptureSources() {
    invoke("list_capture_sources").catch(error => setNotice(String(error)))
  }
  function checkForUpdates() {
    dismissedVersionRef.current = null
    invoke("check_for_updates").catch(error => {
      setAppUpdate(previous => ({ ...previous, status: "error", error: String(error) }))
    })
  }
  function openUpdatePage() {
    invoke("open_update_page").catch(error => {
      setAppUpdate(previous => ({ ...previous, error: String(error) }))
    })
  }
  function installUpdate() {
    setUpdatePopupOpen(true)
    invoke("install_update").catch(error => {
      setAppUpdate(previous => ({ ...previous, error: String(error) }))
    })
  }
  function dismissUpdate() {
    if (appUpdate.latestVersion) {
      dismissedVersionRef.current = appUpdate.latestVersion
    }
    setUpdatePopupOpen(false)
  }

  return {
    settings, engine, devices, appUpdate, updatePopupOpen, setUpdatePopupOpen,
    notice, frame, text, since, draft, latency, writing,
    toggle, setText, setNotice, save, correct, installModels, selectModel, deleteModel,
    refreshDevices, captureSources, refreshCaptureSources, checkForUpdates, installUpdate, dismissUpdate, openUpdatePage,
    example, learned
  }
}

export type Session = ReturnType<typeof useEngine>
