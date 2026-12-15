import { invoke } from "@tauri-apps/api/core"
import { listen } from "@tauri-apps/api/event"
import { useEffect, useState } from "react"

export type Preferences = {
  shortcut: string
  whisper: boolean
  faintWhisper: boolean
  camera: number
  theme: "light" | "dark" | "system"
  mirror: boolean
  vocabulary: string[]
  unloadMinutes: number
}
type Mode = "" | "test" | "live" | "replay"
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
}
export type Frame = {
  type: "preview"
  jpg: string
  center: [number, number] | null
  fps: number
  active: boolean
}
export type Update = Frame |
  { type: "ready", replay: boolean, loaded?: boolean } |
  { type: "onboarding", needsPython?: boolean, needsUv?: boolean, missingBytes?: number, repo?: string } |
  { type: "download", stage?: Stage, file: string, done: number, total: number, pct: number, speedBps?: number, etaSec?: number } |
  { type: "onboarding_error", message: string } |
  { type: "started", mode: Mode, shortcut: string } |
  { type: "caption", text: string, final: boolean, ms: number } |
  { type: "done", text: string, canLearn: boolean } |
  { type: "learned" | "loading" | "unloaded" } |
  { type: "warning" | "error" | "offline", message: string } |
  { type: "bound" | "stopping" | "tracking" }

export function useEvents(callback: (event: Update) => void, mount?: () => void) {
  useEffect(() => {
    let active = true
    const release = listen<Update>("engine", ({payload}) => { if (active) callback(payload) })
    release.then(() => { if (active) mount?.() })
    return () => { active = false; release.then(fn => fn()) }
  }, [])
}

export function useEngine() {
  const [settings, setSettings] = useState<Preferences>({
    shortcut: "", camera: 0, whisper: false, faintWhisper: false, mirror: true, theme: "dark", vocabulary: [], unloadMinutes: 5
  })
  const [engine, setEngine] = useState<Engine>({
    ready: false, loaded: false, loading: false, onboarding: false, needsPython: false, needsUv: false,
    downloading: false, stage: "", downloadFile: "", downloadPct: 0, downloadDone: 0, downloadTotal: 0,
    downloadSpeed: 0, downloadEta: null, onboardingError: null, repo: "alisharjeell/silent-whisper-v1",
    mode: "", stopping: false, replay: false, failure: null
  })
  const [notice, setNotice] = useState("")
  const [frame, setFrame] = useState<Frame>()
  const [text, setText] = useState("")
  const [draft, setDraft] = useState(false)
  const [latency, setLatency] = useState(0)
  const [since, setSince] = useState(0)
  const [writing, setWriting] = useState(false)
  const [example, setExample] = useState("")
  const [learned, setLearned] = useState(false)

  useEvents(event => {
    switch(event.type) {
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
          onboardingError: null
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
            downloadEta: event.etaSec ?? null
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
        setEngine(s => ({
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
          replay: event.replay
        }))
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
    invoke<{settings: Preferences, engine: Engine}>("snapshot").then(snapshot => {
      setSettings(snapshot.settings)
      setEngine(snapshot.engine)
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
      const result = await invoke<Preferences>("save", {settings: {...settings, ...patch}})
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
  function installModels() {
    setEngine(s => ({...s, downloading: true, onboardingError: null}))
    invoke("install_models").catch(error =>
      setEngine(s => ({...s, downloading: false, onboardingError: String(error)}))
    )
  }
  return {settings, engine, notice, frame, text, since, draft, latency, writing,
    toggle, setText, setNotice, save, correct, installModels, example, learned}
}

export type Session = ReturnType<typeof useEngine>
