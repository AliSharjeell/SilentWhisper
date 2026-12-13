import { invoke } from "@tauri-apps/api/core"
import { listen } from "@tauri-apps/api/event"
import { useEffect, useState } from "react"

export type Preferences = {
  shortcut: string
  whisper: boolean
  camera: number
  theme: "light" | "dark" | "system"
  mirror: boolean
  vocabulary: string[]
  unloadMinutes: number
}
type Mode = "" | "test" | "live" | "replay"
type Engine = {
  ready: boolean
  loaded: boolean
  loading: boolean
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
    shortcut: "", camera: 0, whisper: false, mirror: true, theme: "dark", vocabulary: [], unloadMinutes: 5
  })
  const [engine, setEngine] = useState<Engine>({
    ready: false, loaded: false, loading: false, mode: "", stopping: false, replay: false, failure: null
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
      case "ready":
        setEngine(s => ({...s, ready: true, loaded: event.loaded ?? true, loading: false, replay: event.replay}))
        break
      case "loading":
        setEngine(s => ({...s, loading: true}))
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
  return {settings, engine, notice, frame, text, since, draft, latency, writing,
    toggle, setText, setNotice, save, correct, example, learned}
}

export type Session = ReturnType<typeof useEngine>
