/// <reference types="vite/client" />
import { createRoot } from "react-dom/client"
import { useEffect, useState } from "react"
import { getCurrentWindow } from "@tauri-apps/api/window"
import { Switch } from "glisse"
import {
  AudioLines, CircleAlert, Clapperboard, Globe2, Keyboard, Mic, Minus, Settings2,
  Square, X
} from "lucide-react"
import { useEngine } from "./engine"
import { ModelPicker } from "./ModelPicker"
import { Settings, Keys, Recorder, Theme } from "./Settings"
import { Onboarding } from "./Onboarding"
import { Studio } from "./Studio"
import { VideoStudio } from "./VideoStudio"
import { Notch } from "./Notch"
import { SidebarUpdatePill, UpdateModal } from "./UpdateModal"
import logoUrl from "../docs/logo.png"
import "./style.css"

const pages = [
  {label:"Dictation", icon:AudioLines},
  {label:"Video", icon:Clapperboard},
  {label:"Settings", icon:Settings2}
]
const win = getCurrentWindow()

function App() {
  const s = useEngine()
  const [page, setPage] = useState(0)
  const {engine:e, settings:p} = s
  const alert = e.failure || s.notice
  useEffect(() => {
    if (e.mode === "test" || e.mode === "live" || e.mode === "replay") setPage(0)
  }, [e.mode])
  const activeModelMeta = e.models.find(m => m.id === e.modelId)
  const supportsFaint = activeModelMeta ? activeModelMeta.supportsFaintWhisper : e.modelId !== "sw1"
  return <div className="shell">
    <aside>
      <div className="sidebar">
        <div data-tauri-drag-region className="brand">
          <img className="brand-logo" src={logoUrl} alt="" width={26} height={26}/>
          Silent Whisper
        </div>
        <nav>{pages.map(({label,icon:Icon}, i) =>
          <button key={label} disabled={e.mode === "video" && i !== 1} aria-current={page === i ? "page" : undefined} onClick={() => setPage(i)}>
            <Icon size={18}/>{label}
            {i === 0 && (e.mode === "test" || e.mode === "live" || e.mode === "replay") && <i className="dot"/>}
            {i === 1 && e.mode === "video" && <i className="dot"/>}
          </button>)}</nav>
        <div className="spacer" data-tauri-drag-region/>
        <SidebarUpdatePill session={s}/>
        <div className="quick">
          <div><Mic size={17}/> Faint Whisper Boost
            <Switch aria-label="Faint Whisper Boost"
              title={supportsFaint ? "Optional local mic boost for faint whispers" : "Silent Whisper 1 is camera-only"}
              disabled={!!e.mode || !supportsFaint} checked={supportsFaint && !!p.faintWhisper}
              onCheckedChange={faintWhisper => s.save({faintWhisper})}/></div>
          <div><Keyboard size={17}/> Dictation shortcut</div>
          <Recorder session={s}/>
        </div>
        <ModelPicker session={s}/>
        <Theme session={s}/>
      </div>
    </aside>
    <main>
      <div className="titlebar" data-tauri-drag-region>
        <button aria-label="Minimize" onClick={() => win.minimize()}><Minus size={15}/></button>
        <button aria-label="Maximize" onClick={() => win.toggleMaximize()}><Square size={12}/></button>
        <button aria-label="Close to tray" title="Close to tray" onClick={() => win.close()}><X size={16}/></button>
      </div>
      <div className="content">
        <header className="heading" data-tauri-drag-region>
          <h1>{pages[page].label}</h1>
          <span className="language"><Globe2 size={15}/>English</span>
        </header>
        {page === 1 && <div className="hint">Play a video, or capture a screen or window, to see live captions.</div>}
        {page === 0 && <div className="hint">{e.mode === "live" ?
          <>Press <Keys shortcut={p.shortcut}/> again to finish this paragraph.</> :
          e.mode ? "Camera preview active. Text stays in this window." :
          p.shortcut ? <>Focus a text field and press <Keys shortcut={p.shortcut}/> to start dictating.</> :
          "Set a global shortcut in the sidebar to enable dictation."}</div>}
        {alert && <div className="notice"><CircleAlert size={17}/>{alert}
          {!e.failure && <button className="icon" aria-label="Dismiss" onClick={() => s.setNotice("")}><X size={14}/></button>}
        </div>}
        {e.onboarding ? <Onboarding session={s}/> : page === 2 ? <Settings session={s}/> : page === 1 ? <VideoStudio session={s}/> : <Studio session={s}/>}
      </div>
    </main>
    <UpdateModal session={s}/>
  </div>
}

createRoot(document.getElementById("root")!).render(win.label === "notch" ? <Notch/> : <App/>)
