import { invoke } from "@tauri-apps/api/core"
import { Button, Glass, SegmentedControl, Switch } from "glisse"
import { Camera, ChevronDown, FlipHorizontal2, Keyboard, Monitor, Moon, Pencil, Power, Sun, Waves } from "lucide-react"
import { useRef, useState, type KeyboardEvent, type ReactNode } from "react"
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

export function Settings({session:s}: {session:Session}) {
  const busy = !!s.engine.mode
  return <div className="settings">
    <h2>Dictation</h2>
    <Glass className="group">
      <Row icon={<Keyboard/>} label="Global shortcut" hint="Press once to start and again to finish.">
        <Recorder session={s}/>
      </Row>
      <Row icon={<Waves/>} label="Whisper mode · Experimental"
        hint="Detect smaller mouth movements. Accuracy varies.">
        <Switch aria-label="Whisper mode" checked={s.settings.whisper} disabled={busy}
          onCheckedChange={whisper => s.save({whisper})}/>
      </Row>
    </Glass>
    <h2>Camera</h2>
    <Glass className="group">
      <Row icon={<Camera/>} label="Video source" hint="Choose the camera index to use next time.">
        <div className="select"><select aria-label="Video source" disabled={busy} value={s.settings.camera}
          onChange={e => s.save({camera:Number(e.target.value)})}>
          {Array.from({length:10}, (_,id) => <option key={id} value={id}>{id === 0 ? "Default camera" : "Camera " + id}</option>)}
        </select><ChevronDown size={14}/></div>
      </Row>
      <Row icon={<FlipHorizontal2/>} label="Mirror preview" hint="Only changes the image you see.">
        <Switch aria-label="Mirror preview" checked={s.settings.mirror}
          onCheckedChange={mirror => s.save({mirror})}/>
      </Row>
    </Glass>
    <h2>Appearance</h2>
    <Glass className="group">
      <Row icon={<Sun/>} label="Theme" hint="Light, dark or match Windows."><Theme session={s}/></Row>
    </Glass>
    <div className="quit"><span>Closing the window keeps the shortcut active in the tray.</span>
      <Button icon={<Power size={15}/>} onClick={() => invoke("quit")} disabled={busy}>Quit app</Button>
    </div>
  </div>
}
