import { Button } from "glisse"
import { Check, Copy, FlipHorizontal2, LoaderCircle, Maximize, Minimize, ScanFace, Square, Trash2, Video, VideoOff } from "lucide-react"
import { useEffect, useRef, useState } from "react"
import { Timer } from "./Notch"
import type { Session } from "./engine"

function Transcript({session:s}: {session:Session}) {
  const [copied, setCopied] = useState(false)
  const area = useRef<HTMLTextAreaElement>(null)
  useEffect(() => {
    if (area.current && s.engine.mode) area.current.scrollTop = area.current.scrollHeight
    setCopied(false)
  }, [s.text])
  async function copy() {
    try {
      await navigator.clipboard.writeText(s.text)
      setCopied(true)
      setTimeout(() => setCopied(false), 1650)
    } catch { s.setNotice("Select the transcript and press Ctrl+C to copy.") }
  }
  const count = s.text.trim().split(/\s+/).filter(Boolean).length
  return <section className="transcript">
    <header><h2>Transcript</h2>
      {s.writing && <span className="typing">Typing live</span>}
      <span className="spacer"/>
      <button title="Clear transcript" aria-label="Clear transcript" className="icon"
        disabled={!s.text || !!s.engine.mode} onClick={() => s.setText("")}><Trash2 size={16}/></button>
      <button className="copy" onClick={copy} disabled={!s.text}>
        {copied ? <Check size={15}/> : <Copy size={15}/>}{copied ? "Copied" : "Copy"}</button>
    </header>
    <textarea aria-label="Transcript" ref={area} readOnly={!!s.engine.mode}
      spellCheck={false} value={s.text} className={s.draft ? "draft" : ""}
      onChange={e => s.setText(e.target.value)}
      placeholder={s.engine.mode ? "Mouth a few words to begin…" : "Your words will appear here…"} />
    <footer><span>{count} {count === 1 ? "word" : "words"}</span>
      {s.latency > 0 && <span>{s.latency} ms decode</span>}
      <span className="spacer"/>{s.draft && "Live draft"}
      {s.learned && <span className="typing">Correction saved on this device</span>}
      {s.example && s.text.trim() && (s.text === s.example ?
        <span>Edit this phrase to teach a correction</span> :
        <button className="typing" title="Save a local text correction for future recognition"
          onClick={s.correct}><Check size={14}/> Save correction</button>)}
    </footer>
  </section>
}

export function Studio({session:s}: {session:Session}) {
  const [large, setLarge] = useState(false)
  const {engine:e, frame:f, settings:p} = s
  const active = !!e.mode
  const busy = e.stopping || !e.ready
  const waiting = active && !f
  useEffect(() => {
    function close(event:KeyboardEvent) { if (event.key === "Escape") setLarge(false) }
    window.addEventListener("keydown", close)
    return () => window.removeEventListener("keydown", close)
  }, [])
  const status = !active ? "Camera off" : e.stopping ? "Finishing" : !f ? "Opening camera" :
    e.mode === "live" ? "Dictating" : "Camera preview"
  return <div className="studio">
    <section className={"camera" + (large ? " expanded" : "")}>
      {f && <div className="view" style={{aspectRatio:"16/9"}}>
        <img alt="Live camera preview" src={"data:image/jpeg;base64," + f.jpg}
          style={{transform:p.mirror ? "scaleX(-1)" : undefined}}/>
        {f.center && <span className={"reticle" + (f.active ? " speaking" : "")}
          style={{left:(p.mirror ? 1-f.center[0] : f.center[0])*100+"%",top:f.center[1]*100+"%"}}/>}
      </div>}
      <header>
        <span className="camera-label">{active ? <i className="dot"/> : <VideoOff size={15}/>}
          {status}{f && f.fps > 0 ? "  ·  " + f.fps + " fps" : ""}</span>
        <span className="spacer"/>
        <button className="icon" title="Mirror preview" aria-label="Mirror preview" aria-pressed={p.mirror}
          onClick={() => s.save({mirror:!p.mirror})}><FlipHorizontal2 size={17}/></button>
        <button className="icon" title={large ? "Restore preview" : "Expand preview"}
          aria-label="Resize preview" onClick={() => setLarge(!large)}>
          {large ? <Minimize size={17}/> : <Maximize size={17}/>}
        </button>
      </header>
      {!active && <div className="start">
        <Button size="lg" className="camera-start" icon={<Video size={18}/>} disabled={busy}
          onClick={() => s.toggle()}>Preview camera</Button>
      </div>}
      {waiting && <LoaderCircle className="spin" size={28}/>}
      {active && <footer>
        <span className="camera-label"><ScanFace size={16}/>{!f ? "Starting…" : !f.center ? "Find your face" :
          f.active ? "Reading lips" : "Face in view"}</span>
        <button className="stop" onClick={() => s.toggle()} disabled={e.stopping}>
          <Square size={12} fill="currentColor"/> {e.stopping ? "Finishing" : "Stop"}</button>
        <span className="camera-label"><Timer since={s.since}/></span>
      </footer>}
      {large && active && s.text && <div className="subtitles">{s.text.slice(-110)}</div>}
    </section>
    <Transcript session={s}/>
  </div>
}
