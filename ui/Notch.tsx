import { useEffect, useState } from "react"
import { AlertCircle, Check, LoaderCircle } from "lucide-react"
import { useEvents } from "./engine"

export function Timer({since}: {since: number}) {
  const [elapsed, setElapsed] = useState(0)
  useEffect(() => {
    const id = setInterval(() => setElapsed(Math.floor((Date.now()-since)/1000)), 500)
    return () => clearInterval(id)
  }, [since])
  return <time>{String(Math.floor(elapsed / 60)).padStart(2, "0")}:{String(elapsed % 60).padStart(2, "0")}</time>
}

export function Notch() {
  const [since, setSince] = useState(0)
  const [phase, setPhase] = useState("opening")
  const [text, setText] = useState("")
  const [warn, setWarn] = useState(false)
  useEvents(event => {
    switch (event.type) {
      case "started":
        setSince(Date.now())
        setWarn(false)
        setText("")
        setPhase("opening")
        break
      case "loading": setPhase("loading"); break
      case "bound": setPhase(p => p === "loading" ? p : "waiting"); break
      case "tracking": setPhase("watching"); break
      case "warning": setWarn(true); break
      case "caption": setText(event.text); break
      case "stopping": setPhase("stopping"); break
      case "error":
      case "offline": setText(event.message); setWarn(true); break
      case "done":
        setPhase("done")
        setText(event.text)
        break
    }
  })
  const done = phase === "done"
  const pending = phase === "stopping" || phase === "opening" || phase === "waiting" || phase === "loading"
  const message = done ? "No words detected" : phase === "stopping" ? "Finishing…" :
    phase === "loading" ? "Loading model…" :
    pending ? "Opening camera…" : "Ready to read your lips"
  return <div className="island" key={since}>
    <div className="island-line">
      {warn ? <AlertCircle size={18} color="#ffca89"/> : done ? <Check size={19}/> :
        pending ? <LoaderCircle className="spin" size={17}/> :
        <span className="bars"><i/><i/><i/><i/><i/></span>}
      <span className="island-text"><span>{text || message}</span></span>
      {!done && since > 0 && <Timer since={since}/>}
    </div>
    {warn && <div className="island-warning">Typing paused · Review in Silent Whisper</div>}
  </div>
}
