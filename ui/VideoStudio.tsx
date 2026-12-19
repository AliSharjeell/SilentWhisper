import { convertFileSrc, invoke } from "@tauri-apps/api/core"
import { Button } from "glisse"
import {
  AppWindow, Check, ChevronDown, Copy, FileVideo, LoaderCircle, Monitor, RefreshCw,
  Square, Trash2, Upload
} from "lucide-react"
import { useEffect, useRef, useState } from "react"
import type { Session } from "./engine"

type SourceKind = "file" | "monitor" | "window"

function joinText(left: string, right: string): string {
  const a = left.trim()
  const b = right.trim()
  if (!a) return b
  if (!b) return a
  return `${a} ${b}`
}

export function VideoStudio({session:s}: {session:Session}) {
  const [kind, setKind] = useState<SourceKind>("file")
  const [path, setPath] = useState("")
  const [committed, setCommitted] = useState("")
  const [monitorId, setMonitorId] = useState("")
  const [windowId, setWindowId] = useState<number | "">("")
  const [copied, setCopied] = useState(false)
  const videoRef = useRef<HTMLVideoElement>(null)
  const transcriptRef = useRef<HTMLTextAreaElement>(null)
  const wasActive = useRef(false)
  const pendingStart = useRef<number | null>(null)
  const e = s.engine
  const active = e.mode === "video"
  const busy = !e.ready || (!!e.mode && !active)
  const monitors = s.captureSources.monitors
  const windows = s.captureSources.windows
  const live = s.text.trim()
  const shown = active ? joinText(committed, s.text) : committed
  const words = shown.trim().split(/\s+/).filter(Boolean).length

  useEffect(() => {
    if (active) {
      wasActive.current = true
    } else if (wasActive.current) {
      wasActive.current = false
      if (live) setCommitted(prev => joinText(prev, live))
    }
  }, [active, live])

  useEffect(() => {
    if (transcriptRef.current && active) {
      transcriptRef.current.scrollTop = transcriptRef.current.scrollHeight
    }
    setCopied(false)
  }, [s.text, active])

  useEffect(() => {
    if (kind === "monitor" || kind === "window") s.refreshCaptureSources()
  }, [kind])

  useEffect(() => {
    if (kind === "monitor" && monitors.length > 0 && !monitors.some(m => m.id === monitorId)) {
      setMonitorId((monitors.find(m => m.primary) || monitors[0]).id)
    }
  }, [monitors, kind, monitorId])

  useEffect(() => {
    if (kind === "window" && windows.length > 0 && !windows.some(w => w.id === windowId)) {
      setWindowId(windows[0].id)
    }
  }, [windows, kind, windowId])

  useEffect(() => {
    if (active || pendingStart.current == null) return
    const time = pendingStart.current
    pendingStart.current = null
    const video = videoRef.current
    if (kind === "file" && path && video && !video.paused) startFile(time)
  }, [active, kind, path])

  function stopVideo() {
    pendingStart.current = null
    invoke("stop").catch(error => s.setNotice(String(error)))
  }

  function startFile(time: number) {
    if (!s.engine.ready || !path) return
    invoke("start_video", {
      source: { kind: "file", videoPath: path, startTime: Math.max(0, time) }
    }).catch(error => s.setNotice(String(error)))
  }

  function modeClick(next: SourceKind) {
    if (next === kind) return
    stopVideo()
    videoRef.current?.pause()
    setKind(next)
  }

  async function choose() {
    stopVideo()
    videoRef.current?.pause()
    try {
      const picked = await invoke<string | null>("pick_video")
      if (!picked) return
      setCommitted("")
      s.setText("")
      setPath(picked)
    } catch (error) {
      s.setNotice(String(error))
    }
  }

  function startCapture() {
    if (busy) return
    const source = kind === "monitor"
      ? { kind: "monitor", monitorId }
      : { kind: "window", windowId: Number(windowId) }
    invoke("start_video", { source }).catch(error => s.setNotice(String(error)))
  }

  function onPlay() {
    const video = videoRef.current
    if (!video) return
    if (!s.engine.ready) {
      video.pause()
      s.setNotice("Wait for the model to be ready.")
      return
    }
    if (active) {
      pendingStart.current = video.currentTime
      invoke("stop").catch(error => s.setNotice(String(error)))
      return
    }
    startFile(video.currentTime)
  }

  function onPause() {
    stopVideo()
  }

  function onSeeked() {
    const video = videoRef.current
    if (!video || video.paused || !active) return
    pendingStart.current = video.currentTime
    invoke("stop").catch(error => s.setNotice(String(error)))
  }

  function clear() {
    setCommitted("")
    s.setText("")
  }

  async function copy() {
    try {
      await navigator.clipboard.writeText(shown)
      setCopied(true)
      setTimeout(() => setCopied(false), 1650)
    } catch {
      s.setNotice("Select the transcript and press Ctrl+C to copy.")
    }
  }

  return <div className="studio">
    <div className="video-pane">
      <div className="source-bar">
        <div className="source-tabs">
          <button className={kind === "file" ? "on" : ""} aria-pressed={kind === "file"}
            onClick={() => modeClick("file")}><FileVideo size={15}/>Video file</button>
          <button className={kind === "monitor" ? "on" : ""} aria-pressed={kind === "monitor"}
            onClick={() => modeClick("monitor")}><Monitor size={15}/>Screen</button>
          <button className={kind === "window" ? "on" : ""} aria-pressed={kind === "window"}
            onClick={() => modeClick("window")}><AppWindow size={15}/>Window</button>
        </div>
        <span className="spacer"/>
        {kind === "file" ? (
          <Button icon={<Upload size={15}/>} disabled={active || busy} onClick={choose}>
            {path ? "Change video" : "Choose video"}
          </Button>
        ) : (
          <>
            <div className="select">
              {kind === "monitor" ? (
                <select aria-label="Screen" disabled={active || busy || monitors.length === 0}
                  value={monitorId} onChange={event => setMonitorId(event.target.value)}>
                  {monitors.length === 0
                    ? <option value="">No screens found</option>
                    : monitors.map(monitor =>
                      <option key={monitor.id} value={monitor.id}>{monitor.name}</option>)}
                </select>
              ) : (
                <select aria-label="Window" disabled={active || busy || windows.length === 0}
                  value={windowId} onChange={event => setWindowId(Number(event.target.value))}>
                  {windows.length === 0
                    ? <option value="">No windows found</option>
                    : windows.map(win =>
                      <option key={win.id} value={win.id}>{win.title}</option>)}
                </select>
              )}
              <ChevronDown size={14}/>
            </div>
            <button className="refresh-btn" title="Refresh screens and windows" disabled={active}
              onClick={() => s.refreshCaptureSources()}>
              <RefreshCw size={13}/> Refresh
            </button>
            {active ? (
              <Button icon={<Square size={12}/>} disabled={e.stopping}
                onClick={() => invoke("stop").catch(error => s.setNotice(String(error)))}>
                {e.stopping ? "Finishing" : "Stop"}
              </Button>
            ) : (
              <Button icon={<Monitor size={15}/>} disabled={busy || (kind === "monitor" ? !monitorId : !windowId)}
                onClick={startCapture}>Start capture</Button>
            )}
          </>
        )}
      </div>
      <section className="camera video-stage">
        {kind === "file" ? (
          path ? (
            <video key={path} ref={videoRef} className="player" controls src={convertFileSrc(path)}
              onError={() => s.setNotice("Cannot play this video. Try an H.264 MP4 file.")} onPlay={onPlay} onPause={onPause} onEnded={onPause} onSeeked={onSeeked}/>
          ) : (
            <div className="start">
              <p className="video-empty">Choose a video file to play it here with live captions.</p>
              <Button size="lg" className="camera-start" icon={<Upload size={18}/>} disabled={busy}
                onClick={choose}>Choose video</Button>
            </div>
          )
        ) : active && s.frame ? (
          <div className="view" style={{aspectRatio: "16/9"}}>
            <img alt="Live capture preview" src={"data:image/jpeg;base64," + s.frame.jpg}/>
            {s.frame.center && <span className={"reticle" + (s.frame.active ? " speaking" : "")}
              style={{left: s.frame.center[0] * 100 + "%", top: s.frame.center[1] * 100 + "%"}}/>}
          </div>
        ) : (
          <div className="start">
            <p className="video-empty">
              {active ? "Starting capture…" : "Choose a screen or window, then start capture."}
            </p>
            {active && <LoaderCircle className="spin" size={28}/>}
          </div>
        )}
        <header>
          <span className="camera-label">
            {active ? <i className="dot"/> : null}
            {active
              ? (e.stopping ? "Finishing" : kind === "file" ? "Transcribing video" : "Capturing")
              : kind === "file" ? (path ? "Video loaded" : "No video") : "Not capturing"}
            {active && kind !== "file" && s.frame && s.frame.fps > 0 ? `  ·  ${s.frame.fps} fps` : ""}
          </span>
        </header>
      </section>
    </div>
    <section className="transcript">
      <header><h2>Transcript</h2>
        {active && <span className="typing">{s.draft ? "Live draft" : "Listening"}</span>}
        <span className="spacer"/>
        <button title="Clear transcript" aria-label="Clear transcript" className="icon"
          disabled={!shown || active} onClick={clear}><Trash2 size={16}/></button>
        <button className="copy" onClick={copy} disabled={!shown}>
          {copied ? <Check size={15}/> : <Copy size={15}/>}{copied ? "Copied" : "Copy"}</button>
      </header>
      <textarea aria-label="Video transcript" ref={transcriptRef} readOnly={active}
        spellCheck={false} value={shown} className={active && s.draft ? "draft" : ""}
        onChange={event => { if (!active) setCommitted(event.target.value) }}
        placeholder={kind === "file"
          ? "Play a video to see captions here…"
          : "Start a capture to see captions here…"}/>
      <footer><span>{words} {words === 1 ? "word" : "words"}</span>
        {s.latency > 0 && <span>{s.latency} ms decode</span>}
        <span className="spacer"/>{active && s.draft && "Live draft"}
      </footer>
    </section>
  </div>
}
