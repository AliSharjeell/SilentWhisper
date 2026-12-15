"""Internal SFT & Calibration Lab for Silent Whisper 2.

Run: uv run python -m lipreader.lab
Opens a local browser studio at http://127.0.0.1:8765 where you read curated
prompts on your webcam, compare Script vs SW 2 Final vs Hybrid Beams vs CTC Raw
in real time, and save exact 88x88 lip crops + metadata into .local/sft_lab/
for decoder tuning and personal SFT fine-tuning.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import cv2
import numpy as np

from .assets import ROOT
from .devices import list_devices
from .faint_whisper import FaintWhisperASR, FaintWhisperMonitor, analyze_whisper_acoustics
from .language import English
from .model import FPS, Reader, decode
from .stream import Window
from .vision import Tracker

LAB_ROOT = ROOT / ".local" / "sft_lab"

DEFAULT_PROMPTS: list[dict[str, Any]] = [
    {"id": "short_hello", "category": "Short", "text": "hello"},
    {"id": "short_yes", "category": "Short", "text": "yes"},
    {"id": "short_thanks", "category": "Short", "text": "thank you"},
    {"id": "short_morning", "category": "Short", "text": "good morning"},
    {
        "id": "silence_hold",
        "category": "Silence Check",
        "text": "",
        "note": "Stay still (do not speak, tiny blink/rest only for ~1.5s) — checks for zero hallucination",
    },
    {"id": "chat_link", "category": "Everyday", "text": "can you send me the link"},
    {"id": "chat_check", "category": "Everyday", "text": "i will check it right now"},
    {"id": "chat_ready", "category": "Everyday", "text": "let me know when you are ready"},
    {"id": "chat_good", "category": "Everyday", "text": "that looks really good"},
    {"id": "chat_five", "category": "Everyday", "text": "give me five minutes please"},
    {"id": "homo_email", "category": "Homophene", "text": "please open the email"},
    {"id": "homo_update", "category": "Homophene", "text": "push the latest update"},
    {"id": "homo_light", "category": "Homophene", "text": "make sure the light is bright"},
    {"id": "homo_lunch", "category": "Homophene", "text": "call me back after lunch"},
    {"id": "homo_time", "category": "Homophene", "text": "check the time on the screen"},
    {
        "id": "silence_smile",
        "category": "Silence Check",
        "text": "",
        "note": "Tiny resting lip movement / slight smile without speaking — checks false trigger",
    },
    {"id": "long_laptop", "category": "Natural", "text": "hey can we test this new model on my laptop"},
    {"id": "long_lips", "category": "Natural", "text": "i want to see how well it reads my lips"},
    {"id": "long_quiet", "category": "Natural", "text": "sometimes i barely move my mouth when talking"},
    {"id": "long_local", "category": "Natural", "text": "this runs completely locally on my computer"},
]


def _norm_words(text: str) -> list[str]:
    clean = re.sub(r"[^a-z0-9'\s]", " ", text.lower())
    return [w for w in clean.split() if w]


def compute_wer(reference: str, hypothesis: str) -> tuple[float, int, int]:
    """Return (wer_percent, edit_distance, ref_word_count)."""
    ref = _norm_words(reference)
    hyp = _norm_words(hypothesis)
    if not ref:
        return (0.0 if not hyp else 100.0 * len(hyp), len(hyp), 0)
    dp = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, start=1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(hyp, start=1):
            cost = 0 if rw == hw else 1
            cur = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = dp[j]
            dp[j] = cur
    edits = dp[-1]
    return (round(100.0 * edits / len(ref), 1), edits, len(ref))


class LabEngine:
    """Thread-safe webcam capture, recording, and SW 2 diagnostic evaluation engine."""

    def __init__(self, camera_index: int = 0, faint_whisper: bool = False, microphone: str = ""):
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.camera_index = camera_index
        self.faint_whisper = faint_whisper
        self.microphone = microphone

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = LAB_ROOT / f"session_{ts}"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.latest_report_path = LAB_ROOT / "latest_report.json"

        print("[SFT Lab] Loading Silent Whisper 2 models (Reader + SmolLM2 + Tracker)...", flush=True)
        self.reader = Reader()
        self.english = English()
        self.tracker = Tracker()
        self.whisper_asr = FaintWhisperASR()
        self.mic: FaintWhisperMonitor | None = None
        if self.faint_whisper:
            self._open_mic()

        self.latest_jpeg: bytes = b""
        self.face_found: bool = False
        self.motion_energy: float = 0.0
        self.fps: float = 0.0

        self.recording: bool = False
        self.record_prompt: dict[str, Any] | None = None
        self.record_crops: list[np.ndarray] = []
        self.record_energies: list[float] = []
        self.record_started: float = 0.0
        self.samples: list[dict[str, Any]] = []
        self._shapes_hist: list[np.ndarray] = []
        self._jaws_hist: list[np.ndarray] = []
        self._camera_dirty = threading.Event()

        self.capture_thread = threading.Thread(target=self._capture_loop, name="lab-cam", daemon=True)
        self.capture_thread.start()
        self._save_report()
        print(f"[SFT Lab] Ready! Saving clips to {self.session_dir}", flush=True)

    def _open_mic(self):
        if self.mic is not None:
            self.mic.close()
            self.mic = None
        if self.faint_whisper:
            m = FaintWhisperMonitor(device=self.microphone or None)
            if m.start():
                self.mic = m

    def configure(self, *, camera: int | None = None, faint_whisper: bool | None = None, microphone: str | None = None):
        reopen_cam = False
        reopen_mic = False
        with self.lock:
            if camera is not None and int(camera) != self.camera_index:
                self.camera_index = int(camera)
                reopen_cam = True
            if faint_whisper is not None and bool(faint_whisper) != self.faint_whisper:
                self.faint_whisper = bool(faint_whisper)
                reopen_mic = True
            if microphone is not None and str(microphone) != self.microphone:
                self.microphone = str(microphone)
                reopen_mic = True
        if reopen_cam:
            self._camera_dirty.set()
        if reopen_mic:
            self._open_mic()

    def _open_camera(self, index: int) -> cv2.VideoCapture | None:
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                return cap
            cap.release()
        return None

    def _compute_energy(self, mouth) -> float:
        self._shapes_hist.append(mouth.shape)
        if len(self._shapes_hist) > 6:
            self._shapes_hist.pop(0)
        if mouth.jaw is not None:
            self._jaws_hist.append(mouth.jaw)
            if len(self._jaws_hist) > 6:
                self._jaws_hist.pop(0)
        if len(self._shapes_hist) < 3:
            return 0.0
        lip_e = float((np.ptp(self._shapes_hist, axis=0) * [1.0, 0.6, 0.85, 0.8, 0.8]).max())
        jaw_e = 0.0
        if len(self._jaws_hist) >= 3:
            jaw_e = float((np.ptp(self._jaws_hist, axis=0) * [0.85, 0.50, 0.70, 0.75]).max())
        return max(lip_e, jaw_e)

    def _capture_loop(self):
        cap = None
        next_sample = time.perf_counter()
        frame_times: list[float] = []
        while not self.stop_event.is_set():
            if cap is None or self._camera_dirty.is_set():
                self._camera_dirty.clear()
                if cap is not None:
                    cap.release()
                cap = self._open_camera(self.camera_index)
                if cap is None:
                    time.sleep(0.5)
                    continue

            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue

            now = time.perf_counter()
            frame_times.append(now)
            if len(frame_times) > 25:
                frame_times.pop(0)
            fps = (len(frame_times) - 1) / max(frame_times[-1] - frame_times[0], 1e-3) if len(frame_times) > 2 else 0.0

            # Sample at 25 Hz for Tracker & recording
            mouth = None
            energy = 0.0
            if now >= next_sample:
                next_sample = max(now + 1.0 / FPS, next_sample + 1.0 / FPS)
                mouth = self.tracker.track(frame)
                if mouth is not None:
                    energy = self._compute_energy(mouth)
                with self.lock:
                    self.face_found = mouth is not None
                    self.motion_energy = energy
                    self.fps = fps
                    if self.recording:
                        if mouth is not None:
                            self.record_crops.append(mouth.image)
                            self.record_energies.append(energy)
                        elif self.record_crops:
                            self.record_crops.append(self.record_crops[-1])
                            self.record_energies.append(0.0)

            # Render mirrored preview with subtle reticle
            vis = cv2.flip(frame, 1)
            h, w = vis.shape[:2]
            vis = cv2.resize(vis, (640, round(640 * h / w)))
            vh, vw = vis.shape[:2]
            if mouth is not None:
                cx = int((1.0 - mouth.center[0] / w) * vw)
                cy = int((mouth.center[1] / h) * vh)
                color = (180, 236, 140) if energy >= 0.032 else (190, 190, 200)
                cv2.circle(vis, (cx, cy), 14, color, 2, cv2.LINE_AA)
            if self.recording:
                cv2.circle(vis, (24, 24), 8, (70, 70, 250), -1, cv2.LINE_AA)
                cv2.putText(vis, "REC", (38, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

            ok_enc, jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 78])
            if ok_enc:
                with self.lock:
                    self.latest_jpeg = jpg.tobytes()

        if cap is not None:
            cap.release()

    def start_recording(self, prompt: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            self.record_crops = []
            self.record_energies = []
            self.record_prompt = prompt
            self.record_started = time.perf_counter()
            self.recording = True
        return {"ok": True}

    def stop_and_evaluate(self) -> dict[str, Any]:
        with self.lock:
            if not self.recording:
                return {"ok": False, "error": "Not recording"}
            self.recording = False
            crops_list = list(self.record_crops)
            energies = list(self.record_energies)
            prompt = dict(self.record_prompt or {"id": "custom", "category": "Custom", "text": ""})
            duration = max(0.05, time.perf_counter() - self.record_started)
            use_mic = self.faint_whisper and self.mic is not None
            mic_ref = self.mic

        if len(crops_list) < 4:
            return {"ok": False, "error": "Too few frames captured (<4). Make sure your face is visible and hold slightly longer."}

        crops = np.stack(crops_list)
        pcm = mic_ref.snapshot(min(10.0, duration + 0.15)) if use_mic and mic_ref is not None else None

        t0 = time.perf_counter()
        enc_feat, log_probs = self.reader.predict_features(crops)
        ctc_words = decode(log_probs, self.reader.tokens)
        ctc_raw = " ".join(w.text for w in ctc_words)

        blank_probs = np.exp(log_probs[:, 0])
        arg = np.argmax(log_probs, axis=-1)
        ctc_emissions = 0
        prev_id = 0
        for tid in arg:
            tid_i = int(tid)
            if tid_i != 0 and tid_i != prev_id:
                ctc_emissions += 1
            prev_id = tid_i

        # Inspect raw hybrid beams (even if gated, so we see what Attention wanted!)
        raw_hyps = self.reader.decode_hybrid(enc_feat, log_probs, beam_size=4)

        audio_hints: tuple[tuple[str, float], ...] = ()
        acoustics = None
        faint_text = ""
        faint_conf = -10.0
        if pcm is not None and pcm.size > 0:
            acoustics = analyze_whisper_acoustics(pcm)
            if acoustics.active and self.whisper_asr.available:
                faint_text, faint_conf = self.whisper_asr.transcribe(pcm)
                if faint_text and faint_conf > -1.35:
                    bonus = max(0.25, min(1.2, 1.35 + faint_conf))
                    audio_hints = ((faint_text, bonus),)

        # Run exact production Window.recognize()
        self.english.set_context("")
        pred = Window(crops, final=True, audio_hints=audio_hints, acoustics=acoustics).recognize(
            self.reader, self.english
        )
        decode_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        target = str(prompt.get("text", "")).strip()
        final_pred = pred.ranked.strip()
        wer, edits, ref_words = compute_wer(target, final_pred)
        ctc_wer, _, _ = compute_wer(target, ctc_raw)

        idx = len(self.samples) + 1
        stem = f"clip_{idx:03d}_{re.sub(r'[^a-z0-9_]+', '_', str(prompt.get('id', 'custom')).lower())}"
        crops_path = self.session_dir / f"{stem}.npy"
        np.save(crops_path, crops)
        audio_path = None
        if pcm is not None and pcm.size > 0:
            audio_path = self.session_dir / f"{stem}_audio.npy"
            np.save(audio_path, pcm.astype(np.float32))

        record = {
            "clipIndex": idx,
            "id": prompt.get("id", f"custom_{idx}"),
            "category": prompt.get("category", "Custom"),
            "target": target,
            "finalPred": final_pred,
            "ctcRaw": ctc_raw,
            "hybridBeams": [{"text": t, "score": round(float(sc), 3)} for t, sc in raw_hyps],
            "faintWhisperPred": faint_text,
            "faintWhisperConf": round(float(faint_conf), 3) if faint_text else None,
            "faintWhisperEnabled": bool(use_mic),
            "wer": wer,
            "ctcWer": ctc_wer,
            "edits": edits,
            "refWords": ref_words,
            "diagnostics": {
                "nFrames": len(crops),
                "durationSec": round(len(crops) / float(FPS), 2),
                "decodeMs": decode_ms,
                "ctcEmissions": ctc_emissions,
                "meanBlankProb": round(float(blank_probs.mean()), 4),
                "minBlankProb": round(float(blank_probs.min()), 4),
                "maxMotionEnergy": round(float(max(energies)) if energies else 0.0, 4),
                "meanMotionEnergy": round(float(np.mean(energies)) if energies else 0.0, 4),
            },
            "cropsFile": str(crops_path),
            "audioFile": str(audio_path) if audio_path else None,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }

        meta_path = self.session_dir / f"{stem}.json"
        meta_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

        with self.lock:
            # Replace prior attempt of the same prompt id if re-recorded
            self.samples = [s for s in self.samples if s["id"] != record["id"]]
            self.samples.append(record)
        self._save_report()
        return {"ok": True, "sample": record, "summary": self.summary()}

    def summary(self) -> dict[str, Any]:
        with self.lock:
            samples = list(self.samples)
        speech = [s for s in samples if s["refWords"] > 0]
        silence = [s for s in samples if s["refWords"] == 0]
        total_ref = sum(s["refWords"] for s in speech)
        total_edits = sum(s["edits"] for s in speech)
        overall_wer = round(100.0 * total_edits / total_ref, 1) if total_ref > 0 else 0.0
        exact = sum(1 for s in speech if s["edits"] == 0)
        hallucinations = sum(1 for s in silence if bool(s["finalPred"].strip()))
        return {
            "sessionDir": str(self.session_dir),
            "totalRecorded": len(samples),
            "speechRecorded": len(speech),
            "silenceRecorded": len(silence),
            "overallWer": overall_wer,
            "exactMatches": exact,
            "silenceHallucinations": hallucinations,
        }

    def _save_report(self):
        with self.lock:
            samples = list(self.samples)
        payload = {
            "summary": self.summary(),
            "cameraIndex": self.camera_index,
            "faintWhisper": self.faint_whisper,
            "microphone": self.microphone,
            "samples": samples,
        }
        text = json.dumps(payload, indent=2)
        (self.session_dir / "report.json").write_text(text, encoding="utf-8")
        self.latest_report_path.write_text(text, encoding="utf-8")

    def close(self):
        self.stop_event.set()
        if self.mic is not None:
            self.mic.close()
        self.tracker.close()


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Silent Whisper 2 — Internal SFT &amp; Calibration Lab</title>
<style>
  :root {
    --bg: #09090b; --surface: #121216; --wash: #1b1b21; --line: #ffffff18;
    --ink: #f5f5f7; --muted: #a1a1ad; --accent: #8cecd9; --good: #55e7b4;
    --warn: #ffcf70; --bad: #ff7b7b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: Inter, "Segoe UI", system-ui, sans-serif; background: var(--bg); color: var(--ink); }
  header { display: flex; align-items: center; gap: 14px; padding: 14px 24px; border-bottom: 1px solid var(--line); background: var(--surface); }
  header h1 { font-size: 17px; margin: 0; font-weight: 600; }
  .pill { font-size: 12px; padding: 3px 9px; border-radius: 99px; background: var(--wash); color: var(--accent); border: 1px solid var(--line); }
  .controls { margin-left: auto; display: flex; align-items: center; gap: 10px; font-size: 13px; color: var(--muted); }
  select, input[type=text] { background: var(--wash); color: var(--ink); border: 1px solid var(--line); border-radius: 9px; padding: 6px 10px; font-size: 13px; }
  label.chk { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; color: var(--ink); }
  main { max-width: 1240px; margin: 0 auto; padding: 20px 24px 40px; display: grid; grid-template-columns: 440px 1fr; gap: 22px; }
  .card { background: var(--surface); border: 1px solid var(--line); border-radius: 18px; padding: 18px; }
  .cam-wrap { position: relative; border-radius: 14px; overflow: hidden; background: #000; aspect-ratio: 16/9; }
  .cam-wrap img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .cam-meta { display: flex; justify-content: space-between; margin-top: 10px; font-size: 12.5px; color: var(--muted); }
  .energy-bar { height: 6px; border-radius: 99px; background: var(--wash); margin-top: 8px; overflow: hidden; }
  .energy-fill { height: 100%; background: var(--accent); width: 0%; transition: width .08s linear; }
  .prompt-cat { font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--accent); }
  .prompt-text { font-size: 28px; font-weight: 650; margin: 8px 0 6px; line-height: 1.25; }
  .prompt-note { font-size: 13px; color: var(--warn); margin-bottom: 12px; }
  .btn-row { display: flex; gap: 10px; margin-top: 14px; flex-wrap: wrap; }
  button { cursor: pointer; border: 1px solid var(--line); background: var(--wash); color: var(--ink); border-radius: 11px; padding: 10px 16px; font-size: 14px; font-weight: 550; }
  button.primary { background: var(--accent); color: #08201b; border-color: transparent; }
  button.recording { background: var(--bad); color: #1f0404; border-color: transparent; }
  button:disabled { opacity: .45; cursor: default; }
  .compare { margin-top: 16px; display: grid; gap: 10px; padding: 14px; border-radius: 14px; background: var(--wash); border: 1px solid var(--line); }
  .cmp-row { display: flex; justify-content: space-between; gap: 12px; font-size: 14px; }
  .cmp-row span { color: var(--muted); min-width: 120px; }
  .cmp-row strong { text-align: right; word-break: break-word; }
  .good { color: var(--good); } .warn { color: var(--warn); } .bad { color: var(--bad); }
  .stats-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 16px; }
  .stat { background: var(--wash); border: 1px solid var(--line); border-radius: 12px; padding: 10px 12px; }
  .stat small { display: block; color: var(--muted); font-size: 11.5px; }
  .stat strong { font-size: 20px; }
  .custom-row { display: flex; gap: 8px; margin-top: 14px; }
  .custom-row input { flex: 1; }
  table { width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 13px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }
  th { color: var(--muted); font-weight: 500; }
  .beams { font-size: 12px; color: var(--muted); }
  .path-note { font-size: 12px; color: var(--muted); margin-top: 10px; word-break: break-all; }
</style>
</head>
<body>
<header>
  <h1>Silent Whisper 2 · Internal SFT &amp; Calibration Lab</h1>
  <span class="pill" id="progressPill">0 / 20</span>
  <div class="controls">
    <select id="camSelect" title="Camera"></select>
    <label class="chk"><input type="checkbox" id="fwToggle"/> Faint Whisper Boost</label>
    <select id="micSelect" title="Microphone"></select>
  </div>
</header>
<main>
  <section class="card">
    <div class="cam-wrap"><img src="/stream.mjpg" alt="Webcam"/></div>
    <div class="cam-meta">
      <span id="faceStatus">Checking face…</span>
      <span id="fpsLabel">0 fps</span>
    </div>
    <div class="energy-bar"><div class="energy-fill" id="energyFill"></div></div>
    <div class="path-note" id="sessionPath">Saving clips locally…</div>
  </section>

  <section class="card">
    <div class="stats-grid">
      <div class="stat"><small>Recorded</small><strong id="statCount">0</strong></div>
      <div class="stat"><small>Live WER</small><strong id="statWer">—</strong></div>
      <div class="stat"><small>Exact Clips</small><strong id="statExact">0</strong></div>
      <div class="stat"><small>Silence Halluc.</small><strong id="statHalluc">0</strong></div>
    </div>

    <div class="prompt-cat" id="promptCat">Short</div>
    <div class="prompt-text" id="promptText">hello</div>
    <div class="prompt-note" id="promptNote"></div>

    <div class="btn-row">
      <button id="recBtn" class="primary">Start Recording (Space)</button>
      <button id="prevBtn">← Prev</button>
      <button id="nextBtn">Next →</button>
    </div>

    <div class="custom-row">
      <input id="customInput" type="text" placeholder="Or type any custom sentence to test &amp; press Add…"/>
      <button id="customBtn">Use custom</button>
    </div>

    <div class="compare" id="compareBox" style="display:none">
      <div class="cmp-row"><span>Script (Truth)</span><strong id="cmpTarget"></strong></div>
      <div class="cmp-row"><span>SW 2 Thought</span><strong id="cmpFinal"></strong></div>
      <div class="cmp-row"><span>CTC Raw Saw</span><strong id="cmpCtc"></strong></div>
      <div class="cmp-row" id="cmpFwRow" style="display:none"><span>Faint Whisper</span><strong id="cmpFw"></strong></div>
      <div class="cmp-row"><span>Hybrid Beams</span><strong class="beams" id="cmpBeams"></strong></div>
      <div class="cmp-row"><span>WER / Stats</span><strong id="cmpStats"></strong></div>
    </div>

    <table>
      <thead><tr><th>#</th><th>Script</th><th>SW 2 Output</th><th>CTC</th><th>WER</th></tr></thead>
      <tbody id="historyBody"></tbody>
    </table>
  </section>
</main>
<script>
let prompts = [];
let idx = 0;
let recording = false;

async function api(path, body) {
  const res = await fetch(path, body ? {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
  } : undefined);
  return res.json();
}

function renderPrompt() {
  const p = prompts[idx] || { id: "done", category: "Done", text: "All prompts done!" };
  document.getElementById("promptCat").textContent = `${p.category} · Prompt ${idx + 1} of ${prompts.length}`;
  document.getElementById("promptText").textContent = p.text ? `"${p.text}"` : "[ SILENT / DO NOT SPEAK ]";
  document.getElementById("promptNote").textContent = p.note || "Press Space, mouth the phrase naturally, then press Space again to stop.";
  document.getElementById("progressPill").textContent = `${idx + 1} / ${prompts.length}`;
}

function renderSummary(s) {
  document.getElementById("statCount").textContent = s.totalRecorded;
  document.getElementById("statWer").textContent = s.speechRecorded ? `${s.overallWer}%` : "—";
  document.getElementById("statExact").textContent = `${s.exactMatches}/${s.speechRecorded}`;
  document.getElementById("statHalluc").textContent = s.silenceHallucinations;
  document.getElementById("sessionPath").textContent = `Saved locally: ${s.sessionDir}`;
}

function renderHistory(samples) {
  const body = document.getElementById("historyBody");
  body.innerHTML = "";
  for (const s of [...samples].reverse()) {
    const tr = document.createElement("tr");
    const cls = s.wer === 0 ? "good" : s.wer <= 35 ? "warn" : "bad";
    tr.innerHTML = `<td>${s.clipIndex}</td><td>${s.target || "<i>(silence)</i>"}</td>` +
      `<td>${s.finalPred || "<i>(empty)</i>"}</td><td>${s.ctcRaw || "<i>(empty)</i>"}</td>` +
      `<td class="${cls}"><b>${s.wer}%</b></td>`;
    body.appendChild(tr);
  }
}

function renderSample(sample) {
  document.getElementById("compareBox").style.display = "grid";
  document.getElementById("cmpTarget").textContent = sample.target || "(silence)";
  const f = document.getElementById("cmpFinal");
  f.textContent = sample.finalPred || "(empty)";
  f.className = sample.wer === 0 ? "good" : sample.wer <= 35 ? "warn" : "bad";
  document.getElementById("cmpCtc").textContent = sample.ctcRaw || "(empty)";
  const fwRow = document.getElementById("cmpFwRow");
  if (sample.faintWhisperEnabled) {
    fwRow.style.display = "flex";
    document.getElementById("cmpFw").textContent = sample.faintWhisperPred
      ? `${sample.faintWhisperPred} (conf ${sample.faintWhisperConf})`
      : "(no whisper detected)";
  } else {
    fwRow.style.display = "none";
  }
  document.getElementById("cmpBeams").textContent =
    (sample.hybridBeams || []).map(b => `${b.text} (${b.score})`).join("  |  ") || "(gated empty)";
  const d = sample.diagnostics;
  document.getElementById("cmpStats").textContent =
    `WER ${sample.wer}% · ${d.nFrames}f (${d.durationSec}s) · CTC em=${d.ctcEmissions} · blank=${d.meanBlankProb} · motion=${d.maxMotionEnergy} · ${d.decodeMs} ms`;
}

async function toggleRecord() {
  const btn = document.getElementById("recBtn");
  if (!recording) {
    recording = true;
    btn.textContent = "Stop & Analyze (Space)";
    btn.className = "recording";
    await api("/api/start", { prompt: prompts[idx] });
  } else {
    recording = false;
    btn.disabled = true;
    btn.textContent = "Analyzing…";
    btn.className = "";
    const res = await api("/api/stop", {});
    btn.disabled = false;
    btn.textContent = "Start Recording (Space)";
    btn.className = "primary";
    if (res.ok) {
      renderSample(res.sample);
      renderSummary(res.summary);
      const st = await api("/api/state");
      renderHistory(st.samples);
    } else {
      alert(res.error || "Capture failed");
    }
  }
}

document.getElementById("recBtn").onclick = toggleRecord;
document.getElementById("prevBtn").onclick = () => { idx = Math.max(0, idx - 1); renderPrompt(); };
document.getElementById("nextBtn").onclick = () => { idx = Math.min(prompts.length - 1, idx + 1); renderPrompt(); };
document.getElementById("customBtn").onclick = () => {
  const val = document.getElementById("customInput").value.trim();
  if (!val) return;
  prompts.splice(idx + 1, 0, { id: "custom_" + Date.now(), category: "Custom", text: val });
  idx += 1;
  document.getElementById("customInput").value = "";
  renderPrompt();
};

window.addEventListener("keydown", e => {
  if (e.code === "Space" && document.activeElement.tagName !== "INPUT") {
    e.preventDefault();
    toggleRecord();
  } else if (e.code === "ArrowRight" && !recording && document.activeElement.tagName !== "INPUT") {
    idx = Math.min(prompts.length - 1, idx + 1); renderPrompt();
  } else if (e.code === "ArrowLeft" && !recording && document.activeElement.tagName !== "INPUT") {
    idx = Math.max(0, idx - 1); renderPrompt();
  }
});

async function init() {
  const st = await api("/api/state");
  prompts = st.prompts;
  renderPrompt();
  renderSummary(st.summary);
  renderHistory(st.samples);

  const camSel = document.getElementById("camSelect");
  camSel.innerHTML = st.devices.cameras.map(c =>
    `<option value="${c.index}" ${c.index === st.camera ? "selected" : ""}>${c.name}</option>`
  ).join("");
  camSel.onchange = () => api("/api/config", { camera: Number(camSel.value) });

  const micSel = document.getElementById("micSelect");
  const defMic = st.devices.microphones.find(m => m.isDefault);
  micSel.innerHTML = `<option value="">Default (${defMic ? defMic.name : "System"})</option>` +
    st.devices.microphones.map(m => `<option value="${m.name}">${m.name}</option>`).join("");
  micSel.onchange = () => api("/api/config", { microphone: micSel.value });

  const fw = document.getElementById("fwToggle");
  fw.checked = !!st.faintWhisper;
  fw.onchange = () => api("/api/config", { faintWhisper: fw.checked });

  setInterval(async () => {
    try {
      const m = await api("/api/telemetry");
      document.getElementById("faceStatus").textContent = m.faceFound ? "Face & lips locked" : "Position face in view";
      document.getElementById("fpsLabel").textContent = `${Math.round(m.fps)} fps · motion ${m.motionEnergy.toFixed(3)}`;
      document.getElementById("energyFill").style.width = `${Math.min(100, Math.round(m.motionEnergy * 1200))}%`;
    } catch {}
  }, 150);
}
init();
</script>
</body>
</html>
"""


def make_handler(engine: LabEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/stream.mjpg":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    while not engine.stop_event.is_set():
                        with engine.lock:
                            jpg = engine.latest_jpeg
                        if jpg:
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpg)).encode("ascii")
                                + b"\r\n\r\n"
                                + jpg
                                + b"\r\n"
                            )
                        time.sleep(0.045)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                return

            if self.path == "/api/state":
                with engine.lock:
                    samples = list(engine.samples)
                    cam = engine.camera_index
                    fw = engine.faint_whisper
                self._send_json(
                    {
                        "prompts": DEFAULT_PROMPTS,
                        "samples": samples,
                        "summary": engine.summary(),
                        "devices": list_devices(),
                        "camera": cam,
                        "faintWhisper": fw,
                    }
                )
                return

            if self.path == "/api/telemetry":
                with engine.lock:
                    payload = {
                        "faceFound": engine.face_found,
                        "motionEnergy": engine.motion_energy,
                        "fps": engine.fps,
                        "recording": engine.recording,
                    }
                self._send_json(payload)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                data = {}

            if self.path == "/api/start":
                self._send_json(engine.start_recording(data.get("prompt") or {}))
                return
            if self.path == "/api/stop":
                self._send_json(engine.stop_and_evaluate())
                return
            if self.path == "/api/config":
                engine.configure(
                    camera=data.get("camera"),
                    faint_whisper=data.get("faintWhisper"),
                    microphone=data.get("microphone"),
                )
                self._send_json({"ok": True})
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Silent Whisper 2 Internal SFT & Calibration Lab")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--faint-whisper", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    engine = LabEngine(camera_index=args.camera, faint_whisper=args.faint_whisper)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine))
    url = f"http://127.0.0.1:{args.port}"
    print(f"[SFT Lab] Open {url} in your browser (Ctrl+C to stop).", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()


if __name__ == "__main__":
    main()
