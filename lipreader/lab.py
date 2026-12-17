"""Internal SFT & Calibration Lab for Silent Whisper 2.

Run: uv run python -m lipreader.lab
Opens a local browser studio at http://127.0.0.1:8765 with:
- Multi-take recording per prompt (Silent and/or Faint Whisper Boost takes)
- Live MediaPipe outer-lip, inner-lip, jawline landmarks + 88x88 crop inset preview
- Side-by-side Script vs SW 2 Final vs CTC Raw vs Hybrid Beams vs Faint Whisper + WER
- Saves exact 88x88 crops (.npy), landmarks (.npz), crop strips (.jpg), audio (.npy),
  and report.json into .local/sft_lab/ for decoder tuning and personal SFT fine-tuning.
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
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .assets import DEFAULT_MODEL_ID, MODEL_IDS, ROOT, model_display_name, normalize_model_id
from .devices import list_devices
from .faint_whisper import (
    SAMPLE_RATE,
    FaintWhisperASR,
    FaintWhisperMonitor,
    analyze_whisper_acoustics,
)
from .language import English
from .model import FPS, MAX_FRAMES, Reader, decode
from .stream import Segmenter, Window
from .v4_prompts import (
    V4_MODE_GAP_PROMPTS,
    V4_PACK_META,
    V4_SESSION_A_PROMPTS,
    V4_SESSION_B_PROMPTS,
    V4_SESSION_C_PROMPTS,
)
from .video import UniformSampler
from .vision import Tracker

LAB_ROOT = ROOT / ".local" / "sft_lab"
LAB_MIC_MAX_SECONDS = 120.0


def chunk_synchronized_take(
    crops: np.ndarray,
    sample_times: np.ndarray | None = None,
    pcm: np.ndarray | None = None,
    *,
    limit: int = Segmenter.limit,
    context: int = Segmenter.context,
    fps: float = FPS,
    sample_rate: int = SAMPLE_RATE,
) -> list[dict[str, Any]]:
    """Slice an arbitrarily long take into bounded overlapping windows with exact audio ownership.

    Preserves absolute frame & sample ownership across 20s, 25s, 30s, and 60s+ takes so every
    visual tick and every audio sample is owned exactly once in order.
    """
    n_frames = len(crops)
    if n_frames == 0:
        return []
    if sample_times is None or len(sample_times) != n_frames:
        times = np.arange(n_frames, dtype=np.float64) / float(fps)
    else:
        times = np.asarray(sample_times, dtype=np.float64)
    t0 = float(times[0])
    stride = max(1, limit - 2 * context)
    chunks: list[dict[str, Any]] = []
    if n_frames <= limit:
        chunks.append(
            {
                "abs_start": 0,
                "abs_stop": n_frames,
                "own_start": 0,
                "own_stop": n_frames,
                "local_start": 0,
                "local_stop": None,
                "crops": crops,
                "audio": pcm.copy() if pcm is not None else None,
            }
        )
        return chunks

    pos = 0
    while pos < n_frames:
        win_start = max(0, pos - context)
        win_stop = min(n_frames, win_start + limit)
        is_last = win_stop >= n_frames
        own_start = pos
        own_stop = n_frames if is_last else (win_stop - context)
        local_start = own_start - win_start
        local_stop = None if is_last else (own_stop - win_start)
        chunk_pcm = None
        if pcm is not None and pcm.size > 0:
            a0 = max(0, round((float(times[win_start]) - t0) * sample_rate))
            end_t = float(times[win_stop - 1]) + (1.0 / float(fps))
            a1 = min(pcm.size, round((end_t - t0) * sample_rate))
            chunk_pcm = pcm[a0:a1].copy() if a1 > a0 else np.zeros(0, dtype=np.float32)
        chunks.append(
            {
                "abs_start": win_start,
                "abs_stop": win_stop,
                "own_start": own_start,
                "own_stop": own_stop,
                "local_start": local_start,
                "local_stop": local_stop,
                "crops": crops[win_start:win_stop],
                "audio": chunk_pcm,
            }
        )
        if is_last:
            break
        pos = own_stop
        if pos <= win_start:
            pos = win_start + stride
    return chunks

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

PACK2_PROMPTS: list[dict[str, Any]] = [
    {"id": "p2_how_are_you", "category": "Pack 2 · Chat", "text": "how are you doing today"},
    {"id": "p2_meeting_time", "category": "Pack 2 · Chat", "text": "what time is the meeting"},
    {"id": "p2_where_file", "category": "Pack 2 · Chat", "text": "where did you put the file"},
    {"id": "p2_sounds_good", "category": "Pack 2 · Chat", "text": "sounds good to me"},
    {"id": "p2_no_problem", "category": "Pack 2 · Chat", "text": "no problem at all"},
    {"id": "p2_three_days", "category": "Pack 2 · Numbers", "text": "i need three more days"},
    {"id": "p2_seven_thirty", "category": "Pack 2 · Numbers", "text": "meet me at seven thirty"},
    {"id": "p2_friday", "category": "Pack 2 · Numbers", "text": "send it before friday afternoon"},
    {"id": "p2_twenty_five", "category": "Pack 2 · Numbers", "text": "the price is twenty five dollars"},
    {"id": "p2_ten_seconds", "category": "Pack 2 · Numbers", "text": "wait about ten seconds"},
    {"id": "p2_push_main", "category": "Pack 2 · Work", "text": "fix the bug and push to main"},
    {"id": "p2_pull_request", "category": "Pack 2 · Work", "text": "can you review my pull request"},
    {"id": "p2_restart_server", "category": "Pack 2 · Work", "text": "restart the server and test again"},
    {"id": "p2_zero_errors", "category": "Pack 2 · Work", "text": "the build finished with zero errors"},
    {"id": "p2_copy_link", "category": "Pack 2 · Work", "text": "copy the link into the chat"},
    {"id": "p2_dont_think", "category": "Pack 2 · Contractions", "text": "i don't think that will work"},
    {"id": "p2_shouldnt_wait", "category": "Pack 2 · Contractions", "text": "we shouldn't wait too long"},
    {"id": "p2_call_tonight", "category": "Pack 2 · Contractions", "text": "she's going to call us tonight"},
    {"id": "p2_finished_proj", "category": "Pack 2 · Contractions", "text": "they've already finished the project"},
    {"id": "p2_much_faster", "category": "Pack 2 · Contractions", "text": "it's much faster than before"},
    {"id": "p2_paper_pen", "category": "Pack 2 · Visemes", "text": "buy some paper and a pen"},
    {"id": "p2_fresh_air", "category": "Pack 2 · Visemes", "text": "open the window for fresh air"},
    {"id": "p2_watch_video", "category": "Pack 2 · Visemes", "text": "watch the video from the start"},
    {"id": "p2_super_quiet", "category": "Pack 2 · Visemes", "text": "keep your voice super quiet"},
    {"id": "p2_thanks_help", "category": "Pack 2 · Visemes", "text": "thanks for helping me with this"},
]

PACK3_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "p3_api_auth",
        "category": "Pack 3 · Dev Prompting",
        "text": "hey can you check why the login api endpoint is returning a five hundred error after the last commit and add a quick test so it doesn't break again",
    },
    {
        "id": "p3_ui_refactor",
        "category": "Pack 3 · Dev Prompting",
        "text": "please refactor the settings sidebar component in react so the dropdown loads real system devices instead of hardcoded numbers and keep the layout clean on smaller screens",
    },
    {
        "id": "p3_db_cache",
        "category": "Pack 3 · Dev Prompting",
        "text": "look at the backend logs and see why the database query is timing out under load then add an index or simple cache before we deploy to production",
    },
    {
        "id": "p3_git_ci",
        "category": "Pack 3 · Dev Prompting",
        "text": "switch to a new branch fix the typescript build warnings in the pull request run the full test suite locally and push everything to main once it passes",
    },
    {
        "id": "p3_perf_debug",
        "category": "Pack 3 · Dev Prompting",
        "text": "the desktop app feels slow when starting the webcam so profile the startup pipeline remove any blocking calls on the main thread and verify memory usage stays low",
    },
]

PROMPT_PACKS: dict[int, list[dict[str, Any]]] = {
    1: DEFAULT_PROMPTS,
    2: PACK2_PROMPTS,
    3: PACK3_PROMPTS,
    4: V4_SESSION_A_PROMPTS,
    5: V4_SESSION_B_PROMPTS,
    6: V4_SESSION_C_PROMPTS,
    7: V4_MODE_GAP_PROMPTS,
}

PACK_LABELS: dict[int, str] = {
    1: "Pack 1 · Legacy Short/Natural (20)",
    2: "Pack 2 · Legacy Chat/Work (25)",
    3: "Pack 3 · Legacy Dev 2-Liners (5)",
    **{k: f"Pack {k} · {v['name']}" for k, v in V4_PACK_META.items()},
}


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


def _draw_landmarks(vis: np.ndarray, mouth, orig_w: int, orig_h: int, energy: float):
    """Draw mirrored outer lips, inner lips, jawline contour, and 88x88 crop inset."""
    vh, vw = vis.shape[:2]

    def to_vis(pts: np.ndarray) -> np.ndarray:
        out = np.empty((len(pts), 2), dtype=np.int32)
        out[:, 0] = np.round((1.0 - pts[:, 0] / orig_w) * vw).astype(np.int32)
        out[:, 1] = np.round((pts[:, 1] / orig_h) * vh).astype(np.int32)
        return out

    if mouth.jaw_points is not None:
        jaw_poly = to_vis(mouth.jaw_points)
        cv2.polylines(vis, [jaw_poly], isClosed=False, color=(255, 190, 95), thickness=2, lineType=cv2.LINE_AA)
        for px, py in jaw_poly:
            cv2.circle(vis, (int(px), int(py)), 2, (255, 220, 140), -1, cv2.LINE_AA)

    if mouth.outer_lip_points is not None:
        outer = to_vis(mouth.outer_lip_points)
        lip_color = (155, 240, 165) if energy >= 0.032 else (215, 236, 140)
        cv2.polylines(vis, [outer], isClosed=True, color=lip_color, thickness=2, lineType=cv2.LINE_AA)

    if mouth.inner_lip_points is not None:
        inner = to_vis(mouth.inner_lip_points)
        cv2.polylines(vis, [inner], isClosed=True, color=(120, 220, 255), thickness=1, lineType=cv2.LINE_AA)

    # Inset showing the exact 88x88 grayscale mouth crop seen by the neural network
    crop_bgr = cv2.cvtColor(cv2.resize(mouth.image, (112, 112), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    pad = 10
    y1, y2 = vh - 112 - pad, vh - pad
    x1, x2 = vw - 112 - pad, vw - pad
    if y1 >= 0 and x1 >= 0:
        vis[y1:y2, x1:x2] = crop_bgr
        cv2.rectangle(vis, (x1 - 1, y1 - 1), (x2, y2), (140, 236, 217), 1)
        cv2.putText(vis, "88x88 model view", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 236, 217), 1, cv2.LINE_AA)


def _save_crop_strip(crops: np.ndarray, dest) -> str:
    """Save an 8-frame horizontal strip of the recorded 88x88 mouth crops for visual QA."""
    n = len(crops)
    idxs = np.linspace(0, n - 1, min(8, n)).round().astype(int)
    strip = np.concatenate([crops[i] for i in idxs], axis=1)
    cv2.imwrite(str(dest), strip)
    return str(dest)


class LabEngine:
    """Thread-safe webcam capture, multi-take recording, and SW 3/4 diagnostic engine."""

    def __init__(
        self,
        camera_index: int = 0,
        faint_whisper: bool = False,
        microphone: str = "",
        pack: int = 4,
        model_id: str = DEFAULT_MODEL_ID,
        speaker_id: str = "personal_1",
        mic_locked_off: bool = False,
        models_dir: Path | None = None,
    ):
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.camera_index = camera_index
        self.mic_locked_off = bool(mic_locked_off)
        self.faint_whisper = False if self.mic_locked_off else bool(faint_whisper)
        self.microphone = microphone
        self.pack = pack if pack in PROMPT_PACKS else 4
        self.model_id = normalize_model_id(model_id)
        self.model_name = model_display_name(self.model_id)
        self.speaker_id = speaker_id.strip() or "personal_1"
        self.show_landmarks = True

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_id = f"session_{ts}_p{self.pack}"
        self.session_dir = LAB_ROOT / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.latest_report_path = LAB_ROOT / "latest_report.json"

        print(f"[SFT Lab] Loading {self.model_name} (Reader + SmolLM2 + Tracker)...", flush=True)
        self.reader = (
            Reader(directory=models_dir, model_id=self.model_id)
            if models_dir is not None
            else Reader(model_id=self.model_id)
        )
        self.english = English(directory=models_dir) if models_dir is not None else English()
        self.tracker = Tracker()
        self.whisper_asr: FaintWhisperASR | None = (
            None if self.mic_locked_off else FaintWhisperASR(model_id=self.model_id)
        )
        self.mic: FaintWhisperMonitor | None = None
        if self.faint_whisper and not self.mic_locked_off:
            self._open_mic()

        self.latest_jpeg: bytes = b""
        self.face_found: bool = False
        self.motion_energy: float = 0.0
        self.fps: float = 0.0
        self.eye_distance: float = 0.0
        self.mouth_width_px: float = 0.0

        self.recording: bool = False
        self.record_prompt: dict[str, Any] | None = None
        self.record_crops: list[np.ndarray] = []
        self.record_crops_112: list[np.ndarray] = []
        self.record_lower_face_64: list[np.ndarray] = []
        self.record_energies: list[float] = []
        self.record_lip_gaps: list[np.ndarray] = []
        self.record_jaw_gaps: list[np.ndarray] = []
        self.record_outer_lips: list[np.ndarray] = []
        self.record_inner_lips: list[np.ndarray] = []
        self.record_jaw_pts: list[np.ndarray] = []
        self.record_eye_dists: list[float] = []
        self.record_mouth_widths: list[float] = []
        self.record_sample_times: list[float] = []
        self.record_duplicates: list[bool] = []
        self.record_missing: list[bool] = []
        self.record_discontinuities: int = 0
        self.record_source_frames: int = 0
        self.record_started: float = 0.0
        self._sampler = UniformSampler(fps=FPS)

        self.samples: list[dict[str, Any]] = []
        self._clip_counter: int = 0
        self._shapes_hist: list[np.ndarray] = []
        self._jaws_hist: list[np.ndarray] = []
        self._camera_dirty = threading.Event()

        self.capture_thread = threading.Thread(target=self._capture_loop, name="lab-cam", daemon=True)
        self.capture_thread.start()
        self._save_report()
        print(f"[SFT Lab] Ready ({self.model_name}, pack={self.pack}, mic_off={self.mic_locked_off})! Saving to {self.session_dir}", flush=True)

    def _open_mic(self):
        if self.mic is not None:
            self.mic.close()
            self.mic = None
        if self.faint_whisper and not self.mic_locked_off:
            m = FaintWhisperMonitor(max_seconds=LAB_MIC_MAX_SECONDS, device=self.microphone or None)
            if m.start():
                self.mic = m

    def configure(
        self,
        *,
        camera: int | None = None,
        faint_whisper: bool | None = None,
        microphone: str | None = None,
        show_landmarks: bool | None = None,
        pack: int | None = None,
    ):
        reopen_cam = False
        reopen_mic = False
        with self.lock:
            if camera is not None and int(camera) != self.camera_index:
                self.camera_index = int(camera)
                reopen_cam = True
            if (
                not self.mic_locked_off
                and faint_whisper is not None
                and bool(faint_whisper) != self.faint_whisper
            ):
                self.faint_whisper = bool(faint_whisper)
                reopen_mic = True
            if not self.mic_locked_off and microphone is not None and str(microphone) != self.microphone:
                self.microphone = str(microphone)
                reopen_mic = True
            if show_landmarks is not None:
                self.show_landmarks = bool(show_landmarks)
            if pack is not None and int(pack) in PROMPT_PACKS and not self.recording:
                self.pack = int(pack)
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
        frame_times: list[float] = []
        last_mouth = None
        last_energy = 0.0
        while not self.stop_event.is_set():
            if cap is None or self._camera_dirty.is_set():
                self._camera_dirty.clear()
                if cap is not None:
                    cap.release()
                self._sampler.reset()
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

            ticks = self._sampler.push(now, frame)
            if self.recording:
                with self.lock:
                    if self.recording:
                        self.record_source_frames += 1
            for tick in ticks:
                if tick.frame is None:
                    with self.lock:
                        if self.recording:
                            self.record_discontinuities += 1
                    continue
                pts = self.tracker.landmarks(tick.frame)
                mouth = self.tracker.crop(tick.frame, pts) if pts is not None else None
                mv = (
                    self.tracker.crop_multiview(tick.frame, pts)
                    if (self.recording and mouth is not None and pts is not None)
                    else None
                )
                last_mouth = mouth
                energy = self._compute_energy(mouth) if mouth is not None else 0.0
                last_energy = energy
                with self.lock:
                    self.face_found = mouth is not None
                    self.motion_energy = energy
                    self.fps = fps
                    self.eye_distance = mouth.eye_distance if mouth is not None else 0.0
                    self.mouth_width_px = mouth.mouth_width_px if mouth is not None else 0.0
                    if self.recording:
                        if mouth is not None:
                            self.record_crops.append(mouth.image)
                            if mv is not None:
                                self.record_crops_112.append(mv[0])
                                self.record_lower_face_64.append(mv[1])
                            self.record_energies.append(energy)
                            self.record_lip_gaps.append(mouth.shape.copy())
                            self.record_jaw_gaps.append(
                                mouth.jaw.copy() if mouth.jaw is not None else np.zeros(4, dtype=np.float32)
                            )
                            self.record_outer_lips.append(
                                mouth.outer_lip_points.copy()
                                if mouth.outer_lip_points is not None
                                else np.zeros((20, 2), dtype=np.float32)
                            )
                            self.record_inner_lips.append(
                                mouth.inner_lip_points.copy()
                                if mouth.inner_lip_points is not None
                                else np.zeros((20, 2), dtype=np.float32)
                            )
                            self.record_jaw_pts.append(
                                mouth.jaw_points.copy()
                                if mouth.jaw_points is not None
                                else np.zeros((13, 2), dtype=np.float32)
                            )
                            self.record_eye_dists.append(mouth.eye_distance)
                            self.record_mouth_widths.append(mouth.mouth_width_px)
                            self.record_sample_times.append(tick.timestamp)
                            self.record_duplicates.append(tick.duplicate)
                            self.record_missing.append(False)
                        elif self.record_crops:
                            self.record_crops.append(self.record_crops[-1])
                            if self.record_crops_112:
                                self.record_crops_112.append(self.record_crops_112[-1])
                            if self.record_lower_face_64:
                                self.record_lower_face_64.append(self.record_lower_face_64[-1])
                            self.record_energies.append(0.0)
                            self.record_lip_gaps.append(self.record_lip_gaps[-1])
                            self.record_jaw_gaps.append(self.record_jaw_gaps[-1])
                            self.record_outer_lips.append(self.record_outer_lips[-1])
                            self.record_inner_lips.append(self.record_inner_lips[-1])
                            self.record_jaw_pts.append(self.record_jaw_pts[-1])
                            self.record_eye_dists.append(self.record_eye_dists[-1])
                            self.record_mouth_widths.append(self.record_mouth_widths[-1])
                            self.record_sample_times.append(tick.timestamp)
                            self.record_duplicates.append(True)
                            self.record_missing.append(True)

            h, w = frame.shape[:2]
            vis = cv2.flip(frame, 1)
            vis = cv2.resize(vis, (640, round(640 * h / w)))
            if last_mouth is not None:
                if self.show_landmarks:
                    _draw_landmarks(vis, last_mouth, w, h, last_energy)
                else:
                    vh, vw = vis.shape[:2]
                    cx = int((1.0 - last_mouth.center[0] / w) * vw)
                    cy = int((last_mouth.center[1] / h) * vh)
                    color = (180, 236, 140) if last_energy >= 0.032 else (190, 190, 200)
                    cv2.circle(vis, (cx, cy), 14, color, 2, cv2.LINE_AA)
            if self.recording:
                cv2.circle(vis, (24, 24), 8, (70, 70, 250), -1, cv2.LINE_AA)
                mode_tag = "REC · FAINT BOOST" if self.faint_whisper else "REC · SILENT"
                cv2.putText(vis, mode_tag, (38, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

            ok_enc, jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok_enc:
                with self.lock:
                    self.latest_jpeg = jpg.tobytes()

        if cap is not None:
            cap.release()

    def start_recording(self, prompt: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            self.record_crops = []
            self.record_crops_112 = []
            self.record_lower_face_64 = []
            self.record_energies = []
            self.record_lip_gaps = []
            self.record_jaw_gaps = []
            self.record_outer_lips = []
            self.record_inner_lips = []
            self.record_jaw_pts = []
            self.record_eye_dists = []
            self.record_mouth_widths = []
            self.record_sample_times = []
            self.record_duplicates = []
            self.record_missing = []
            self.record_discontinuities = 0
            self.record_source_frames = 0
            self.record_prompt = prompt
            self.record_started = time.perf_counter()
            self.recording = True
        return {"ok": True}

    def delete_last_take(self) -> dict[str, Any]:
        with self.lock:
            if not self.samples:
                return {"ok": False, "error": "No takes to delete."}
            removed = self.samples.pop()
        self._save_report()
        return {"ok": True, "removed": removed["clipIndex"], "summary": self.summary()}

    def stop_and_evaluate(self) -> dict[str, Any]:
        with self.lock:
            if not self.recording:
                return {"ok": False, "error": "Not recording"}
            self.recording = False
            crops_list = list(self.record_crops)
            crops_112_list = list(self.record_crops_112)
            lower_face_64_list = list(self.record_lower_face_64)
            energies = list(self.record_energies)
            lip_gaps = list(self.record_lip_gaps)
            jaw_gaps = list(self.record_jaw_gaps)
            outer_lips = list(self.record_outer_lips)
            inner_lips = list(self.record_inner_lips)
            jaw_pts = list(self.record_jaw_pts)
            eye_dists = list(self.record_eye_dists)
            mouth_widths = list(self.record_mouth_widths)
            sample_times_list = list(self.record_sample_times)
            duplicates_list = list(self.record_duplicates)
            missing_list = list(self.record_missing)
            discontinuities = int(self.record_discontinuities)
            source_frames = int(self.record_source_frames)
            prompt = dict(self.record_prompt or {"id": "custom", "category": "Custom", "text": ""})
            stopped_at = time.perf_counter()
            duration = max(0.05, stopped_at - self.record_started)
            use_mic = (not self.mic_locked_off) and self.faint_whisper and self.mic is not None
            mic_ref = self.mic

        if len(crops_list) < 4:
            return {"ok": False, "error": "Too few frames captured (<4). Make sure your face is visible and hold slightly longer."}

        crops = np.stack(crops_list)
        sample_times = np.asarray(sample_times_list, dtype=np.float64)
        audio_valid_ratio = 0.0
        audio_overflows = int(mic_ref.overflows) if mic_ref is not None else 0
        if use_mic and mic_ref is not None:
            if sample_times.size >= 2:
                t_a = float(sample_times[0])
                t_b = float(sample_times[-1]) + (1.0 / float(FPS))
                pcm, valid_mask = mic_ref.snapshot_interval(t_a, t_b)
                audio_valid_ratio = float(valid_mask.mean()) if valid_mask.size > 0 else 0.0
            else:
                pcm = mic_ref.snapshot(min(LAB_MIC_MAX_SECONDS, duration + 0.15))
                audio_valid_ratio = 1.0 if pcm.size > 0 else 0.0
        else:
            pcm = None

        t0 = time.perf_counter()
        self.english.set_context("")
        if len(crops) <= MAX_FRAMES and len(crops) <= Segmenter.limit:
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
            raw_hyps = self.reader.decode_hybrid(enc_feat, log_probs, beam_size=4)

            audio_hints: tuple[tuple[str, float], ...] = ()
            acoustics = None
            faint_text = ""
            faint_conf = -10.0
            if pcm is not None and pcm.size > 0:
                acoustics = analyze_whisper_acoustics(pcm)
                if acoustics.active and self.whisper_asr is not None and self.whisper_asr.available:
                    faint_text, faint_conf = self.whisper_asr.transcribe(pcm)
                    if faint_text and faint_conf >= -0.85:
                        audio_hints = ((faint_text, faint_conf),)

            pred = Window(crops, final=True, audio_hints=audio_hints, acoustics=acoustics).recognize(
                self.reader, self.english
            )
            final_pred = pred.ranked.strip()
        else:
            # Long take (>160 frames / >20s): stream through bounded synchronized windows.
            chunks = chunk_synchronized_take(crops, sample_times, pcm)
            part_preds: list[str] = []
            part_ctc: list[str] = []
            part_fw: list[str] = []
            fw_confs: list[float] = []
            raw_hyps = []
            blank_list: list[np.ndarray] = []
            ctc_emissions = 0
            for ch in chunks:
                ch_crops = ch["crops"]
                ch_pcm = ch["audio"]
                enc_feat, log_probs = self.reader.predict_features(ch_crops)
                blank_list.append(np.exp(log_probs[:, 0]))
                arg = np.argmax(log_probs, axis=-1)
                prev_id = 0
                for tid in arg:
                    tid_i = int(tid)
                    if tid_i != 0 and tid_i != prev_id:
                        ctc_emissions += 1
                    prev_id = tid_i
                acoustics = analyze_whisper_acoustics(ch_pcm) if (ch_pcm is not None and ch_pcm.size > 0) else None
                hints: tuple[tuple[str, float], ...] = ()
                if (
                    acoustics is not None
                    and acoustics.active
                    and self.whisper_asr is not None
                    and self.whisper_asr.available
                    and ch_pcm is not None
                ):
                    ft, fc = self.whisper_asr.transcribe(ch_pcm)
                    if ft:
                        part_fw.append(ft)
                        fw_confs.append(fc)
                    if ft and fc >= -0.85 and ch["local_start"] == 0 and ch["local_stop"] is None:
                        hints = ((ft, fc),)
                win = Window(
                    ch_crops,
                    final=True,
                    start=ch["local_start"],
                    stop=ch["local_stop"],
                    audio_hints=hints,
                    acoustics=acoustics,
                )
                pred = win.recognize(self.reader, self.english)
                if pred.raw:
                    part_ctc.append(pred.raw)
                if pred.ranked:
                    part_preds.append(pred.ranked)
            blank_probs = np.concatenate(blank_list) if blank_list else np.zeros(1, dtype=np.float32)
            ctc_raw = " ".join(part_ctc).strip()
            final_pred = " ".join(part_preds).strip()
            faint_text = " ".join(part_fw).strip()
            faint_conf = float(np.mean(fw_confs)) if fw_confs else -10.0

        decode_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        target = str(prompt.get("text", "")).strip()
        wer, edits, ref_words = compute_wer(target, final_pred)
        ctc_wer, _, _ = compute_wer(target, ctc_raw)

        prompt_id = str(prompt.get("id", "custom"))
        with self.lock:
            self._clip_counter += 1
            idx = self._clip_counter
            take_num = sum(1 for s in self.samples if s["id"] == prompt_id) + 1

        safe_id = re.sub(r"[^a-z0-9_]+", "_", prompt_id.lower())
        mode_slug = "fw" if use_mic else "silent"
        stem = f"clip_{idx:03d}_{safe_id}_take{take_num}_{mode_slug}"
        crops_path = self.session_dir / f"{stem}.npy"
        np.save(crops_path, crops)

        crops_112_path = None
        if len(crops_112_list) == len(crops):
            crops_112_path = self.session_dir / f"{stem}_112.npy"
            np.save(crops_112_path, np.stack(crops_112_list))

        lower_face_64_path = None
        if len(lower_face_64_list) == len(crops):
            lower_face_64_path = self.session_dir / f"{stem}_face64.npy"
            np.save(lower_face_64_path, np.stack(lower_face_64_list))

        landmarks_path = self.session_dir / f"{stem}_landmarks.npz"
        np.savez_compressed(
            landmarks_path,
            lip_gaps=np.stack(lip_gaps),
            jaw_gaps=np.stack(jaw_gaps),
            outer_lips=np.stack(outer_lips),
            inner_lips=np.stack(inner_lips),
            jaw_points=np.stack(jaw_pts),
            eye_distance=np.asarray(eye_dists, dtype=np.float32),
            mouth_width_px=np.asarray(mouth_widths, dtype=np.float32),
            energies=np.asarray(energies, dtype=np.float32),
            sample_times=sample_times,
            duplicates=np.asarray(duplicates_list, dtype=bool),
            missing=np.asarray(missing_list, dtype=bool),
        )
        strip_path = _save_crop_strip(crops, self.session_dir / f"{stem}_strip.jpg")

        audio_path = None
        if pcm is not None and pcm.size > 0:
            audio_path = self.session_dir / f"{stem}_audio.npy"
            np.save(audio_path, pcm.astype(np.float32))

        lip_arr = np.stack(lip_gaps)
        jaw_arr = np.stack(jaw_gaps)
        effective_fps = (
            (len(sample_times) - 1) / max(float(sample_times[-1] - sample_times[0]), 1e-3)
            if len(sample_times) >= 2
            else 0.0
        )
        med_mouth_w = float(np.median(mouth_widths)) if mouth_widths else 0.0
        record = {
            "clipIndex": idx,
            "take": take_num,
            "mode": "faint_whisper" if use_mic else "silent",
            "speaker_id": self.speaker_id,
            "session_id": self.session_id,
            "camera_id": f"cam_{self.camera_index}",
            "pack": self.pack,
            "split": str(prompt.get("split") or f"pack_{self.pack}"),
            "prompt_family": str(prompt.get("prompt_family") or prompt_id),
            "calibrationBucket": int(prompt.get("calibrationBucket") or 0),
            "modelId": self.model_id,
            "id": prompt_id,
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
                "wallDurationSec": round(duration, 2),
                "effectiveSampleFps": round(effective_fps, 2),
                "sourceFrames": source_frames,
                "duplicateSamples": int(sum(duplicates_list)),
                "missingSamples": int(sum(missing_list)),
                "discontinuities": discontinuities,
                "audioValidRatio": round(audio_valid_ratio, 4),
                "audioOverflows": audio_overflows,
                "timingVersion": 3,
                "decodeMs": decode_ms,
                "ctcEmissions": ctc_emissions,
                "meanBlankProb": round(float(blank_probs.mean()), 4),
                "minBlankProb": round(float(blank_probs.min()), 4),
                "maxMotionEnergy": round(float(max(energies)) if energies else 0.0, 4),
                "meanMotionEnergy": round(float(np.mean(energies)) if energies else 0.0, 4),
                "meanEyeDistPx": round(float(np.mean(eye_dists)) if eye_dists else 0.0, 1),
                "medianMouthWidthPx": round(med_mouth_w, 1),
                "lipApertureRange": round(float(np.ptp(lip_arr[:, 0])), 4),
                "jawDropRange": round(float(np.ptp(jaw_arr[:, 0])), 4),
                "cropMean": round(float(crops.mean()), 1),
                "cropStd": round(float(crops.std()), 1),
            },
            "cropsFile": str(crops_path),
            "crops112File": str(crops_112_path) if crops_112_path else None,
            "lowerFace64File": str(lower_face_64_path) if lower_face_64_path else None,
            "landmarksFile": str(landmarks_path),
            "stripFile": strip_path,
            "audioFile": str(audio_path) if audio_path else None,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }

        meta_path = self.session_dir / f"{stem}.json"
        meta_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

        with self.lock:
            self.samples.append(record)
        self._save_report()
        return {"ok": True, "sample": record, "summary": self.summary()}

    def _mode_wer(self, subset: list[dict[str, Any]]) -> tuple[float | None, int, int]:
        speech = [s for s in subset if s["refWords"] > 0]
        total_ref = sum(s["refWords"] for s in speech)
        total_edits = sum(s["edits"] for s in speech)
        if total_ref == 0:
            return None, 0, 0
        exact = sum(1 for s in speech if s["edits"] == 0)
        return round(100.0 * total_edits / total_ref, 1), exact, len(speech)

    def summary(self) -> dict[str, Any]:
        with self.lock:
            samples = list(self.samples)
        all_wer, exact, speech_n = self._mode_wer(samples)
        sil_wer, sil_exact, sil_n = self._mode_wer([s for s in samples if s["mode"] == "silent"])
        fw_wer, fw_exact, fw_n = self._mode_wer([s for s in samples if s["mode"] == "faint_whisper"])
        silence = [s for s in samples if s["refWords"] == 0]
        hallucinations = sum(1 for s in silence if bool(s["finalPred"].strip()))
        take_counts: dict[str, int] = {}
        for s in samples:
            take_counts[s["id"]] = take_counts.get(s["id"], 0) + 1
        return {
            "sessionDir": str(self.session_dir),
            "totalRecorded": len(samples),
            "speechRecorded": speech_n,
            "silenceRecorded": len(silence),
            "overallWer": all_wer if all_wer is not None else 0.0,
            "exactMatches": exact,
            "silentWer": sil_wer,
            "silentExact": sil_exact,
            "silentCount": sil_n,
            "faintWer": fw_wer,
            "faintExact": fw_exact,
            "faintCount": fw_n,
            "silenceHallucinations": hallucinations,
            "takeCounts": take_counts,
        }

    def _save_report(self):
        with self.lock:
            samples = list(self.samples)
        payload = {
            "summary": self.summary(),
            "modelId": self.model_id,
            "modelName": self.model_name,
            "speakerId": self.speaker_id,
            "sessionId": self.session_id,
            "pack": self.pack,
            "micLockedOff": self.mic_locked_off,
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
<title>Silent Whisper 4 — Calibration &amp; SFT Lab</title>
<style>
  :root {
    --bg: #09090b; --surface: #121216; --wash: #1b1b21; --line: #ffffff18;
    --ink: #f5f5f7; --muted: #a1a1ad; --accent: #8cecd9; --good: #55e7b4;
    --warn: #ffcf70; --bad: #ff7b7b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: Inter, "Segoe UI", system-ui, sans-serif; background: var(--bg); color: var(--ink); }
  header { display: flex; align-items: center; gap: 12px; padding: 12px 22px; border-bottom: 1px solid var(--line); background: var(--surface); flex-wrap: wrap; }
  header h1 { font-size: 16px; margin: 0; font-weight: 600; }
  .pill { font-size: 12px; padding: 3px 9px; border-radius: 99px; background: var(--wash); color: var(--accent); border: 1px solid var(--line); }
  .controls { margin-left: auto; display: flex; align-items: center; gap: 10px; font-size: 13px; color: var(--muted); flex-wrap: wrap; }
  select, input[type=text] { background: var(--wash); color: var(--ink); border: 1px solid var(--line); border-radius: 9px; padding: 6px 10px; font-size: 13px; max-width: 240px; }
  label.chk { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; color: var(--ink); }
  main { max-width: 1280px; margin: 0 auto; padding: 18px 22px 40px; display: grid; grid-template-columns: 450px 1fr; gap: 20px; }
  .card { background: var(--surface); border: 1px solid var(--line); border-radius: 18px; padding: 18px; }
  .cam-wrap { position: relative; border-radius: 14px; overflow: hidden; background: #000; aspect-ratio: 16/9; }
  .cam-wrap img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .cam-meta { display: flex; justify-content: space-between; margin-top: 10px; font-size: 12.5px; color: var(--muted); }
  .energy-bar { height: 6px; border-radius: 99px; background: var(--wash); margin-top: 8px; overflow: hidden; }
  .energy-fill { height: 100%; background: var(--accent); width: 0%; transition: width .08s linear; }
  .legend { display: flex; gap: 12px; margin-top: 10px; font-size: 11.5px; color: var(--muted); flex-wrap: wrap; }
  .legend span::before { content: "● "; }
  .leg-lip::before { color: #9bf0a5; } .leg-in::before { color: #78dcff; } .leg-jaw::before { color: #ffbe5f; }
  .prompt-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
  .prompt-cat { font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--accent); }
  .take-badge { font-size: 12px; padding: 3px 9px; border-radius: 99px; background: var(--wash); color: var(--ink); border: 1px solid var(--line); }
  .prompt-text { font-size: 22px; font-weight: 620; margin: 8px 0 6px; line-height: 1.38; }
  .prompt-note { font-size: 13px; color: var(--warn); margin-bottom: 12px; }
  .btn-row { display: flex; gap: 8px; margin-top: 12px; flex-wrap: wrap; }
  button { cursor: pointer; border: 1px solid var(--line); background: var(--wash); color: var(--ink); border-radius: 11px; padding: 9px 14px; font-size: 13.5px; font-weight: 550; }
  button.primary { background: var(--accent); color: #08201b; border-color: transparent; }
  button.recording { background: var(--bad); color: #1f0404; border-color: transparent; }
  button:disabled { opacity: .45; cursor: default; }
  .compare { margin-top: 14px; display: grid; gap: 8px; padding: 14px; border-radius: 14px; background: var(--wash); border: 1px solid var(--line); }
  .cmp-row { display: flex; justify-content: space-between; gap: 12px; font-size: 13.5px; }
  .cmp-row span { color: var(--muted); min-width: 118px; }
  .cmp-row strong { text-align: right; word-break: break-word; }
  .good { color: var(--good); } .warn { color: var(--warn); } .bad { color: var(--bad); }
  .stats-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-bottom: 14px; }
  .stat { background: var(--wash); border: 1px solid var(--line); border-radius: 12px; padding: 9px 10px; }
  .stat small { display: block; color: var(--muted); font-size: 11px; }
  .stat strong { font-size: 18px; }
  .custom-row { display: flex; gap: 8px; margin-top: 12px; }
  .custom-row input { flex: 1; max-width: none; }
  table { width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 12.5px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }
  th { color: var(--muted); font-weight: 500; }
  .mode-tag { font-size: 11px; padding: 2px 6px; border-radius: 6px; background: var(--wash); border: 1px solid var(--line); white-space: nowrap; }
  .mode-fw { color: var(--accent); }
  .beams { font-size: 11.5px; color: var(--muted); }
  .path-note { font-size: 11.5px; color: var(--muted); margin-top: 10px; word-break: break-all; }
</style>
</head>
<body>
<header>
  <h1 id="labTitle">Silent Whisper 4 · Calibration &amp; SFT Lab</h1>
  <span class="pill" id="progressPill">1 / 62</span>
  <div class="controls">
    <select id="packSelect" title="Prompt pack"></select>
    <select id="camSelect" title="Camera"></select>
    <label class="chk"><input type="checkbox" id="lmToggle" checked/> Landmarks</label>
    <label class="chk" id="fwWrap"><input type="checkbox" id="fwToggle"/> Faint Whisper Boost</label>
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
    <div class="legend">
      <span class="leg-lip">Outer lips</span>
      <span class="leg-in">Inner lips</span>
      <span class="leg-jaw">Jawline</span>
      <span>Bottom-right: exact 88×88 crop</span>
    </div>
    <div class="path-note" id="sessionPath">Saving clips, landmarks &amp; crops locally…</div>
  </section>

  <section class="card">
    <div class="stats-grid">
      <div class="stat"><small>Takes</small><strong id="statCount">0</strong></div>
      <div class="stat"><small>Silent WER</small><strong id="statSilentWer">—</strong></div>
      <div class="stat"><small>Faint Boost WER</small><strong id="statFwWer">—</strong></div>
      <div class="stat"><small>Exact Takes</small><strong id="statExact">0</strong></div>
      <div class="stat"><small>Silence Halluc.</small><strong id="statHalluc">0</strong></div>
    </div>

    <div class="prompt-head">
      <div class="prompt-cat" id="promptCat">Short</div>
      <span class="take-badge" id="takeBadge">0 takes</span>
    </div>
    <div class="prompt-text" id="promptText">hello</div>
    <div class="prompt-note" id="promptNote"></div>

    <div class="btn-row">
      <button id="recBtn" class="primary">Start Take (Space)</button>
      <button id="prevBtn">← Prev</button>
      <button id="nextBtn">Next →</button>
      <button id="undoBtn" title="Remove last recorded take">Undo last take</button>
    </div>

    <div class="custom-row">
      <input id="customInput" type="text" placeholder="Type any custom phrase to record multiple takes…"/>
      <button id="customBtn">Use custom</button>
    </div>

    <div class="compare" id="compareBox" style="display:none">
      <div class="cmp-row"><span>Script (Truth)</span><strong id="cmpTarget"></strong></div>
      <div class="cmp-row"><span>Model Thought</span><strong id="cmpFinal"></strong></div>
      <div class="cmp-row"><span>CTC Raw Saw</span><strong id="cmpCtc"></strong></div>
      <div class="cmp-row" id="cmpFwRow" style="display:none"><span>Faint Whisper</span><strong id="cmpFw"></strong></div>
      <div class="cmp-row"><span>Hybrid Beams</span><strong class="beams" id="cmpBeams"></strong></div>
      <div class="cmp-row"><span>WER / Landmarks</span><strong id="cmpStats"></strong></div>
    </div>

    <table>
      <thead><tr><th>#</th><th>Mode</th><th>Script</th><th>Model Output</th><th>CTC</th><th>WER</th></tr></thead>
      <tbody id="historyBody"></tbody>
    </table>
  </section>
</main>
<script>
let prompts = [];
let idx = 0;
let recording = false;
let takeCounts = {};

async function api(path, body) {
  const res = await fetch(path, body ? {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
  } : undefined);
  return res.json();
}

function renderPrompt() {
  const p = prompts[idx] || { id: "done", category: "Done", text: "All prompts done!" };
  const n = takeCounts[p.id] || 0;
  document.getElementById("promptCat").textContent = `${p.category} · Prompt ${idx + 1} of ${prompts.length}`;
  document.getElementById("takeBadge").textContent = `${n} ${n === 1 ? "take" : "takes"}`;
  document.getElementById("promptText").textContent = p.text ? `"${p.text}"` : "[ SILENT / DO NOT SPEAK ]";
  document.getElementById("promptNote").textContent =
    p.note || "Press Space to record a take. Record multiple takes (or toggle Faint Whisper Boost) on the same prompt!";
  document.getElementById("progressPill").textContent = `${idx + 1} / ${prompts.length}`;
}

function renderSummary(s) {
  takeCounts = s.takeCounts || {};
  document.getElementById("statCount").textContent = s.totalRecorded;
  document.getElementById("statSilentWer").textContent = s.silentCount ? `${s.silentWer}%` : "—";
  document.getElementById("statFwWer").textContent = s.faintCount ? `${s.faintWer}%` : "—";
  document.getElementById("statExact").textContent = `${s.exactMatches}/${s.speechRecorded}`;
  document.getElementById("statHalluc").textContent = s.silenceHallucinations;
  document.getElementById("sessionPath").textContent = `Saved locally: ${s.sessionDir}`;
  renderPrompt();
}

function renderHistory(samples) {
  const body = document.getElementById("historyBody");
  body.innerHTML = "";
  for (const s of [...samples].reverse()) {
    const tr = document.createElement("tr");
    const cls = s.wer === 0 ? "good" : s.wer <= 35 ? "warn" : "bad";
    const modeLabel = s.mode === "faint_whisper"
      ? `<span class="mode-tag mode-fw">Boost #${s.take}</span>`
      : `<span class="mode-tag">Silent #${s.take}</span>`;
    tr.innerHTML = `<td>${s.clipIndex}</td><td>${modeLabel}</td><td>${s.target || "<i>(silence)</i>"}</td>` +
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
    `Take #${sample.take} · WER ${sample.wer}% · ${d.nFrames}f (${d.durationSec}s) · mouth=${d.medianMouthWidthPx || 0}px · lipΔ=${d.lipApertureRange} jawΔ=${d.jawDropRange} · eye=${d.meanEyeDistPx}px · ${d.decodeMs} ms`;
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
    btn.textContent = "Start Take (Space)";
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
document.getElementById("undoBtn").onclick = async () => {
  if (recording) return;
  const res = await api("/api/undo", {});
  if (res.ok) {
    renderSummary(res.summary);
    const st = await api("/api/state");
    renderHistory(st.samples);
  }
};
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
  document.getElementById("labTitle").textContent = `${st.modelName || "Silent Whisper 3 Pro"} · v4 Calibration Lab`;
  renderSummary(st.summary);
  renderHistory(st.samples);

  const packSel = document.getElementById("packSelect");
  packSel.innerHTML = Object.entries(st.packLabels || {}).map(([k, label]) =>
    `<option value="${k}" ${Number(k) === st.pack ? "selected" : ""}>${label}</option>`
  ).join("");
  packSel.onchange = async () => {
    if (recording) return;
    await api("/api/config", { pack: Number(packSel.value) });
    const next = await api("/api/state");
    prompts = next.prompts;
    idx = 0;
    renderPrompt();
  };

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

  const lm = document.getElementById("lmToggle");
  lm.checked = !!st.showLandmarks;
  lm.onchange = () => api("/api/config", { showLandmarks: lm.checked });

  const fw = document.getElementById("fwToggle");
  fw.checked = !!st.faintWhisper;
  if (st.micLockedOff) {
    fw.disabled = true;
    micSel.disabled = true;
    document.getElementById("fwWrap").title = "Mic disabled (--mic-off camera-only calibration)";
  } else {
    fw.onchange = () => api("/api/config", { faintWhisper: fw.checked });
  }

  setInterval(async () => {
    try {
      const m = await api("/api/telemetry");
      const mw = Math.round(m.mouthWidthPx || 0);
      const mwTag = mw >= 64 ? `mouth ${mw}px ✓` : `mouth ${mw}px (move closer ≥64px)`;
      document.getElementById("faceStatus").textContent = m.faceFound
        ? `Face locked · ${mwTag} · eye ${Math.round(m.eyeDistance)}px`
        : "Position face in view";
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
                    lm = engine.show_landmarks
                    pack = engine.pack
                self._send_json(
                    {
                        "prompts": PROMPT_PACKS[pack],
                        "pack": pack,
                        "packLabels": PACK_LABELS,
                        "modelId": engine.model_id,
                        "modelName": engine.model_name,
                        "micLockedOff": engine.mic_locked_off,
                        "samples": samples,
                        "summary": engine.summary(),
                        "devices": list_devices(),
                        "camera": cam,
                        "faintWhisper": fw,
                        "showLandmarks": lm,
                    }
                )
                return

            if self.path == "/api/telemetry":
                with engine.lock:
                    payload = {
                        "faceFound": engine.face_found,
                        "motionEnergy": engine.motion_energy,
                        "fps": engine.fps,
                        "eyeDistance": engine.eye_distance,
                        "mouthWidthPx": engine.mouth_width_px,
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
            if self.path == "/api/undo":
                self._send_json(engine.delete_last_take())
                return
            if self.path == "/api/config":
                engine.configure(
                    camera=data.get("camera"),
                    faint_whisper=data.get("faintWhisper"),
                    microphone=data.get("microphone"),
                    show_landmarks=data.get("showLandmarks"),
                    pack=data.get("pack"),
                )
                self._send_json({"ok": True})
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Silent Whisper 4 Calibration & SFT Lab")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--pack", type=int, default=4, choices=sorted(PROMPT_PACKS.keys()))
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID, choices=list(MODEL_IDS))
    parser.add_argument("--models-dir", type=Path, default=None, help="Optional custom models directory (e.g. Exp 2 staged weights)")
    parser.add_argument("--speaker", type=str, default="personal_1")
    parser.add_argument("--mic-off", action="store_true", help="Hard camera-only lock (zero microphone initialization)")
    parser.add_argument("--faint-whisper", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    engine = LabEngine(
        camera_index=args.camera,
        faint_whisper=args.faint_whisper,
        pack=args.pack,
        model_id=args.model,
        speaker_id=args.speaker,
        mic_locked_off=args.mic_off,
        models_dir=args.models_dir,
    )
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
