"""Resumable camera-only calibration. No transcription, external services or audio."""

import argparse
import json
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import ttk

from lipreader.v4_prompts import V4_SESSION_A_PROMPTS, V4_SESSION_B_PROMPTS, V4_SESSION_C_PROMPTS

PACKS = {"A": V4_SESSION_A_PROMPTS, "B": V4_SESSION_B_PROMPTS, "C": V4_SESSION_C_PROMPTS}
ROOT = Path(__file__).resolve().parents[1] / ".local" / "silent-calibration"


class Recorder:
    def __init__(self, window, session, camera):
        self.root, self.camera = window, camera
        self.prompts = PACKS[session]
        self.folder = ROOT / session
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "report.json"
        self.data = (
            json.loads(self.path.read_text())
            if self.path.exists()
            else {"sessionId": datetime.now().strftime("%Y%m%d_%H%M%S_") + session, "samples": []}
        )
        self.saved = self.data["samples"]
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.frames = None
        self.preview = None
        self.failure = None
        self.worker = None
        self.last = 0
        window.title(f"Silent Whisper   /   Session {session}    ·    Mic off")
        window.configure(bg="#10141e")
        window.geometry("740x635")

        def label(size, color, **opts):
            item = tk.Label(
                window, font=("Segoe UI", size), fg=color, bg="#10141e", wraplength=680, **opts
            )
            item.pack(pady=8)
            return item

        self.count = label(12, "#93bcff")
        self.bar = ttk.Progressbar(window, length=620, maximum=len(self.prompts))
        self.bar.pack()
        self.prompt = label(21, "#ffffff")
        self.image = label(
            12, "#b3c4dc", text="Only mouth crops are saved. No microphone or speech recognition."
        )
        self.info = label(12, "#90ebca")
        self.btn = tk.Button(
            window,
            bg="#2866e9",
            fg="white",
            font=("Segoe UI", 14),
            borderwidth=0,
            padx=26,
            pady=9,
            command=self.toggle,
        )
        self.btn.pack(pady=6)
        self.undo = tk.Button(window, text="Redo previous take", command=self.redo)
        self.undo.pack(pady=5)
        label(
            11,
            "#b3c4dc",
            text="Mouth the words naturally without a sound. Space starts and stops each take.\nClose anytime to pause. Saved takes resume automatically.",
        )
        window.bind("<KeyRelease-space>", self.space)
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.show()
        self.tick()

    def space(self, event):
        if time.monotonic() - self.last > 0.4:
            self.btn.invoke()
        return "break"

    def show(self):
        n = len(self.saved)
        self.bar["value"] = n
        self.count.config(
            text=f"{n} of {len(self.prompts)} saved    /    {sum(bool(s['target']) for s in self.saved)} sentences    /    Mic off"
        )
        self.undo.config(state="normal" if n else "disabled")
        if n == len(self.prompts):
            self.prompt.config(text="Session saved. You can close this window.")
            self.btn.config(text="Finished", state="disabled")
            self.stop.set()
            self.image.config(image="", text="")
            self.info.config(text="Camera stopped")
            return
        p = self.prompts[n]
        self.prompt.config(text=p["text"] or p["note"])
        self.btn.config(
            text="Open camera"
            if not self.worker or self.stop.is_set()
            else "Start take   ·   Space",
            state="normal",
        )
        self.info.config(text="Read first, then start. Leave a short pause at both ends.")

    def capture(self):
        cap = tracker = None
        try:
            import cv2

            from lipreader.video import UniformSampler
            from lipreader.vision import Tracker

            cv2.setNumThreads(1)
            tracker = Tracker()
            sampler = UniformSampler()
            cap = cv2.VideoCapture(self.camera, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.camera)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            while not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Close other camera apps, then reopen the recorder.")
                for tick in sampler.push(time.perf_counter(), frame):
                    m = tracker.track(tick.frame) if tick.frame is not None else None
                    with self.lock:
                        self.preview = m.image if m is not None else None
                        if self.frames is not None and len(self.frames) < 501:
                            if m is None or tick.discontinuity:
                                self.bad = True
                            else:
                                self.frames.append(m.image)
        except Exception as e:  # noqa: BLE001 - display camera failures in the UI
            self.failure = str(e)
        finally:
            if cap is not None:
                cap.release()
            if tracker is not None:
                tracker.close()

    def tick(self):
        if self.failure:
            self.info.config(text=self.failure)
            self.btn.config(state="disabled")
        elif self.worker and not self.stop.is_set():
            from PIL import Image, ImageTk

            frame = self.preview
            if frame is not None:
                self.photo = ImageTk.PhotoImage(Image.fromarray(frame).resize((155, 155)))
                self.image.config(image=self.photo, text="")
            else:
                self.image.config(image="", text="Center your face in the camera")
            self.btn.config(
                state="normal" if frame is not None or self.frames is not None else "disabled"
            )
            if self.frames is not None:
                self.info.config(
                    text=f"Recording   ·   {len(self.frames) / 25:.1f} seconds", fg="#ffa799"
                )
                if len(self.frames) > 500:
                    self.toggle()
        self.root.after(90, self.tick)

    def persist(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2))
        tmp.replace(self.path)

    def redo(self):
        if self.saved and self.frames is None:
            self.saved.pop()
            self.persist()
            self.show()

    def toggle(self):
        self.last = time.monotonic()
        if not self.worker or self.stop.is_set():
            if self.worker and self.worker.is_alive():
                return
            self.stop.clear()
            self.preview = None
            self.worker = threading.Thread(target=self.capture, daemon=True)
            self.worker.start()
            self.btn.config(text="Start take   ·   Space", state="disabled")
            return
        with self.lock:
            if self.frames is None:
                if self.preview is None:
                    return
                self.frames = []
                self.bad = False
                self.btn.config(text="Stop and save   ·   Space")
                self.undo.config(state="disabled")
                return
            frames, self.frames = self.frames, None
        self.info.config(fg="#90ebca")
        self.show()
        p = self.prompts[len(self.saved)]
        if (
            self.bad
            or len(frames) < (35 if not p["text"] else max(15, 3 * len(p["text"].split())))
            or len(frames) > 500
        ):
            self.info.config(
                text="Please retry. Keep your mouth visible for the full take (under 20 s)."
            )
            return
        import numpy as np

        path = self.folder / (p["id"] + ".npy")
        np.save(path, np.stack(frames), allow_pickle=False)
        self.saved.append(
            dict(
                **p,
                target=p["text"],
                clipIndex=len(self.saved) + 1,
                mode="silent",
                session_id=self.data["sessionId"],
                speaker_id="personal_1",
                camera_id=f"cam_{self.camera}",
                cropsFile=str(path),
                timestamp=datetime.now().isoformat(),
                diagnostics={"nFrames": len(frames)},
            )
        )
        self.persist()
        self.show()

    def close(self):
        self.stop.set()
        self.root.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session", choices=PACKS, default="A", nargs="?")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    window = tk.Tk()
    recorder = Recorder(window, args.session, args.camera)
    window.mainloop()
    if recorder.worker:
        recorder.worker.join(timeout=3)
