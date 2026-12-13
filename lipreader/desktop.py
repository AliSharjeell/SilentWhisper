"""Local desktop dictation. All Tk operations run on the main thread."""

import tkinter as tk
from collections import deque
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Thread
from tkinter import messagebox

from PIL import ImageTk

from .english import sentence
from .language import English
from .live import listen
from .model import Reader
from .preview import render
from .profile import Profile
from .worker import Caption

PAPER = "#F3F5F3"
INK = "#162A2C"
MUTED = "#52686A"
TEAL = "#046754"
WHITE = "#FFFFFF"
LINE = "#DDE6E1"
FONT = "Segoe UI"


def label(parent, text, size=10, color=INK, bold=False, **extra):
    return tk.Label(
        parent,
        text=text,
        bg=parent.cget("bg"),
        fg=color,
        anchor="w",
        font=(FONT, size, "bold" if bold else "normal"),
        **extra,
    )


def button(parent, text, action, primary=False):
    return tk.Button(
        parent,
        text=text,
        command=action,
        bg=TEAL if primary else "#E5ECE8",
        fg=WHITE if primary else INK,
        activebackground="#B5EBD9",
        activeforeground=INK,
        relief="flat",
        borderwidth=0,
        font=(FONT, 10, "bold"),
        cursor="hand2",
        padx=16,
        pady=8,
        highlightthickness=0,
    )


class App:
    def __init__(self, root: tk.Tk, threads=8, camera=0, video: Path | None = None, whisper=False):
        self.root = root
        self.threads, self.camera, self.video = threads, camera, video
        self.reader = self.english = None
        self.profile = Profile.load()
        self.events = SimpleQueue()
        self.previews = deque(maxlen=1)
        self.stop = Event()
        self.whisper = Event()
        if whisper:
            self.whisper.set()
        self.running = False
        self.closing = False
        self.last = None
        root.title("Webcam to Text")
        root.configure(bg=PAPER)
        root.geometry("1020x530")
        root.minsize(850, 495)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Control-Return>", lambda _: self.toggle())
        root.bind("<Control-Shift-C>", lambda _: self.copy())
        self.layout()
        root.after(30, self.poll)
        self.toggle()

    def layout(self):
        header = tk.Frame(self.root, bg=PAPER)
        header.pack(fill="x", padx=26, pady=(20, 18))
        label(header, "Webcam to Text", 20, bold=True).pack(side="left")
        self.power = button(header, "Stop camera", self.toggle, True)
        self.power.pack(side="right")
        self.whisper_control = tk.BooleanVar(self.root, value=self.whisper.is_set())
        tk.Checkbutton(
            header,
            text="Whisper",
            variable=self.whisper_control,
            bg=PAPER,
            activebackground=PAPER,
            fg=TEAL,
            font=(FONT, 10, "bold"),
            cursor="hand2",
            command=self.change_mode,
        ).pack(side="right", padx=(0, 12))
        self.pinned = tk.BooleanVar(self.root)
        tk.Checkbutton(
            header,
            text="Keep on top",
            variable=self.pinned,
            bg=PAPER,
            activebackground=PAPER,
            fg=INK,
            font=(FONT, 10),
            cursor="hand2",
            command=lambda: self.root.attributes("-topmost", self.pinned.get()),
        ).pack(side="right", padx=(0, 14))
        label(header, "English    /    On device", 10, MUTED).pack(side="right", padx=20)

        panes = tk.Frame(self.root, bg=PAPER)
        panes.pack(fill="both", expand=True, padx=26)
        panes.columnconfigure(0, weight=10, uniform="pane")
        panes.columnconfigure(1, weight=11, uniform="pane")
        panes.rowconfigure(0, weight=1)
        left = tk.Frame(panes, bg=INK)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 9))
        status = tk.Frame(left, bg=INK)
        status.pack(side="top", fill="x", padx=16, pady=(12, 10))
        self.state = label(status, "Starting", 11, "#93EACB", True)
        self.state.pack(side="left")
        self.rate = label(status, "", 10, "#D7E8E2")
        self.rate.pack(side="right")
        self.hint = label(left, "", 10, WHITE, justify="left", wraplength=360)
        self.hint.pack(side="bottom", fill="x", padx=16, pady=14)
        self.screen = tk.Canvas(left, bg="#0C1B1D", highlightthickness=0, width=1, height=1)
        self.screen.pack(fill="both", expand=True)
        self.picture = self.screen.create_image(0, 0)
        self.notice = self.screen.create_text(
            0, 0, text="Loading models…", fill=WHITE, font=(FONT, 12), width=300, justify="center"
        )
        self.screen.bind("<Configure>", self.center)

        right = tk.Frame(panes, bg=WHITE, highlightbackground=LINE, highlightthickness=1)
        right.grid(row=0, column=1, sticky="nsew", padx=(9, 0))
        actions = tk.Frame(right, bg=WHITE)
        actions.pack(side="bottom", fill="x", padx=18, pady=(12, 18))
        button(actions, "Copy text", self.copy, True).pack(side="right")
        button(actions, "Clear", self.clear).pack(side="left")
        self.teach = button(actions, "Correct last", self.correct)
        self.teach.configure(state="disabled")
        self.teach.pack(side="left", padx=8)
        tk.Frame(right, height=1, bg=LINE).pack(side="bottom", fill="x", padx=18)
        self.draft = label(right, "", 13, TEAL, justify="left", wraplength=390)
        self.draft.pack(side="bottom", fill="x", padx=18, pady=12)
        top = tk.Frame(right, bg=WHITE)
        top.pack(fill="x", padx=18, pady=(16, 10))
        label(top, "Transcript", 13, bold=True).pack(side="left")
        self.latency = label(top, "", 9, MUTED)
        self.latency.pack(side="right")
        self.text = tk.Text(
            right,
            wrap="word",
            font=(FONT, 16),
            fg=INK,
            bg=WHITE,
            insertbackground=TEAL,
            spacing3=6,
            borderwidth=0,
            highlightthickness=0,
            height=2,
            width=1,
            undo=True,
        )
        self.text.pack(fill="both", expand=True, padx=20, pady=4)
        self.text.bind("<Configure>", lambda e: self.draft.configure(wraplength=e.width))
        self.instructions = "No microphone or recording.    Ctrl + Enter toggles the camera.    Ctrl + Shift + C copies text."
        self.footer = label(self.root, self.instructions, 10, MUTED)
        self.footer.pack(fill="x", padx=26, pady=(12, 16))

    def change_mode(self):
        if self.whisper_control.get():
            self.whisper.set()
            self.footer.configure(
                text="Whisper mode detects smaller movements. Pause with your lips still."
            )
        else:
            self.whisper.clear()
            self.footer.configure(text=self.instructions)

    def center(self, event):
        for item in (self.picture, self.notice):
            self.screen.coords(item, event.width // 2, event.height // 2)

    def toggle(self):
        if self.running:
            self.stop.set()
            self.power.configure(text="Stopping…", state="disabled")
            return
        self.running = True
        self.stop.clear()
        self.power.configure(text="Stop replay" if self.video else "Stop camera", state="normal")
        self.state.configure(text="Starting")
        self.hint.configure(text="First launch downloads model files once.")
        self.screen.itemconfigure(self.notice, text="Loading models…")
        Thread(target=self.run, daemon=True, name="Capture").start()

    def run(self):
        try:
            if self.reader is None:
                self.reader = Reader(self.threads)
            if self.english is None:
                self.english = English()
            if not self.stop.is_set():
                self.events.put("opening")
                listen(
                    self.reader,
                    self.english,
                    self.events.put,
                    self.stop,
                    self.camera,
                    self.video,
                    preview=lambda *args: self.previews.append(render(*args)),
                    whisper=self.whisper.is_set,
                )
        except Exception as error:  # noqa: BLE001 - show worker failures on the GUI thread
            self.events.put(error)
        finally:
            self.events.put("closed")

    def poll(self):
        while not self.events.empty():
            event = self.events.get()
            if isinstance(event, Caption):
                self.caption(event)
            elif isinstance(event, Exception) and not self.closing:
                messagebox.showerror("Webcam to Text", str(event), parent=self.root)
            elif event == "opening":
                self.screen.itemconfigure(
                    self.notice, text="Opening video…" if self.video else "Opening camera…"
                )
            elif event == "closed":
                self.running = False
                self.previews.clear()
                self.state.configure(text="Stopped")
                self.power.configure(
                    text="Replay" if self.video else "Start camera", state="normal"
                )
                self.screen.itemconfigure(self.picture, image="")
                self.photo = None
                self.screen.itemconfigure(
                    self.notice, text="Replay finished" if self.video else "Camera off"
                )
                self.hint.configure(text="Edit or copy your transcript at any time.")
                self.rate.configure(text="")
                self.draft.configure(text="")
        if self.previews:
            view = self.previews.pop()
            self.screen.itemconfigure(self.notice, text="")
            view.image.thumbnail((self.screen.winfo_width(), self.screen.winfo_height()))
            self.photo = ImageTk.PhotoImage(view.image)
            self.screen.itemconfigure(self.picture, image=self.photo)
            self.state.configure(text="●  " + view.state)
            self.hint.configure(text=view.hint)
            self.rate.configure(text=f"{view.fps:.0f} fps" if view.fps else "")
        self.root.after(25, self.poll)

    def caption(self, event):
        text = sentence(event.prediction.text(self.profile))
        self.latency.configure(text=f"{event.elapsed * 1000:.0f} ms decode")
        self.draft.configure(text="" if event.final else text)
        if event.final and text:
            if self.text.get("1.0", "end-1c"):
                self.text.insert("end", "\n")
            self.text.insert("end", text)
            self.text.see("end")
            self.last = (event.prediction.raw, text)
            self.teach.configure(state="normal")
            raw = sentence(event.prediction.raw)
            if raw and raw != text:
                alternative = raw if len(raw) <= 78 else raw[:77] + "…"
                self.footer.configure(text=f"Before corrections    /    {alternative}")
            else:
                self.footer.configure(
                    text="Review before copying. Green text is a draft and can change."
                )

    def copy(self):
        text = self.text.get("1.0", "end-1c").strip()
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.footer.configure(text="Transcript copied. Paste with Ctrl + V.")
        else:
            self.footer.configure(text="Pause after a phrase to finish it before copying.")

    def clear(self):
        self.text.delete("1.0", "end")
        self.text.edit_reset()
        self.last = None
        self.teach.configure(state="disabled")
        self.latency.configure(text="")
        self.footer.configure(text=self.instructions)

    def correct(self):
        if not self.last:
            return
        raw, previous = self.last
        from tkinter.simpledialog import askstring

        corrected = askstring(
            "Correct last phrase",
            "Enter the intended words. Matching corrections are saved locally.",
            initialvalue=previous,
            parent=self.root,
        )
        if not corrected or not corrected.strip():
            return
        corrected = corrected.strip()
        if self.last == (raw, previous) and self.text.get("end-1c linestart", "end-1c") == previous:
            self.text.delete(f"end-1c-{len(previous)}c", "end-1c")
            self.text.insert("end", corrected)
            self.last = (raw, corrected)
        learned = self.profile.learn(raw, corrected)
        if learned:
            self.profile.save()
            self.footer.configure(text="Saved correction on this laptop.")
        else:
            self.footer.configure(
                text="No new pattern learned. A correction needs nearby matching words."
            )

    def close(self):
        if not self.closing:
            self.closing = True
            self.root.after(4000, self.root.destroy)
        self.stop.set()
        self.root.withdraw()
        # Give native capture and inference time to release their resources.
        if self.running:
            self.root.after(100, self.close)
        else:
            self.root.destroy()


def show(threads: int, camera: int, video: Path | None, whisper=False):
    root = tk.Tk()
    App(root, threads, camera, video, whisper)
    root.mainloop()
