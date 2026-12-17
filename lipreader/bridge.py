"""Private JSON-lines pipe between the Windows shell and the warm visual decoder."""

import base64
import gc
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2

from .assets import (
    DEFAULT_MODEL_ID,
    HF_REPO,
    MODEL_CATALOG,
    ROOT,
    delete_model_bundle,
    ensure_all_models,
    first_installed_model,
    list_model_catalog,
    missing_bytes,
    model_display_name,
    models_ready,
    normalize_model_id,
)
from .av_fusion import AVFusionSession
from .camera import WarmCamera
from .capture import list_sources, monitor_frames, video_frames, window_frames
from .devices import list_devices
from .dictation import Paragraph, correct_test, local_profile
from .faint_whisper import FaintWhisperASR
from .language import English
from .live import listen
from .model import Reader
from .stream import DEFAULT_POLICY, VALID_POLICIES
from .target import Target, UnsafeTarget
from .terms import Terms
from .vision import Tracker

REPLAY = ROOT / "test.mp4"
lock = threading.Lock()
_session_counter = 0
_session_lock = threading.Lock()


def _next_session_id() -> int:
    global _session_counter
    with _session_lock:
        _session_counter += 1
        return _session_counter


def emit(kind, **data):
    with lock:
        print(json.dumps({"type": kind, **data}, separators=(",", ":")), flush=True)


class Writer:
    def __init__(self, session_id: int = 0):
        self.session_id = session_id
        self.target = None
        self._lock = threading.Lock()
        self._pending: str | None = None
        self._closed = False

    def bind(self, hwnd):
        import comtypes

        comtypes.CoInitialize()
        try:
            self.target = Target(hwnd)
            emit("bound")
        except Exception as exc:  # noqa: BLE001 - fail closed on COM/provider exceptions
            self.disable(exc)

    def disable(self, error):
        self.target = None
        with self._lock:
            self._pending = None
            self._closed = True
        print(f"[target] disabled: {error!r}", file=sys.stderr, flush=True)
        message = str(error) if isinstance(error, UnsafeTarget) else "Can't verify this text field."
        emit("warning", message=message + " Your transcript stays in the app.")

    def queue(self, text: str, *, session_id: int | None = None) -> bool:
        with self._lock:
            if self._closed:
                return False
            if session_id is not None and session_id != self.session_id:
                return False
            already_queued = self._pending is not None
            self._pending = text
            return not already_queued

    def flush(self):
        while True:
            with self._lock:
                if self._closed:
                    self._pending = None
                    return
                text = self._pending
                self._pending = None
            if text is None or not self.target:
                return
            try:
                self.target.update(text)
            except Exception as exc:  # noqa: BLE001 - never retarget after a write failure
                self.disable(exc)
                return

    def close(self):
        import comtypes

        self.target = None
        with self._lock:
            self._pending = None
            self._closed = True
        comtypes.CoUninitialize()


class RuntimePool:
    """Keep models, face tracker and webcam warm between sessions until an idle timeout."""

    def __init__(self, unload_minutes: int = 5, model_id: str | None = None):
        self._lock = threading.Lock()
        self.model_id: str = normalize_model_id(model_id)
        self.reader: Reader | None = None
        self.english: English | None = None
        self.tracker: Tracker | None = None
        self.whisper_asr: FaintWhisperASR | None = None
        self.av_fusion: AVFusionSession | None = None
        self.camera = WarmCamera()
        self.unload_minutes = unload_minutes
        self._timer: threading.Timer | None = None
        self._active = False
        self._generation = 0

    def _cancel_timer_locked(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _schedule_locked(self, minutes: int, generation: int):
        self._cancel_timer_locked()
        if minutes <= 0:
            return
        timer = threading.Timer(minutes * 60.0, self.unload, args=(generation,))
        timer.daemon = True
        timer.start()
        self._timer = timer

    def ensure_loaded(self, announce_loading: bool = True) -> tuple[Reader, English, Tracker]:
        with self._lock:
            self._cancel_timer_locked()
            target_model = self.model_id
            need_reader = (
                self.reader is None
                or getattr(self.reader, "model_id", target_model) != target_model
            )
            need_english = self.english is None
            need_tracker = self.tracker is None
            if not (need_reader or need_english or need_tracker):
                return self.reader, self.english, self.tracker
        if announce_loading:
            emit("loading")
        def _build_reader():
            try:
                return Reader(model_id=target_model)
            except TypeError:
                return Reader()

        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="warmup") as pool:
            f_reader = pool.submit(_build_reader) if need_reader else None
            f_english = pool.submit(English) if need_english else None
            f_tracker = pool.submit(Tracker) if need_tracker else None
            new_reader = f_reader.result() if f_reader else None
            new_english = f_english.result() if f_english else None
            new_tracker = f_tracker.result() if f_tracker else None
        with self._lock:
            if new_reader is not None:
                self.reader = new_reader
            if new_english is not None:
                self.english = new_english
            if new_tracker is not None:
                self.tracker = new_tracker
            active_id = self.model_id
            result = (self.reader, self.english, self.tracker)
        emit(
            "ready",
            replay=REPLAY.is_file(),
            loaded=True,
            modelId=active_id,
            modelName=model_display_name(active_id),
        )
        return result

    def set_model(self, model_id: str) -> None:
        target = normalize_model_id(model_id)
        with self._lock:
            if self._active:
                raise RuntimeError("Stop dictation before switching models.")
            prev = self.model_id
            self.model_id = target
            # Keep SmolLM2-360M & MediaPipe warm; only reload visual if visual family changed.
            same_visual = {prev, target} <= {"sw3-pro", "sw3-flash"}
            if not same_visual:
                self.reader = None
            elif self.reader is not None:
                self.reader.model_id = target
            self.whisper_asr = None
            self.av_fusion = None
        gc.collect()
        self.ensure_loaded(announce_loading=True)
        emit("models", activeModel=target, models=list_model_catalog(active_model=target))

    def begin_session(self, unload_minutes: int | None = None):
        with self._lock:
            self._active = True
            self._cancel_timer_locked()
            self._generation += 1
            if unload_minutes is not None:
                self.unload_minutes = int(unload_minutes)

    def end_session(self):
        unload_now = None
        with self._lock:
            self._active = False
            generation = self._generation
            minutes = self.unload_minutes
            if minutes == 0:
                unload_now = generation
            elif minutes > 0:
                self._schedule_locked(minutes, generation)
        if unload_now is not None:
            self.unload(expected_gen=unload_now)

    def configure(self, unload_minutes: int, camera_index: int | None = None):
        unload_now = None
        with self._lock:
            self.unload_minutes = int(unload_minutes)
            if not self._active:
                if (
                    camera_index is not None
                    and self.camera.index is not None
                    and self.camera.index != int(camera_index)
                ):
                    self.camera.close()
                self._generation += 1
                generation = self._generation
                loaded = any(
                    (
                        self.reader is not None,
                        self.english is not None,
                        self.tracker is not None,
                        self.camera.index is not None,
                    )
                )
                self._cancel_timer_locked()
                if loaded:
                    if self.unload_minutes == 0:
                        unload_now = generation
                    elif self.unload_minutes > 0:
                        self._schedule_locked(self.unload_minutes, generation)
        if unload_now is not None:
            self.unload(expected_gen=unload_now)

    def ensure_whisper_asr(self) -> FaintWhisperASR:
        with self._lock:
            target_model = self.model_id
            if (
                self.whisper_asr is not None
                and getattr(self.whisper_asr, "model_id", target_model) == target_model
            ):
                return self.whisper_asr
        try:
            asr = FaintWhisperASR(model_id=target_model)
        except TypeError:
            asr = FaintWhisperASR()
        try:
            asr.model_id = target_model
        except AttributeError:
            pass
        with self._lock:
            if self.model_id == target_model:
                self.whisper_asr = asr
            return asr

    def ensure_av_fusion(self) -> AVFusionSession:
        with self._lock:
            if self.av_fusion is not None:
                return self.av_fusion
        fusion = AVFusionSession()
        with self._lock:
            if self.av_fusion is None:
                self.av_fusion = fusion
            return self.av_fusion

    def unload(self, expected_gen: int | None = None):
        had_any = False
        with self._lock:
            if self._active:
                return
            if expected_gen is not None and expected_gen != self._generation:
                return
            self._cancel_timer_locked()
            had_any = any(
                (
                    self.reader is not None,
                    self.english is not None,
                    self.tracker is not None,
                    self.whisper_asr is not None,
                    self.av_fusion is not None,
                    self.camera.index is not None,
                )
            )
            self.camera.close()
            if self.tracker is not None:
                self.tracker.close()
                self.tracker = None
            self.reader = None
            self.english = None
            self.whisper_asr = None
            self.av_fusion = None
        if had_any:
            gc.collect()
            emit("unloaded")

    def shutdown(self):
        with self._lock:
            self._cancel_timer_locked()
            self.camera.close()
            if self.tracker is not None:
                self.tracker.close()
                self.tracker = None
            self.reader = None
            self.english = None
            self.whisper_asr = None
            self.av_fusion = None


class Session:
    def __init__(self, pool: RuntimePool, request):
        self.pool = pool
        self.session_id = _next_session_id()
        self.terms = Terms(request.get("vocabulary", []))
        self.text = Paragraph(local_profile(False), self.terms)
        self.can_learn = False
        self.stop = threading.Event()
        self.cancel_event = threading.Event()
        self.request = request
        self.thread = threading.Thread(target=self.run, name="capture")
        self.next_frame = 0
        self.writer = Writer(session_id=self.session_id) if request["mode"] == "live" else None

    def preview(self, frame, mouth, active, fps):
        now = perf_counter()
        if now < self.next_frame:
            return
        if not self.next_frame:
            emit("tracking")
        self.next_frame = now + 0.035
        height, width = frame.shape[:2]
        target = frame if width <= 768 else cv2.resize(frame, (768, round(768 * height / width)))
        ok, jpg = cv2.imencode(".jpg", target, [cv2.IMWRITE_JPEG_QUALITY, 72])
        if ok:
            center = [mouth.center[0] / width, mouth.center[1] / height] if mouth else None
            emit(
                "preview",
                jpg=base64.b64encode(jpg).decode("ascii"),
                center=center,
                active=active,
                fps=round(fps),
            )

    def caption(self, event):
        if self.cancel_event.is_set() or (
            getattr(event, "session_id", self.session_id) != self.session_id
        ):
            return
        text = self.text.revise(event)
        if event.final and self.pool.english is not None:
            self.pool.english.set_context(self.text.context())
        payload = {
            "text": text,
            "final": event.final,
            "ms": round(event.elapsed * 1000),
        }
        if self.request.get("mode") == "test":
            payload["branch"] = getattr(event.prediction, "branch", "ctc")
        emit("caption", **payload)
        if self.writer and self.writer.queue(text, session_id=self.session_id):
            self.writes.submit(self.writer.flush)

    def run(self):
        req = self.request
        self.pool.begin_session(req.get("unloadMinutes"))
        policy = str(req.get("policy", DEFAULT_POLICY))
        if policy not in VALID_POLICIES:
            policy = DEFAULT_POLICY
        video_mode = req["mode"] == "video"
        faint_enabled = bool(req.get("faintWhisper", True)) and not video_mode
        try:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="caret") as self.writes:
                if self.writer:
                    self.writes.submit(self.writer.bind, req["hwnd"])
                try:
                    reader, english, tracker = self.pool.ensure_loaded(announce_loading=True)
                    whisper_asr = (
                        self.pool.ensure_whisper_asr()
                        if (faint_enabled and req["mode"] not in {"replay", "video"})
                        else None
                    )
                    av_fusion = (
                        self.pool.ensure_av_fusion()
                        if (faint_enabled and req["mode"] not in {"replay", "video"})
                        else None
                    )
                    english.set_terms(self.terms)
                    english.set_context("")
                    video_source = self._video_source(req) if video_mode else None
                    if not self.stop.is_set() and not self.cancel_event.is_set():
                        listen(
                            reader,
                            english,
                            self.caption,
                            self.stop,
                            camera=req["camera"],
                            video=REPLAY if req["mode"] == "replay" else None,
                            frame_source=video_source,
                            preview=self.preview,
                            whisper=lambda: False,
                            tracker=tracker,
                            camera_pool=self.pool.camera,
                            keep_camera=self.pool.unload_minutes != 0,
                            faint_whisper=faint_enabled,
                            microphone=str(req.get("microphone", "") or ""),
                            cancel=self.cancel_event,
                            session_id=self.session_id,
                            policy=policy,
                            on_status=lambda message: emit("warning", message=message),
                            whisper_asr=whisper_asr,
                            av_fusion=av_fusion,
                        )
                finally:
                    if self.writer:
                        self.writes.submit(self.writer.close).result()
            self.can_learn = (
                not self.cancel_event.is_set()
                and req["mode"] == "test"
                and len(self.text.raw) == 1
            )
        except Exception as exc:  # noqa: BLE001 - report camera/decoder errors across IPC
            emit("error", message=str(exc))
        finally:
            self.pool.end_session()
            emit("done", text=self.text.committed, canLearn=self.can_learn)

    def _video_source(self, req):
        kind = str(req.get("kind") or "file")
        if kind == "monitor":
            return monitor_frames(str(req.get("monitorId") or ""), self.stop)
        if kind == "window":
            try:
                window_id = int(req.get("windowId") or 0)
            except (TypeError, ValueError):
                window_id = 0
            if window_id <= 0:
                raise ValueError("Choose a window to capture.")
            return window_frames(window_id, self.stop)
        raw_path = str(req.get("videoPath") or "").strip()
        if not raw_path:
            raise ValueError("Choose a video file first.")
        path = Path(raw_path)
        if not path.is_file():
            raise ValueError("That video file no longer exists.")
        try:
            start_time = float(req.get("startTime") or 0.0)
        except (TypeError, ValueError):
            start_time = 0.0
        return video_frames(path, self.stop, max(0.0, start_time))

    def correct(self, text):
        if not self.can_learn:
            return
        try:
            if correct_test(self.request["mode"], False, self.text, text):
                self.can_learn = False
                emit("learned")
            else:
                emit("error", message="Keep at least two matching words close to the correction.")
        except OSError:
            emit("error", message="Couldn't save the local correction.")


def _install_models(
    pool: RuntimePool,
    model_id: str | None = None,
    *,
    context: str = "onboarding",
):
    target_id = normalize_model_id(model_id or pool.model_id)
    last_emit = 0.0
    last_name = ""
    start_time = perf_counter()
    baseline_done: int | None = None
    ema_speed = 0.0
    prev_done = 0
    prev_time = start_time

    def emit_progress(name: str, done: int, total: int, pct: int, speed: int, eta: int | None):
        payload: dict = {
            "stage": "models",
            "modelId": target_id,
            "modelName": model_display_name(target_id),
            "file": name,
            "done": done,
            "total": total,
            "pct": pct,
            "speedBps": speed,
        }
        if eta is not None:
            payload["etaSec"] = eta
        emit("download" if context == "onboarding" else "model_download", **payload)

    def progress(name: str, done: int, total: int):
        nonlocal last_emit, last_name, baseline_done, ema_speed, prev_done, prev_time
        now = perf_counter()
        if baseline_done is None:
            baseline_done = done
            prev_done = done
            prev_time = now
        dt = now - prev_time
        if dt >= 0.15 and done > prev_done:
            inst = (done - prev_done) / dt
            ema_speed = inst if ema_speed <= 0 else (0.35 * inst + 0.65 * ema_speed)
            prev_done = done
            prev_time = now
        pct = min(100, int(done * 100 / max(total, 1)))
        if now - last_emit >= 0.12 or name != last_name or done >= total:
            last_emit = now
            last_name = name
            remaining = max(0, total - done)
            eta = int(remaining / ema_speed) if ema_speed > 50_000 and remaining > 0 else None
            emit_progress(name, done, total, pct, int(ema_speed), eta)

    try:
        need = missing_bytes(model_id=target_id)
        emit_progress("Connecting to HuggingFace…", 0, need, 0, 0, None)
        ensure_all_models(on_progress=progress, model_id=target_id)
        if context == "sidebar":
            emit("model_download_done", modelId=target_id)
        pool.set_model(target_id)
    except Exception as exc:  # noqa: BLE001 - report download errors cleanly to UI
        if context == "onboarding":
            emit("onboarding_error", message=str(exc))
        else:
            emit("model_download_error", modelId=target_id, message=str(exc))
            emit("models", activeModel=pool.model_id, models=list_model_catalog(active_model=pool.model_id))


def main():
    if sys.platform == "win32":
        import comtypes.client

        comtypes.client.GetModule("UIAutomationCore.dll")
    cv2.setNumThreads(1)
    requested_model = normalize_model_id(os.environ.get("SILENT_WHISPER_MODEL"))
    boot_model = requested_model
    if not models_ready(model_id=requested_model):
        fallback = first_installed_model()
        if fallback is not None:
            boot_model = fallback
    pool = RuntimePool(model_id=boot_model)
    installer: threading.Thread | None = None
    emit("devices", **list_devices())
    emit("models", activeModel=pool.model_id, models=list_model_catalog(active_model=pool.model_id))
    if models_ready(model_id=pool.model_id):
        pool.ensure_loaded(announce_loading=False)
    else:
        emit(
            "onboarding",
            missingBytes=missing_bytes(model_id=DEFAULT_MODEL_ID),
            repo=HF_REPO,
            defaultModel=DEFAULT_MODEL_ID,
            models=list_model_catalog(active_model=DEFAULT_MODEL_ID),
        )
    current = None
    try:
        for line in sys.stdin:
            request = json.loads(line)
            action = request.get("action")
            if action == "install_models":
                if installer is None or not installer.is_alive():
                    mid = normalize_model_id(request.get("modelId") or pool.model_id)
                    ctx = str(request.get("context") or "onboarding")
                    installer = threading.Thread(
                        target=_install_models,
                        args=(pool, mid),
                        kwargs={"context": ctx},
                        daemon=True,
                    )
                    installer.start()
            elif action == "select_model":
                active_session = current is not None and current.thread.is_alive()
                mid = str(request.get("modelId") or "")
                if mid not in MODEL_CATALOG:
                    emit("error", message=f"Unknown model: {mid}")
                elif active_session:
                    emit("error", message="Stop dictation before switching models.")
                elif installer is not None and installer.is_alive():
                    emit("error", message="Wait for the current model download to finish.")
                elif models_ready(model_id=mid):
                    try:
                        pool.set_model(mid)
                    except Exception as exc:  # noqa: BLE001
                        emit("error", message=str(exc))
                else:
                    installer = threading.Thread(
                        target=_install_models,
                        args=(pool, mid),
                        kwargs={"context": "sidebar"},
                        daemon=True,
                    )
                    installer.start()
            elif action == "delete_model":
                active_session = current is not None and current.thread.is_alive()
                mid = str(request.get("modelId") or "")
                if active_session:
                    emit("error", message="Stop dictation before deleting models.")
                elif installer is not None and installer.is_alive():
                    emit("error", message="Wait for the current model download to finish.")
                else:
                    try:
                        res = delete_model_bundle(mid, active_model=pool.model_id)
                        emit(
                            "models",
                            activeModel=pool.model_id,
                            models=res["models"],
                        )
                        emit(
                            "model_deleted",
                            modelId=mid,
                            freedBytes=res["freedBytes"],
                        )
                    except Exception as exc:  # noqa: BLE001
                        emit("error", message=str(exc))
            elif action == "list_models":
                emit(
                    "models",
                    activeModel=pool.model_id,
                    models=list_model_catalog(active_model=pool.model_id),
                )
            elif action == "list_devices":
                active_session = current is not None and current.thread.is_alive()
                emit("devices", **list_devices(refresh=not active_session))
            elif action == "list_capture_sources":
                try:
                    emit("capture_sources", **list_sources())
                except Exception as exc:  # noqa: BLE001 - report source listing errors
                    emit("error", message=f"Could not list screens and windows: {exc}")
            elif action == "stop":
                if current:
                    current.stop.set()
            elif action == "cancel":
                if current:
                    current.cancel_event.set()
                    current.stop.set()
            elif action == "correct" and current:
                current.correct(request["text"])
            elif action == "configure":
                pool.configure(request.get("unloadMinutes", 5), request.get("camera"))
            elif action == "start" and request["mode"] in {"test", "live", "replay", "video"}:
                if current:
                    current.stop.set()
                    current.thread.join()
                current = Session(pool, request)
                current.thread.start()
    finally:
        if current:
            current.stop.set()
            current.thread.join()
        pool.shutdown()


if __name__ == "__main__":
    main()
