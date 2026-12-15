"""Small mirrored monitor. The recognition pipeline uses unmirrored frames."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .vision import Mouth


@dataclass
class Preview:
    image: Image.Image
    state: str
    hint: str
    fps: float


def render(frame: np.ndarray, mouth: Mouth | None, active: bool, fps: float) -> Preview:
    height, width = frame.shape[:2]
    scale = 640 / width
    rgb = cv2.cvtColor(cv2.resize(frame, (640, round(height * scale))), cv2.COLOR_BGR2RGB)
    rgb = cv2.flip(rgb, 1)
    state = "Reading" if active else "Ready"
    hint = "Mouth a phrase, then pause to finish."
    if mouth is None:
        state, hint = "Finding face", "Face the camera and keep your mouth visible."
    else:
        cx = int(640 - mouth.center[0] * scale)
        cy = int(mouth.center[1] * scale)
        radius = int(mouth.eye_distance * scale * 0.77)
        for dx in (-1, 1):
            for dy in (-1, 1):
                x, y = cx + dx * radius, cy + dy * round(radius * 0.55)
                color = (96, 252, 182) if active else (255, 255, 255)
                cv2.line(rgb, (x, y), (x - dx * 8, y), color, 2, cv2.LINE_AA)
                cv2.line(rgb, (x, y), (x, y - dy * 8), color, 2, cv2.LINE_AA)
        if mouth.jaw_points is not None and len(mouth.jaw_points) >= 3:
            jaw_color = (96, 252, 182) if active else (210, 225, 240)
            pts = np.round(
                np.column_stack([640 - mouth.jaw_points[:, 0] * scale, mouth.jaw_points[:, 1] * scale])
            ).astype(np.int32)
            cv2.polylines(rgb, [pts], False, jaw_color, 1, cv2.LINE_AA)
        if mouth.eye_distance < 50:
            hint = "Move a little closer for a clearer view of your lips."
        elif mouth.image.mean() < 48 or mouth.image.mean() > 205:
            hint = "Try softer light on your face, away from glare."
        elif 0 < fps < 21:
            hint = "Low frame rate. Improve lighting or reduce CPU load."
    return Preview(Image.fromarray(rgb), state, hint, fps)
