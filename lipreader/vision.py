"""Track one face (lips + jaw) and produce stabilized mouth/jaw crops without lookahead."""

from dataclasses import dataclass

import cv2
import numpy as np

from .model import SIDE

# MediaPipe FaceMesh indices for lips (5 gaps) and lower jaw kinematics (4 gaps):
#   Lips: inner vertical (13,14), width (61,291), outer vertical (0,17), left/right aperture
#   Jaw:  nose-to-chin drop (2,152), jaw hinge width (172,397), lower-lip-to-chin (17,152),
#         nasion-to-chin bridge (168,152) — catches mandibular motion before/larger than lips.
LIP_GAPS = ((13, 14), (61, 291), (0, 17), (82, 87), (312, 317))
JAW_GAPS = ((2, 152), (172, 397), (17, 152), (168, 152))
JAW_CONTOUR = (172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397)
OUTER_LIP_CONTOUR = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
INNER_LIP_CONTOUR = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95)


@dataclass
class Mouth:
    image: np.ndarray
    shape: np.ndarray
    center: tuple[float, float]
    eye_distance: float
    jaw: np.ndarray | None = None
    jaw_points: np.ndarray | None = None
    outer_lip_points: np.ndarray | None = None
    inner_lip_points: np.ndarray | None = None


def normalize_lighting(gray: np.ndarray) -> np.ndarray:
    """Gentle adaptive CLAHE when outdoor glare or low light washes out mouth/jaw contrast."""
    mean = float(gray.mean())
    std = float(gray.std())
    if std < 24.0 or mean < 56.0 or mean > 205.0:
        clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(4, 4))
        enhanced = clahe.apply(gray)
        # Blend 60% enhanced + 40% original to preserve Auto-AVSR intensity statistics
        return cv2.addWeighted(enhanced, 0.6, gray, 0.4, 0)
    return gray


class Tracker:
    def __init__(self):
        import mediapipe as mp

        self.mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, min_detection_confidence=0.5, min_tracking_confidence=0.5
        )
        self.eye_vector = None
        self.offset = None

    def reset(self):
        self.eye_vector = None
        self.offset = None

    def close(self):
        self.mesh.close()

    def track(self, frame: np.ndarray) -> Mouth | None:
        points = self.landmarks(frame)
        return self.crop(frame, points) if points is not None else None

    def landmarks(self, frame: np.ndarray) -> np.ndarray | None:
        height, width = frame.shape[:2]
        small = frame
        if width > 640:
            small = cv2.resize(frame, (640, round(height * 640 / width)))
        faces = self.mesh.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).multi_face_landmarks
        if not faces:
            self.eye_vector = self.offset = None
            return None
        return np.array([(p.x * width, p.y * height) for p in faces[0].landmark])

    def crop(self, frame: np.ndarray, points: np.ndarray) -> Mouth | None:
        left, right = points[[33, 133]].mean(axis=0), points[[362, 263]].mean(axis=0)
        eyes = right - left
        distance = np.linalg.norm(eyes)
        if distance < 12:
            return None
        nose = points[2]
        mouth = points[[61, 291, 13, 14]].mean(axis=0)
        offset = mouth - nose
        # Follow head translation immediately. Dampen roll, zoom and jaw jitter.
        if self.eye_vector is None or np.linalg.norm(eyes - self.eye_vector) > distance * 0.3:
            self.eye_vector, self.offset = eyes, offset
        else:
            self.eye_vector = 0.75 * self.eye_vector + 0.25 * eyes
            self.offset = 0.75 * self.offset + 0.25 * offset
        center = nose + self.offset
        x, y = self.eye_vector
        # The Auto-AVSR mean face has about 54 pixels between the eyes.
        rotation = np.array([[x, y], [-y, x]]) * (54.3 / (x * x + y * y))
        # Leave a little more context above the lips. Validated on calibration clips.
        transform = np.column_stack((rotation, [SIDE / 2, SIDE / 2 + 4] - rotation @ center))
        patch = cv2.warpAffine(frame, transform, (SIDE, SIDE))
        gray = normalize_lighting(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY))
        # Ratios are independent of the distance to the camera.
        shape = np.array(
            [np.linalg.norm(points[i] - points[j]) / distance for i, j in LIP_GAPS],
            dtype=np.float32,
        )
        jaw = np.array(
            [np.linalg.norm(points[i] - points[j]) / distance for i, j in JAW_GAPS],
            dtype=np.float32,
        )
        jaw_pts = points[list(JAW_CONTOUR)].astype(np.float32)
        outer_lip_pts = points[list(OUTER_LIP_CONTOUR)].astype(np.float32)
        inner_lip_pts = points[list(INNER_LIP_CONTOUR)].astype(np.float32)
        return Mouth(
            gray,
            shape,
            tuple(center),
            float(distance),
            jaw=jaw,
            jaw_points=jaw_pts,
            outer_lip_points=outer_lip_pts,
            inner_lip_points=inner_lip_pts,
        )
