"""Track one face and produce stabilized mouth crops without a frame lookahead."""

from dataclasses import dataclass

import cv2
import numpy as np

from .model import SIDE


@dataclass
class Mouth:
    image: np.ndarray
    shape: np.ndarray
    center: tuple[float, float]
    eye_distance: float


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
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        # Ratios are independent of the distance to the camera.
        gaps = [(13, 14), (61, 291), (0, 17), (82, 87), (312, 317)]
        shape = np.array([np.linalg.norm(points[i] - points[j]) / distance for i, j in gaps])
        return Mouth(gray, shape, tuple(center), float(distance))
