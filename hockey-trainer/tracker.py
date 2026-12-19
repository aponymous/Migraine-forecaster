"""Colour-based ball tracker.

Finds a brightly coloured ball in a camera frame by thresholding in HSV space,
then picks the roundest, largest blob. Once the ball is found, the next search
is limited to a window around where it is expected to be, which keeps the
per-frame cost low enough for a Raspberry Pi.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class BallColor:
    """Target colour as an HSV centre plus tolerances (OpenCV ranges: H 0-179)."""

    h: int = 10  # orange
    s: int = 200
    v: int = 200
    h_tol: int = 10
    s_tol: int = 80
    v_tol: int = 90

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> "BallColor":
        return cls(**json.loads(path.read_text()))

    @classmethod
    def from_patch(cls, hsv_patch: np.ndarray) -> "BallColor":
        """Build a colour from a small HSV patch sampled on the ball."""
        pixels = hsv_patch.reshape(-1, 3).astype(np.float64)
        # Hue is circular, so average it as an angle (red sits at both 0 and 179).
        angles = pixels[:, 0] * (2 * np.pi / 180.0)
        mean_angle = np.arctan2(np.sin(angles).mean(), np.cos(angles).mean())
        h = int(round((mean_angle % (2 * np.pi)) * (180.0 / (2 * np.pi)))) % 180
        s = int(np.median(pixels[:, 1]))
        v = int(np.median(pixels[:, 2]))
        return cls(h=h, s=s, v=v)

    def mask(self, hsv: np.ndarray) -> np.ndarray:
        s_lo, s_hi = max(self.s - self.s_tol, 40), min(self.s + self.s_tol, 255)
        v_lo, v_hi = max(self.v - self.v_tol, 40), min(self.v + self.v_tol, 255)
        h_lo, h_hi = self.h - self.h_tol, self.h + self.h_tol
        if h_lo >= 0 and h_hi <= 179:
            return cv2.inRange(hsv, (h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi))
        # Hue range wraps around the red end of the scale: combine two bands.
        low_band = cv2.inRange(hsv, (0, s_lo, v_lo), (h_hi % 180, s_hi, v_hi))
        high_band = cv2.inRange(hsv, (h_lo % 180, s_lo, v_lo), (179, s_hi, v_hi))
        return cv2.bitwise_or(low_band, high_band)


@dataclass
class Detection:
    x: float  # centre, in full-frame pixels
    y: float
    radius: float
    vx: float = 0.0  # velocity, pixels per second
    vy: float = 0.0

    @property
    def speed(self) -> float:
        return float(np.hypot(self.vx, self.vy))


class BallTracker:
    def __init__(
        self,
        color: BallColor,
        min_radius: float = 3.0,
        min_circularity: float = 0.55,
        search_scale: float = 6.0,
        max_missed: int = 5,
    ):
        self.color = color
        self.min_radius = min_radius
        self.min_circularity = min_circularity
        self.search_scale = search_scale  # search window half-size, in ball radii
        self.max_missed = max_missed  # frames to keep predicting before a full search
        self.last: Detection | None = None
        self.last_t: float | None = None
        self.missed = 0
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def reset(self) -> None:
        self.last = None
        self.last_t = None
        self.missed = 0

    def update(self, frame: np.ndarray, t: float) -> Detection | None:
        """Locate the ball in a BGR frame captured at time t (seconds)."""
        found = None
        if self.last is not None and self.missed <= self.max_missed:
            found = self._find(frame, self._search_window(frame, t))
        if found is None:
            found = self._find(frame, None)

        if found is None:
            self.missed += 1
            return None

        x, y, radius = found
        det = Detection(x, y, radius)
        if self.last is not None and self.last_t is not None and t > self.last_t:
            dt = t - self.last_t
            # Light smoothing: raw frame-to-frame velocity is noisy.
            det.vx = 0.5 * self.last.vx + 0.5 * (x - self.last.x) / dt
            det.vy = 0.5 * self.last.vy + 0.5 * (y - self.last.y) / dt
        self.last, self.last_t, self.missed = det, t, 0
        return det

    def _search_window(self, frame: np.ndarray, t: float) -> tuple[int, int, int, int]:
        last = self.last
        dt = max(t - self.last_t, 0.0)
        cx, cy = last.x + last.vx * dt, last.y + last.vy * dt
        # Widen the window with speed and with each missed frame.
        half = self.search_scale * last.radius + last.speed * dt + 20 * self.missed
        h, w = frame.shape[:2]
        x0, y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
        x1, y1 = int(min(cx + half, w)), int(min(cy + half, h))
        return x0, y0, x1, y1

    def _find(self, frame, window) -> tuple[float, float, float] | None:
        x0, y0 = 0, 0
        if window is not None:
            x0, y0, x1, y1 = window
            if x1 - x0 < 4 or y1 - y0 < 4:
                return None
            frame = frame[y0:y1, x0:x1]

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = self.color.mask(hsv)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best, best_score = None, 0.0
        for contour in contours:
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            if radius < self.min_radius:
                continue
            # How much of its enclosing circle the blob fills: 1.0 is a perfect disc.
            circularity = cv2.contourArea(contour) / (np.pi * radius * radius)
            if circularity < self.min_circularity:
                continue
            score = circularity * radius
            if score > best_score:
                best, best_score = (cx + x0, cy + y0, radius), score
        return best
