"""
sleep_detector.py
-----------------
Real-time eye monitoring using OpenCV Haar cascades.
Tracks face position even when eyes are closed to avoid "absent" false state.
"""

import cv2
import time
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List

_CV2_DATA         = cv2.data.haarcascades
FACE_CASCADE_PATH = _CV2_DATA + "haarcascade_frontalface_default.xml"
EYE_CASCADE_PATH  = _CV2_DATA + "haarcascade_eye.xml"


@dataclass
class DetectionResult:
    face_detected: bool   = False
    ear:           float  = 0.0
    left_ear:      float  = 0.0
    right_ear:     float  = 0.0
    head_tilt:     float  = 0.0
    head_roll:     float  = 0.0
    eyes_closed:   bool   = False
    blink_count:   int    = 0
    state:         str    = "awake"
    sleep_duration:float  = 0.0
    frame:         Optional[np.ndarray] = field(default=None, repr=False)


_STATE_COLOR = {
    "awake":    (50,  220,  50),
    "drowsy":   (0,   170, 255),
    "sleeping": (0,    50, 220),
    "absent":   (160, 160, 160),
}


def draw_overlay(frame: np.ndarray, result: DetectionResult,
                 fps: float, ear_thresh: float) -> np.ndarray:
    h, w = frame.shape[:2]
    out   = frame.copy()
    color = _STATE_COLOR.get(result.state, (255, 255, 255))

    cv2.rectangle(out, (0, 0), (w, 52), (8, 8, 18), -1)
    cv2.addWeighted(out, 0.80, frame, 0.20, 0, out)
    cv2.putText(out, f"  {result.state.upper()}", (8, 38),
                cv2.FONT_HERSHEY_DUPLEX, 1.05, color, 2, cv2.LINE_AA)
    cv2.circle(out, (w - 22, 26), 11, color, -1)
    cv2.putText(out, f"FPS {fps:.0f}", (w - 120, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)
    cv2.putText(out, f"EAR {result.ear:.3f}", (w - 120, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)

    bar_x, bar_y, bar_w, bar_h = 10, 60, 160, 10
    cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    filled = int(bar_w * min(result.ear / 0.40, 1.0))
    bar_color = (50, 200, 50) if result.ear > ear_thresh else (0, 80, 220)
    cv2.rectangle(out, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h), bar_color, -1)
    cv2.putText(out, "EAR", (bar_x + bar_w + 6, bar_y + 9),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)

    cv2.rectangle(out, (0, h - 44), (w, h), (8, 8, 18), -1)
    if result.sleep_duration > 0:
        m, s = divmod(int(result.sleep_duration), 60)
        cv2.putText(out, f"Asleep  {m:02d}:{s:02d}", (10, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 100, 255), 2)

    if result.state == "sleeping":
        cv2.rectangle(out, (0, h // 2 - 28), (w, h // 2 + 28), (0, 0, 180), -1)
        cv2.putText(out, "  ALARM  -  WAKE UP!", (w // 2 - 160, h // 2 + 10),
                    cv2.FONT_HERSHEY_DUPLEX, 0.90, (255, 255, 255), 2)

    return out


class SleepDetector:
    """
    Uses face cascade to find face, eye cascade to detect open eyes.
    KEY FIX: remembers last known face position for up to 2 seconds —
    so closing eyes does NOT cause 'absent' state.
    """

    SMOOTH_WINDOW    = 3      # frames for EAR smoothing
    FACE_MEMORY_SEC  = 2.0    # seconds to remember face after it disappears

    def __init__(self):
        self._face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
        self._eye_cascade  = cv2.CascadeClassifier(EYE_CASCADE_PATH)

        if self._face_cascade.empty():
            raise RuntimeError(f"Cannot load: {FACE_CASCADE_PATH}")
        if self._eye_cascade.empty():
            raise RuntimeError(f"Cannot load: {EYE_CASCADE_PATH}")

        print("[SleepDetector] Cascades loaded OK")

        # Face memory — last known face rect and timestamp
        self._last_face: Optional[tuple] = None   # (x, y, w, h)
        self._last_face_time: float      = 0.0

        self._ear_buf: List[float]       = []
        self._blink_count   = 0
        self._eye_was_open  = True
        self._closed_since: Optional[float] = None
        self._state     = "awake"
        self._sleep_dur = 0.0

    def process(self, frame: np.ndarray,
                ear_thresh: float    = 0.10,
                drowsy_thresh: float = 1.5,
                sleep_thresh: float  = 3.0) -> DetectionResult:

        h, w  = frame.shape[:2]
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray  = cv2.equalizeHist(gray)
        annotated = frame.copy()
        now   = time.time()
        result = DetectionResult()

        # ── 1. Try to detect face ─────────────────────────────────────────────
        faces = self._face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(80, 80), flags=cv2.CASCADE_SCALE_IMAGE
        )

        if len(faces) > 0:
            # Found a face — update memory
            fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
            self._last_face      = (fx, fy, fw, fh)
            self._last_face_time = now
        elif self._last_face is not None:
            # No face detected — use remembered position if recent enough
            if now - self._last_face_time < self.FACE_MEMORY_SEC:
                fx, fy, fw, fh = self._last_face
            else:
                # Face gone too long — truly absent
                self._last_face    = None
                self._closed_since = None
                self._state        = "absent"
                result.state       = "absent"
                result.frame       = annotated
                # Clear EAR buffer
                self._ear_buf.clear()
                return result
        else:
            # Never seen a face
            result.state = "absent"
            result.frame = annotated
            return result

        # ── 2. Draw face box ──────────────────────────────────────────────────
        box_color = (0, 200, 80) if len(faces) > 0 else (100, 100, 100)
        cv2.rectangle(annotated, (fx, fy), (fx + fw, fy + fh), box_color, 2)

        # ── 3. Detect eyes inside top 65% of face ────────────────────────────
        roi_y2  = fy + int(fh * 0.65)
        roi_gray = gray[fy:roi_y2, fx:fx + fw]
        eyes = self._eye_cascade.detectMultiScale(
            roi_gray, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20)
        )
        num_eyes = min(len(eyes), 2)

        for (ex, ey, ew, eh) in eyes[:2]:
            cx = fx + ex + ew // 2
            cy = fy + ey + eh // 2
            cv2.circle(annotated, (cx, cy), ew // 2, (0, 220, 255), 2)

        # ── 4. Compute EAR substitute ─────────────────────────────────────────
        # 2 eyes → 0.35 (open), 1 eye → 0.17, 0 eyes → 0.0 (closed)
        raw_ear = (num_eyes / 2.0) * 0.35

        self._ear_buf.append(raw_ear)
        if len(self._ear_buf) > self.SMOOTH_WINDOW:
            self._ear_buf.pop(0)
        smooth = sum(self._ear_buf) / len(self._ear_buf)

        # Blink
        if raw_ear < ear_thresh and self._eye_was_open:
            self._eye_was_open = False
        elif raw_ear >= 0.15 and not self._eye_was_open:
            self._blink_count += 1
            self._eye_was_open = True

        # ── 5. Closed = smooth EAR below threshold ────────────────────────────
        closed = smooth < ear_thresh

        # ── 6. State machine ──────────────────────────────────────────────────
        if closed:
            if self._closed_since is None:
                self._closed_since = now
            elapsed = now - self._closed_since
            if elapsed >= sleep_thresh:
                self._state     = "sleeping"
                self._sleep_dur = elapsed
            elif elapsed >= drowsy_thresh:
                self._state     = "drowsy"
                self._sleep_dur = 0.0
            else:
                self._state     = "awake"
                self._sleep_dur = 0.0
        else:
            self._closed_since = None
            self._state        = "awake"
            self._sleep_dur    = 0.0

        result = DetectionResult(
            face_detected  = True,
            ear            = round(smooth, 4),
            left_ear       = round(smooth, 4),
            right_ear      = round(smooth, 4),
            head_tilt      = 0.0,
            head_roll      = 0.0,
            eyes_closed    = closed,
            blink_count    = self._blink_count,
            state          = self._state,
            sleep_duration = self._sleep_dur,
            frame          = annotated,
        )
        return result

    def reset(self):
        self._ear_buf.clear()
        self._last_face      = None
        self._last_face_time = 0.0
        self._closed_since   = None
        self._state          = "awake"
        self._sleep_dur      = 0.0
        self._blink_count    = 0
        self._eye_was_open   = True

    def close(self):
        pass
