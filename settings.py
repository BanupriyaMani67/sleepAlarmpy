"""
settings.py
-----------
Typed settings container with load / save to SQLite via database.py.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any
import database as db


@dataclass
class AppSettings:
    # Detection
    ear_threshold:    float = 0.25
    sleep_threshold:  float = 3.0
    drowsy_threshold: float = 1.5
    sensitivity:      int   = 3      # 1-5 (maps to threshold multiplier)

    # Alarm
    alarm_sound:  str   = "beep"
    alarm_volume: float = 0.75
    escalation:   bool  = True

    # Camera
    camera_index: int = 0

    # UI
    theme:         str  = "dark"
    notifications: bool = True

    # Derived: sensitivity → threshold mapping
    # Thresholds tuned for OpenCV cascade detector (0=closed, 0.35=open)
    _SENS_MAP = {1: 0.14, 2: 0.12, 3: 0.10, 4: 0.08, 5: 0.06}

    def effective_ear_threshold(self) -> float:
        """Returns EAR threshold adjusted by sensitivity level."""
        return self._SENS_MAP.get(self.sensitivity, self.ear_threshold)

    # ── Persistence ────────────────────────────────────────────────────────────
    def save(self) -> None:
        db.set_setting("ear_threshold",    str(self.ear_threshold))
        db.set_setting("sleep_threshold",  str(self.sleep_threshold))
        db.set_setting("drowsy_threshold", str(self.drowsy_threshold))
        db.set_setting("sensitivity",      str(self.sensitivity))
        db.set_setting("alarm_sound",      self.alarm_sound)
        db.set_setting("alarm_volume",     str(self.alarm_volume))
        db.set_setting("escalation",       "1" if self.escalation else "0")
        db.set_setting("camera_index",     str(self.camera_index))
        db.set_setting("theme",            self.theme)
        db.set_setting("notifications",    "1" if self.notifications else "0")

    @classmethod
    def load(cls) -> "AppSettings":
        raw = db.get_all_settings()
        return cls(
            ear_threshold    = float(raw.get("ear_threshold",    0.25)),
            sleep_threshold  = float(raw.get("sleep_threshold",  3.0)),
            drowsy_threshold = float(raw.get("drowsy_threshold", 1.5)),
            sensitivity      = int(raw.get("sensitivity",        3)),
            alarm_sound      = raw.get("alarm_sound",  "beep"),
            alarm_volume     = float(raw.get("alarm_volume",     0.75)),
            escalation       = raw.get("escalation",   "1") == "1",
            camera_index     = int(raw.get("camera_index",       0)),
            theme            = raw.get("theme",        "dark"),
            notifications    = raw.get("notifications","1") == "1",
        )
