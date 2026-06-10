"""
gui.py
------
Complete CustomTkinter GUI for AI Smart Sleep Alarm.
Tabs: Dashboard | Analytics | Settings | Reports
"""

import os
import io
import time
import threading
import queue
import datetime
import tkinter as tk
from tkinter import messagebox, filedialog
from typing import Optional, List
from collections import deque

import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image, ImageTk, ImageDraw, ImageFont

import database as db
import analytics
from settings import AppSettings
from sleep_detector import SleepDetector, DetectionResult, draw_overlay
from alarm import AlarmSystem

# ── Constants ─────────────────────────────────────────────────────────────────
APP_NAME    = "AI Smart Sleep Alarm"
APP_VERSION = "1.0.0"
ICON_PATH   = os.path.join(os.path.dirname(__file__), "assets", "icons")

STATE_COLORS = {
    "awake":    "#4CAF50",
    "drowsy":   "#FF9800",
    "sleeping": "#F44336",
    "absent":   "#9E9E9E",
}
STATE_ICONS = {
    "awake":    "👁️",
    "drowsy":   "😪",
    "sleeping": "😴",
    "absent":   "❓",
}

DARK_THEME = {
    "bg":         "#0D1117",
    "surface":    "#161B22",
    "card":       "#1C2128",
    "border":     "#30363D",
    "accent":     "#4FC3F7",
    "accent2":    "#7C4DFF",
    "text":       "#E6EDF3",
    "subtext":    "#8B949E",
    "awake":      "#3FB950",
    "drowsy":     "#F0883E",
    "sleeping":   "#F85149",
}

LIGHT_THEME = {
    "bg":       "#F0F2F5",
    "surface":  "#FFFFFF",
    "card":     "#F8F9FA",
    "border":   "#DEE2E6",
    "accent":   "#0078D4",
    "accent2":  "#7C4DFF",
    "text":     "#212529",
    "subtext":  "#6C757D",
    "awake":    "#198754",
    "drowsy":   "#FD7E14",
    "sleeping": "#DC3545",
}


# ── Utility ───────────────────────────────────────────────────────────────────
def _pil_to_ctk(img: Image.Image, size: tuple) -> ctk.CTkImage:
    return ctk.CTkImage(light_image=img, dark_image=img, size=size)


def _cv2_to_pil(frame: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def _stat_card(parent, label: str, value: str, color: str, theme: dict) -> ctk.CTkFrame:
    card = ctk.CTkFrame(parent, fg_color=theme["card"],
                        corner_radius=12, border_width=1,
                        border_color=theme["border"])
    ctk.CTkLabel(card, text=value, font=("Segoe UI", 24, "bold"),
                 text_color=color).pack(pady=(14, 2))
    ctk.CTkLabel(card, text=label, font=("Segoe UI", 11),
                 text_color=theme["subtext"]).pack(pady=(0, 12))
    return card


# ── Camera thread ─────────────────────────────────────────────────────────────
class CameraThread(threading.Thread):
    """
    Runs in background: grabs frames, runs detection, puts results
    in a queue for the GUI to consume.
    """
    def __init__(self, settings: AppSettings, result_queue: queue.Queue):
        super().__init__(daemon=True)
        self.settings = settings
        self.q        = result_queue
        self._running = False
        self.cap: Optional[cv2.VideoCapture] = None
        self.detector: Optional[SleepDetector] = None
        self._fps_times: deque = deque(maxlen=30)

    def start_camera(self):
        self._running = True
        self.start()

    def stop_camera(self):
        self._running = False

    def run(self):
        import traceback
        try:
            self._run_inner()
        except Exception:
            err = traceback.format_exc()
            print("=" * 60)
            print("CAMERA THREAD CRASHED:")
            print(err)
            print("=" * 60)
            with open("camera_error.txt", "w") as f:
                f.write(err)

    def _run_inner(self):
        import traceback
        # Try camera indices until one opens
        self.cap = None
        for idx in [self.settings.camera_index, 0, 1, 2]:
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                self.cap = cap
                print(f"[Camera] Opened camera index {idx}")
                break
            cap.release()

        if self.cap is None or not self.cap.isOpened():
            with open("camera_error.txt", "w") as f:
                f.write("Could not open any camera.")
            print("[Camera] ERROR: No camera found")
            return

        try:
            self.detector = SleepDetector()
            print("[Camera] SleepDetector loaded OK")
        except Exception:
            err = traceback.format_exc()
            print("[Camera] SleepDetector FAILED:")
            print(err)
            with open("camera_error.txt", "w") as f:
                f.write(err)
            self.cap.release()
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        while self._running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame = cv2.flip(frame, 1)

            t = time.time()
            result = self.detector.process(
                frame,
                ear_thresh     = 0.10,   # fixed for OpenCV cascade detector
                drowsy_thresh  = self.settings.drowsy_threshold,
                sleep_thresh   = self.settings.sleep_threshold,
            )

            self._fps_times.append(t)
            fps = len(self._fps_times) / (
                (self._fps_times[-1] - self._fps_times[0]) + 1e-9
            ) if len(self._fps_times) > 1 else 0

            # Draw overlay on frame
            display = draw_overlay(
                result.frame if result.frame is not None else frame,
                result, fps,
                self.settings.effective_ear_threshold()
            )
            result.frame = display

            if not self.q.full():
                self.q.put_nowait(result)

        if self.cap:
            self.cap.release()
        if self.detector:
            self.detector.close()

    def capture_screenshot(self) -> str:
        """Save current frame to screenshots/; return path."""
        if self.q.empty():
            return ""
        result: DetectionResult = list(self.q.queue)[-1]
        if result.frame is None:
            return ""
        ss_dir = os.path.join(os.path.dirname(__file__), "screenshots")
        os.makedirs(ss_dir, exist_ok=True)
        fname = os.path.join(ss_dir,
            f"capture_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
        cv2.imwrite(fname, cv2.cvtColor(
            np.array(_cv2_to_pil(result.frame)), cv2.COLOR_RGB2BGR))
        return fname


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APPLICATION WINDOW
# ══════════════════════════════════════════════════════════════════════════════
class SleepAlarmApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        db.init_db()
        self.settings   = AppSettings.load()
        self.alarm      = AlarmSystem()
        self.theme      = DARK_THEME if self.settings.theme == "dark" else LIGHT_THEME

        ctk.set_appearance_mode(self.settings.theme)
        ctk.set_default_color_theme("blue")

        self.title(f"{APP_NAME}  v{APP_VERSION}")
        self.geometry("1280x780")
        self.minsize(1000, 660)
        self.configure(fg_color=self.theme["bg"])

        # State
        self._monitoring   = False
        self._session_id: Optional[int] = None
        self._session_start: Optional[float] = None
        self._sleep_events  = 0
        self._drowsy_events = 0
        self._alarm_count   = 0
        self._last_state    = "awake"
        self._event_id: Optional[int] = None
        self._event_start: Optional[float] = None
        self._ear_history: deque = deque(maxlen=200)
        self._quality_score = 100.0

        self._cam_thread: Optional[CameraThread] = None
        self._result_queue: queue.Queue = queue.Queue(maxsize=4)

        self._build_ui()
        self._clock_tick()
        self._poll_camera()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.bind("<FocusIn>",  lambda e: None)   # keep running on focus
        self.bind("<Unmap>",    lambda e: None)   # minimise: do nothing

    # ── UI Construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        T = self.theme

        # ── Sidebar ───────────────────────────────────────────────────────────
        self._sidebar = ctk.CTkFrame(self, width=220, fg_color=T["surface"],
                                     corner_radius=0)
        self._sidebar.pack(side="left", fill="y")
        self._sidebar.pack_propagate(False)

        # Logo
        ctk.CTkLabel(self._sidebar, text="🌙", font=("Segoe UI", 36)).pack(pady=(24, 0))
        ctk.CTkLabel(self._sidebar, text="AI Sleep\nAlarm",
                     font=("Segoe UI", 15, "bold"),
                     text_color=T["accent"]).pack(pady=(4, 24))

        # Nav buttons
        self._nav_btns = {}
        nav_items = [
            ("📊  Dashboard",  "dashboard"),
            ("📈  Analytics",  "analytics"),
            ("⚙️   Settings",   "settings"),
            ("📄  Reports",    "reports"),
        ]
        for label, key in nav_items:
            btn = ctk.CTkButton(
                self._sidebar, text=label,
                font=("Segoe UI", 13),
                fg_color="transparent",
                hover_color=T["card"],
                text_color=T["text"],
                anchor="w",
                height=44,
                command=lambda k=key: self._switch_tab(k)
            )
            btn.pack(fill="x", padx=12, pady=3)
            self._nav_btns[key] = btn

        # Version at bottom
        ctk.CTkLabel(self._sidebar, text=f"v{APP_VERSION}",
                     font=("Segoe UI", 10),
                     text_color=T["subtext"]).pack(side="bottom", pady=16)

        # ── Main content area ─────────────────────────────────────────────────
        self._main = ctk.CTkFrame(self, fg_color=T["bg"], corner_radius=0)
        self._main.pack(side="left", fill="both", expand=True)

        # Page frames
        self._pages: dict[str, ctk.CTkFrame] = {}
        for key in ("dashboard", "analytics", "settings", "reports"):
            f = ctk.CTkFrame(self._main, fg_color=T["bg"], corner_radius=0)
            self._pages[key] = f

        self._build_dashboard()
        self._build_analytics()
        self._build_settings()
        self._build_reports()
        self._switch_tab("dashboard")

    def _switch_tab(self, key: str):
        T = self.theme
        for k, f in self._pages.items():
            f.pack_forget()
        self._pages[key].pack(fill="both", expand=True)

        for k, btn in self._nav_btns.items():
            btn.configure(
                fg_color=T["card"] if k == key else "transparent",
                text_color=T["accent"] if k == key else T["text"]
            )
        if key == "analytics":
            self._refresh_analytics()
        if key == "reports":
            self._refresh_reports()

    # ══════════════════════════════════════════════════════════════════════════
    #  DASHBOARD TAB
    # ══════════════════════════════════════════════════════════════════════════
    def _build_dashboard(self):
        T   = self.theme
        page = self._pages["dashboard"]

        # ── Top bar ───────────────────────────────────────────────────────────
        top = ctk.CTkFrame(page, fg_color=T["surface"], height=56, corner_radius=0)
        top.pack(fill="x")
        top.pack_propagate(False)

        ctk.CTkLabel(top, text=APP_NAME,
                     font=("Segoe UI", 16, "bold"),
                     text_color=T["accent"]).pack(side="left", padx=20, pady=14)

        self._lbl_clock = ctk.CTkLabel(top, text="", font=("Segoe UI", 13),
                                       text_color=T["subtext"])
        self._lbl_clock.pack(side="right", padx=20)

        self._btn_monitor = ctk.CTkButton(
            top, text="▶  Start Monitoring",
            font=("Segoe UI", 13, "bold"),
            fg_color=T["awake"], hover_color="#2E7D32",
            width=170, height=36,
            command=self._toggle_monitoring
        )
        self._btn_monitor.pack(side="right", padx=(0, 16), pady=10)

        self._btn_screenshot = ctk.CTkButton(
            top, text="📷  Screenshot",
            font=("Segoe UI", 12),
            fg_color=T["card"], hover_color=T["border"],
            text_color=T["text"], width=130, height=36,
            command=self._take_screenshot
        )
        self._btn_screenshot.pack(side="right", padx=(0, 8), pady=10)

        # ── Body ──────────────────────────────────────────────────────────────
        body = ctk.CTkFrame(page, fg_color=T["bg"])
        body.pack(fill="both", expand=True, padx=16, pady=12)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(1, weight=1)

        # Camera feed
        cam_card = ctk.CTkFrame(body, fg_color=T["card"], corner_radius=14,
                                border_width=1, border_color=T["border"])
        cam_card.grid(row=0, column=0, rowspan=2, sticky="nsew", padx=(0, 8), pady=0)

        self._lbl_camera = ctk.CTkLabel(cam_card, text="", image=None,
                                        width=560, height=420)
        # Don't pack camera label yet — shown only when monitoring starts

        self._lbl_no_cam = ctk.CTkLabel(
            cam_card,
            text="📷\n\nCamera not active\n\nPress  ▶ Start Monitoring",
            font=("Segoe UI", 14), text_color=T["subtext"]
        )
        self._lbl_no_cam.pack(expand=True, padx=10, pady=10)

        # Right column
        right = ctk.CTkFrame(body, fg_color=T["bg"])
        right.grid(row=0, column=1, rowspan=2, sticky="nsew")
        right.columnconfigure((0, 1), weight=1)

        # Status card (big)
        status_card = ctk.CTkFrame(right, fg_color=T["card"], corner_radius=14,
                                   border_width=1, border_color=T["border"])
        status_card.grid(row=0, column=0, columnspan=2, sticky="ew",
                         pady=(0, 10))

        self._lbl_state_icon = ctk.CTkLabel(status_card, text="👁️",
                                             font=("Segoe UI", 40))
        self._lbl_state_icon.pack(pady=(18, 0))

        self._lbl_state = ctk.CTkLabel(status_card, text="AWAKE",
                                       font=("Segoe UI", 22, "bold"),
                                       text_color=T["awake"])
        self._lbl_state.pack(pady=(4, 0))

        self._lbl_confidence = ctk.CTkLabel(status_card, text="EAR: — ",
                                             font=("Segoe UI", 12),
                                             text_color=T["subtext"])
        self._lbl_confidence.pack(pady=(2, 16))

        # EAR progress
        ctk.CTkLabel(right, text="Eye Openness",
                     font=("Segoe UI", 11), text_color=T["subtext"]
                     ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 2))
        self._ear_bar = ctk.CTkProgressBar(right, width=220, height=10,
                                           fg_color=T["border"],
                                           progress_color=T["accent"])
        self._ear_bar.set(0)
        self._ear_bar.grid(row=2, column=0, columnspan=2, sticky="ew",
                           pady=(0, 12))

        # Stat cards
        self._stat_sleep  = _stat_card(right, "Sleep Events",    "0", T["sleeping"], T)
        self._stat_drowsy = _stat_card(right, "Drowsy Events",   "0", T["drowsy"],   T)
        self._stat_alarm  = _stat_card(right, "Alarm Count",     "0", T["accent2"],  T)
        self._stat_score  = _stat_card(right, "Quality Score",  "100", T["accent"],   T)

        self._stat_sleep .grid(row=3, column=0, sticky="ew", padx=(0, 5), pady=4)
        self._stat_drowsy.grid(row=3, column=1, sticky="ew", padx=(5, 0), pady=4)
        self._stat_alarm .grid(row=4, column=0, sticky="ew", padx=(0, 5), pady=4)
        self._stat_score .grid(row=4, column=1, sticky="ew", padx=(5, 0), pady=4)

        # Session timer
        self._lbl_session = ctk.CTkLabel(right, text="Session: 00:00:00",
                                          font=("Segoe UI", 12),
                                          text_color=T["subtext"])
        self._lbl_session.grid(row=5, column=0, columnspan=2, pady=(8, 0))

        # Emergency alarm button
        ctk.CTkButton(right, text="🚨  Emergency Alarm",
                      font=("Segoe UI", 12, "bold"),
                      fg_color="#B71C1C", hover_color="#7F0000",
                      height=38, command=self._emergency_alarm
                      ).grid(row=6, column=0, columnspan=2, sticky="ew",
                             pady=(12, 0))

        # Alarm indicator
        self._lbl_alarm_status = ctk.CTkLabel(right, text="🔕  Alarm Off",
                                               font=("Segoe UI", 12),
                                               text_color=T["subtext"])
        self._lbl_alarm_status.grid(row=7, column=0, columnspan=2, pady=(8, 0))

    # ══════════════════════════════════════════════════════════════════════════
    #  ANALYTICS TAB
    # ══════════════════════════════════════════════════════════════════════════
    def _build_analytics(self):
        T    = self.theme
        page = self._pages["analytics"]

        top = ctk.CTkFrame(page, fg_color=T["surface"], height=56, corner_radius=0)
        top.pack(fill="x")
        top.pack_propagate(False)
        ctk.CTkLabel(top, text="📈  Analytics Dashboard",
                     font=("Segoe UI", 16, "bold"),
                     text_color=T["accent"]).pack(side="left", padx=20, pady=14)
        ctk.CTkButton(top, text="🔄  Refresh",
                      font=("Segoe UI", 12), width=110, height=34,
                      fg_color=T["card"], text_color=T["text"],
                      hover_color=T["border"],
                      command=self._refresh_analytics
                      ).pack(side="right", padx=16, pady=10)

        body = ctk.CTkScrollableFrame(page, fg_color=T["bg"])
        body.pack(fill="both", expand=True, padx=16, pady=12)
        body.columnconfigure((0, 1), weight=1)

        # Weekly chart placeholder
        self._weekly_frame = ctk.CTkFrame(body, fg_color=T["card"],
                                           corner_radius=12,
                                           border_width=1, border_color=T["border"])
        self._weekly_frame.grid(row=0, column=0, columnspan=2, sticky="ew",
                                 pady=(0, 12), padx=2)
        self._lbl_weekly_chart = ctk.CTkLabel(self._weekly_frame, text="Loading chart…",
                                               font=("Segoe UI", 12),
                                               text_color=T["subtext"])
        self._lbl_weekly_chart.pack(pady=40)

        # Pie chart placeholder
        self._pie_frame = ctk.CTkFrame(body, fg_color=T["card"], corner_radius=12,
                                        border_width=1, border_color=T["border"])
        self._pie_frame.grid(row=1, column=0, sticky="nsew", pady=4, padx=(2, 6))
        self._lbl_pie_chart = ctk.CTkLabel(self._pie_frame, text="Loading…",
                                            font=("Segoe UI", 12),
                                            text_color=T["subtext"])
        self._lbl_pie_chart.pack(pady=40)

        # AI suggestions placeholder
        self._sugg_frame = ctk.CTkFrame(body, fg_color=T["card"], corner_radius=12,
                                         border_width=1, border_color=T["border"])
        self._sugg_frame.grid(row=1, column=1, sticky="nsew", pady=4, padx=(6, 2))
        ctk.CTkLabel(self._sugg_frame, text="💡  AI Suggestions",
                     font=("Segoe UI", 13, "bold"),
                     text_color=T["accent"]).pack(anchor="w", padx=16, pady=(14, 6))
        self._lbl_suggestions = ctk.CTkLabel(self._sugg_frame, text="",
                                              font=("Segoe UI", 12),
                                              text_color=T["text"],
                                              justify="left", wraplength=320)
        self._lbl_suggestions.pack(anchor="w", padx=16, pady=(0, 16))

    def _refresh_analytics(self):
        T = self.theme

        # Weekly bar chart
        try:
            png = analytics.weekly_bar_chart(620, 300)
            img = Image.open(io.BytesIO(png))
            cimg = _pil_to_ctk(img, (620, 300))
            self._lbl_weekly_chart.configure(image=cimg, text="")
            self._lbl_weekly_chart.image = cimg
        except Exception as e:
            self._lbl_weekly_chart.configure(text=f"Chart error: {e}")

        # Pie chart
        try:
            png = analytics.daily_pie_chart(300, 300)
            img = Image.open(io.BytesIO(png))
            cimg = _pil_to_ctk(img, (300, 300))
            self._lbl_pie_chart.configure(image=cimg, text="")
            self._lbl_pie_chart.image = cimg
        except Exception as e:
            self._lbl_pie_chart.configure(text=f"Chart error: {e}")

        # AI suggestions
        score = analytics.compute_quality_score()
        tips  = analytics.ai_suggestions(score)
        self._lbl_suggestions.configure(text="\n\n".join(tips))

    # ══════════════════════════════════════════════════════════════════════════
    #  SETTINGS TAB
    # ══════════════════════════════════════════════════════════════════════════
    def _build_settings(self):
        T    = self.theme
        page = self._pages["settings"]
        S    = self.settings

        top = ctk.CTkFrame(page, fg_color=T["surface"], height=56, corner_radius=0)
        top.pack(fill="x")
        top.pack_propagate(False)
        ctk.CTkLabel(top, text="⚙️  Settings",
                     font=("Segoe UI", 16, "bold"),
                     text_color=T["accent"]).pack(side="left", padx=20, pady=14)
        ctk.CTkButton(top, text="💾  Save",
                      font=("Segoe UI", 13, "bold"), width=110, height=36,
                      fg_color=T["accent"], hover_color="#0277BD",
                      command=self._save_settings
                      ).pack(side="right", padx=16, pady=10)

        body = ctk.CTkScrollableFrame(page, fg_color=T["bg"])
        body.pack(fill="both", expand=True, padx=20, pady=14)

        def section(title):
            ctk.CTkLabel(body, text=title, font=("Segoe UI", 13, "bold"),
                         text_color=T["accent"]).pack(anchor="w", pady=(16, 4))
            ctk.CTkFrame(body, height=1, fg_color=T["border"]).pack(fill="x", pady=(0, 8))

        def row(label, widget):
            f = ctk.CTkFrame(body, fg_color=T["card"], corner_radius=10)
            f.pack(fill="x", pady=4)
            ctk.CTkLabel(f, text=label, font=("Segoe UI", 12),
                         text_color=T["text"], width=220, anchor="w"
                         ).pack(side="left", padx=16, pady=12)
            widget(f).pack(side="right", padx=16, pady=8)
            return f

        # ── Detection ─────────────────────────────────────────────────────────
        section("👁️  Detection")

        self._var_ear = tk.DoubleVar(value=S.ear_threshold)
        self._lbl_ear_val = None
        def ear_widget(parent):
            f = ctk.CTkFrame(parent, fg_color="transparent")
            sl = ctk.CTkSlider(f, from_=0.15, to=0.40, number_of_steps=25,
                               width=180, variable=self._var_ear,
                               command=lambda v: self._lbl_ear_val.configure(
                                   text=f"{float(v):.2f}"))
            sl.pack(side="left")
            self._lbl_ear_val = ctk.CTkLabel(f, text=f"{S.ear_threshold:.2f}",
                                              font=("Segoe UI", 12),
                                              text_color=T["accent"], width=46)
            self._lbl_ear_val.pack(side="left", padx=6)
            return f
        row("EAR Threshold", ear_widget)

        self._var_sleep = tk.DoubleVar(value=S.sleep_threshold)
        self._lbl_sleep_val = None
        def sleep_widget(parent):
            f = ctk.CTkFrame(parent, fg_color="transparent")
            sl = ctk.CTkSlider(f, from_=1.0, to=10.0, number_of_steps=18,
                               width=180, variable=self._var_sleep,
                               command=lambda v: self._lbl_sleep_val.configure(
                                   text=f"{float(v):.1f}s"))
            sl.pack(side="left")
            self._lbl_sleep_val = ctk.CTkLabel(f, text=f"{S.sleep_threshold:.1f}s",
                                                font=("Segoe UI", 12),
                                                text_color=T["accent"], width=46)
            self._lbl_sleep_val.pack(side="left", padx=6)
            return f
        row("Sleep Threshold", sleep_widget)

        self._var_sens = tk.IntVar(value=S.sensitivity)
        def sens_widget(parent):
            return ctk.CTkSegmentedButton(
                parent, values=["1", "2", "3", "4", "5"],
                variable=tk.StringVar(value=str(S.sensitivity)),
                command=lambda v: self._var_sens.set(int(v)),
                width=180
            )
        row("Sensitivity (1=Low, 5=High)", sens_widget)

        # ── Alarm ─────────────────────────────────────────────────────────────
        section("🔔  Alarm")

        self._var_sound = tk.StringVar(value=S.alarm_sound)
        def sound_widget(parent):
            f = ctk.CTkFrame(parent, fg_color="transparent")
            opt = ctk.CTkOptionMenu(f, variable=self._var_sound,
                                    values=list(AlarmSystem.SOUNDS.keys()),
                                    width=130)
            opt.pack(side="left")
            ctk.CTkButton(f, text="▶ Preview", width=80,
                          fg_color=T["card"], text_color=T["text"],
                          hover_color=T["border"],
                          command=lambda: self.alarm.preview(self._var_sound.get())
                          ).pack(side="left", padx=8)
            return f
        row("Alarm Sound", sound_widget)

        self._var_vol = tk.DoubleVar(value=S.alarm_volume)
        self._lbl_vol_val = None
        def vol_widget(parent):
            f = ctk.CTkFrame(parent, fg_color="transparent")
            sl = ctk.CTkSlider(f, from_=0.0, to=1.0, number_of_steps=20,
                               width=180, variable=self._var_vol,
                               command=lambda v: self._lbl_vol_val.configure(
                                   text=f"{int(float(v)*100)}%"))
            sl.pack(side="left")
            self._lbl_vol_val = ctk.CTkLabel(f, text=f"{int(S.alarm_volume*100)}%",
                                              font=("Segoe UI", 12),
                                              text_color=T["accent"], width=46)
            self._lbl_vol_val.pack(side="left", padx=6)
            return f
        row("Alarm Volume", vol_widget)

        self._var_esc = tk.BooleanVar(value=S.escalation)
        row("Volume Escalation",
            lambda p: ctk.CTkSwitch(p, text="", variable=self._var_esc, width=60))

        # ── Camera ────────────────────────────────────────────────────────────
        section("📷  Camera")

        self._var_cam = tk.IntVar(value=S.camera_index)
        row("Camera Index",
            lambda p: ctk.CTkOptionMenu(p, variable=tk.StringVar(value=str(S.camera_index)),
                                        values=["0", "1", "2", "3"],
                                        command=lambda v: self._var_cam.set(int(v)),
                                        width=80))

        # ── Appearance ────────────────────────────────────────────────────────
        section("🎨  Appearance")

        self._var_theme = tk.StringVar(value=S.theme)
        def theme_widget(parent):
            return ctk.CTkSegmentedButton(
                parent, values=["dark", "light"],
                variable=self._var_theme, width=160
            )
        row("Theme", theme_widget)

        self._var_notif = tk.BooleanVar(value=S.notifications)
        row("Desktop Notifications",
            lambda p: ctk.CTkSwitch(p, text="", variable=self._var_notif, width=60))

    def _save_settings(self):
        S = self.settings
        S.ear_threshold    = round(self._var_ear.get(), 3)
        S.sleep_threshold  = round(self._var_sleep.get(), 1)
        S.sensitivity      = self._var_sens.get()
        S.alarm_sound      = self._var_sound.get()
        S.alarm_volume     = round(self._var_vol.get(), 2)
        S.escalation       = self._var_esc.get()
        S.camera_index     = self._var_cam.get()
        S.theme            = self._var_theme.get()
        S.notifications    = self._var_notif.get()
        S.save()
        self.alarm.set_volume(S.alarm_volume)
        self.alarm.set_sound(S.alarm_sound)
        ctk.set_appearance_mode(S.theme)
        messagebox.showinfo("Settings", "Settings saved successfully ✅")

    # ══════════════════════════════════════════════════════════════════════════
    #  REPORTS TAB
    # ══════════════════════════════════════════════════════════════════════════
    def _build_reports(self):
        T    = self.theme
        page = self._pages["reports"]

        top = ctk.CTkFrame(page, fg_color=T["surface"], height=56, corner_radius=0)
        top.pack(fill="x")
        top.pack_propagate(False)
        ctk.CTkLabel(top, text="📄  Reports",
                     font=("Segoe UI", 16, "bold"),
                     text_color=T["accent"]).pack(side="left", padx=20, pady=14)

        btns = ctk.CTkFrame(top, fg_color="transparent")
        btns.pack(side="right", padx=16, pady=10)
        for label, fn in [
            ("📥  Export CSV",  self._export_csv),
            ("📑  Export PDF",  self._export_pdf),
        ]:
            ctk.CTkButton(btns, text=label, font=("Segoe UI", 12),
                          fg_color=T["card"], text_color=T["text"],
                          hover_color=T["border"], height=36, width=130,
                          command=fn).pack(side="left", padx=4)

        body = ctk.CTkScrollableFrame(page, fg_color=T["bg"])
        body.pack(fill="both", expand=True, padx=16, pady=14)

        # Session history table header
        ctk.CTkLabel(body, text="Recent Sessions",
                     font=("Segoe UI", 14, "bold"),
                     text_color=T["accent"]).pack(anchor="w", pady=(0, 8))

        self._reports_table_frame = ctk.CTkFrame(body, fg_color=T["card"],
                                                  corner_radius=10,
                                                  border_width=1,
                                                  border_color=T["border"])
        self._reports_table_frame.pack(fill="x")

        # Suggestions
        ctk.CTkLabel(body, text="💡  AI Sleep Improvement Plan",
                     font=("Segoe UI", 14, "bold"),
                     text_color=T["accent"]).pack(anchor="w", pady=(20, 6))
        self._lbl_plan = ctk.CTkLabel(body, text="", font=("Segoe UI", 12),
                                       text_color=T["text"], justify="left",
                                       wraplength=700)
        self._lbl_plan.pack(anchor="w")

    def _refresh_reports(self):
        T = self.theme
        # Clear table
        for w in self._reports_table_frame.winfo_children():
            w.destroy()

        sessions = db.get_recent_sessions(10)
        headers  = ["Date", "Start", "End", "Monitored", "Sleep", "Drowsy", "Alarms", "Score"]
        col_w    = [80, 70, 70, 80, 60, 60, 60, 70]

        # Header row
        hrow = ctk.CTkFrame(self._reports_table_frame, fg_color=T["surface"])
        hrow.pack(fill="x")
        for h, w in zip(headers, col_w):
            ctk.CTkLabel(hrow, text=h, font=("Segoe UI", 11, "bold"),
                         text_color=T["accent"], width=w, anchor="center"
                         ).pack(side="left", padx=4, pady=8)

        if not sessions:
            ctk.CTkLabel(self._reports_table_frame,
                         text="No sessions recorded yet.",
                         font=("Segoe UI", 12), text_color=T["subtext"]
                         ).pack(pady=20)
        else:
            for i, s in enumerate(sessions):
                bg = T["card"] if i % 2 == 0 else T["surface"]
                drow = ctk.CTkFrame(self._reports_table_frame, fg_color=bg)
                drow.pack(fill="x")
                mon_min = round((s["monitored_sec"] or 0) / 60, 1)
                vals = [
                    s["date"] or "—",
                    (s["start_time"] or "")[:5],
                    (s["end_time"]   or "")[:5],
                    f"{mon_min}m",
                    str(s["sleep_events"]  or 0),
                    str(s["drowsy_events"] or 0),
                    str(s["alarm_count"]   or 0),
                    str(s["quality_score"] or 100),
                ]
                for val, w in zip(vals, col_w):
                    ctk.CTkLabel(drow, text=val, font=("Segoe UI", 11),
                                 text_color=T["text"], width=w, anchor="center"
                                 ).pack(side="left", padx=4, pady=6)

        # AI plan
        score = analytics.compute_quality_score()
        tips  = analytics.ai_suggestions(score)
        self._lbl_plan.configure(text="\n".join(tips))

    def _export_csv(self):
        try:
            path = analytics.export_csv(days=7)
            messagebox.showinfo("Export CSV", f"Saved to:\n{path}")
        except Exception as e:
            messagebox.showerror("Export CSV", str(e))

    def _export_pdf(self):
        try:
            path = analytics.export_pdf(days=7)
            messagebox.showinfo("Export PDF", f"Saved to:\n{path}")
        except Exception as e:
            messagebox.showerror("Export PDF", str(e))

    # ══════════════════════════════════════════════════════════════════════════
    #  MONITORING LOGIC
    # ══════════════════════════════════════════════════════════════════════════
    def _toggle_monitoring(self):
        if self._monitoring:
            self._stop_monitoring()
        else:
            self._start_monitoring()

    def _start_monitoring(self):
        self._monitoring = True
        self._session_id    = db.start_session()
        self._session_start = time.time()
        self._sleep_events  = 0
        self._drowsy_events = 0
        self._alarm_count   = 0
        self._ear_history.clear()

        self._last_state    = "awake"   # reset so first sleeping triggers alarm
        self._result_queue  = queue.Queue(maxsize=4)
        self._cam_thread    = CameraThread(self.settings, self._result_queue)
        self._cam_thread.start_camera()

        self._btn_monitor.configure(text="⏹  Stop Monitoring",
                                     fg_color=self.theme["sleeping"])
        self._lbl_no_cam.pack_forget()
        self._lbl_camera.pack(padx=10, pady=10, fill="both", expand=True)

    def _stop_monitoring(self):
        self._monitoring = False
        self.alarm.stop()
        if self._cam_thread:
            self._cam_thread.stop_camera()
        if self._event_id:
            db.close_event(self._event_id,
                           time.time() - (self._event_start or time.time()))
            self._event_id = None

        if self._session_id and self._session_start:
            score = analytics.compute_quality_score()
            db.close_session(
                self._session_id,
                time.time() - self._session_start,
                self._sleep_events, self._drowsy_events,
                self._alarm_count, score
            )

        self._btn_monitor.configure(text="▶  Start Monitoring",
                                     fg_color=self.theme["awake"])
        self._update_state_ui("awake", 0.0)
        self._lbl_camera.pack_forget()
        self._lbl_camera.configure(image=None)
        self._lbl_no_cam.pack(expand=True, padx=10, pady=10)

    def _poll_camera(self):
        """Called every 30 ms by Tkinter to consume latest detection result."""
        if self._monitoring and not self._result_queue.empty():
            try:
                result: DetectionResult = self._result_queue.get_nowait()
                self._handle_result(result)
            except queue.Empty:
                pass
        self.after(30, self._poll_camera)

    def _handle_result(self, result: DetectionResult):
        # Update camera frame
        if result.frame is not None:
            pil = _cv2_to_pil(result.frame)
            pil = pil.resize((560, 420), Image.LANCZOS)
            cimg = _pil_to_ctk(pil, (560, 420))
            self._lbl_camera.configure(image=cimg)
            self._lbl_camera.image = cimg

        state = result.state
        ear   = result.ear

        # EAR history
        self._ear_history.append(ear)

        # State change handling
        if state != self._last_state:
            # Close previous event
            if self._event_id and self._event_start:
                db.close_event(self._event_id, time.time() - self._event_start)
                self._event_id = None

            if state in ("sleeping", "drowsy", "absent"):
                self._event_id    = db.log_event(state, ear=ear,
                                                   head_angle=result.head_tilt,
                                                   alarm=(state == "sleeping"))
                self._event_start = time.time()

                if state == "drowsy":
                    self._drowsy_events += 1
                    self._send_notification("⚠️ Drowsiness Detected", "Stay alert!")
                elif state == "sleeping":
                    self._sleep_events += 1
                    self._alarm_count  += 1
                    self.alarm.start(self.settings.alarm_sound,
                                     self.settings.alarm_volume)
                    self._send_notification("🚨 Sleep Detected!", "Alarm triggered.")
                    self.alarm.voice_warning()
            else:
                # Woke up
                if self.alarm.playing:
                    self.alarm.stop()

            self._last_state = state

        # Update UI labels
        self._update_state_ui(state, ear)

        # Stat cards
        self._update_stat(self._stat_sleep,  str(self._sleep_events))
        self._update_stat(self._stat_drowsy, str(self._drowsy_events))
        self._update_stat(self._stat_alarm,  str(self._alarm_count))
        score = analytics.compute_quality_score()
        self._update_stat(self._stat_score, str(score))

        # Alarm indicator
        if self.alarm.playing:
            self._lbl_alarm_status.configure(
                text=f"🔔  Alarm ON  (vol {int(self.alarm.volume*100)}%)",
                text_color=self.theme["sleeping"])
        else:
            self._lbl_alarm_status.configure(text="🔕  Alarm Off",
                                              text_color=self.theme["subtext"])

    def _update_state_ui(self, state: str, ear: float):
        T     = self.theme
        color = T.get(state, T["subtext"]) if state in ("awake", "drowsy", "sleeping") else T["subtext"]
        self._lbl_state.configure(text=state.upper(), text_color=color)
        self._lbl_state_icon.configure(text=STATE_ICONS.get(state, "❓"))
        self._lbl_confidence.configure(text=f"EAR: {ear:.3f}")
        self._ear_bar.set(min(ear / 0.40, 1.0))

    @staticmethod
    def _update_stat(card: ctk.CTkFrame, value: str):
        for w in card.winfo_children():
            if isinstance(w, ctk.CTkLabel) and w.cget("font")[1] == 24:
                w.configure(text=value)
                break

    def _clock_tick(self):
        now = datetime.datetime.now().strftime("%a %d %b  %H:%M:%S")
        self._lbl_clock.configure(text=now)

        if self._monitoring and self._session_start:
            elapsed = int(time.time() - self._session_start)
            h = elapsed // 3600
            m = (elapsed % 3600) // 60
            s = elapsed % 60
            self._lbl_session.configure(text=f"Session: {h:02d}:{m:02d}:{s:02d}")

        self.after(1000, self._clock_tick)

    def _take_screenshot(self):
        if not self._monitoring or self._cam_thread is None:
            messagebox.showwarning("Screenshot", "Monitoring is not active.")
            return
        path = self._cam_thread.capture_screenshot()
        if path:
            messagebox.showinfo("Screenshot", f"Saved:\n{path}")
        else:
            messagebox.showwarning("Screenshot", "No frame available.")

    def _emergency_alarm(self):
        self.alarm.emergency()
        messagebox.showinfo("Emergency Alarm", "Emergency alarm triggered! 🚨")

    def _send_notification(self, title: str, msg: str):
        if not self.settings.notifications:
            return
        try:
            import plyer
            plyer.notification.notify(title=title, message=msg,
                                       app_name=APP_NAME, timeout=4)
        except Exception:
            pass

    def _on_close(self):
        if self._monitoring:
            self._stop_monitoring()
        self.destroy()
