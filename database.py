"""
database.py
-----------
SQLite storage for sleep events, session logs, and app settings.
"""

import sqlite3
import os
from datetime import datetime, timedelta
from typing import List, Dict, Optional

# ── Path ──────────────────────────────────────────────────────────────────────
DB_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "database")
DB_PATH = os.path.join(DB_DIR, "sleep_logs.db")


# ── Connection helper ─────────────────────────────────────────────────────────
def _connect() -> sqlite3.Connection:
    os.makedirs(DB_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


# ── Initialise schema ─────────────────────────────────────────────────────────
def init_db() -> None:
    """Create tables and seed default settings on first run."""
    conn = _connect()
    conn.executescript("""
        PRAGMA journal_mode=WAL;

        CREATE TABLE IF NOT EXISTS sleep_events (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type      TEXT    NOT NULL,          -- 'drowsy' | 'sleeping' | 'absent'
            started_at      TEXT    NOT NULL,
            ended_at        TEXT,
            duration_sec    REAL    DEFAULT 0,
            ear_value       REAL    DEFAULT 0,
            head_angle      REAL    DEFAULT 0,
            alarm_triggered INTEGER DEFAULT 0,
            screenshot_path TEXT    DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS session_logs (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            date            TEXT    NOT NULL,
            start_time      TEXT    NOT NULL,
            end_time        TEXT,
            monitored_sec   REAL    DEFAULT 0,
            sleep_events    INTEGER DEFAULT 0,
            drowsy_events   INTEGER DEFAULT 0,
            alarm_count     INTEGER DEFAULT 0,
            quality_score   REAL    DEFAULT 100
        );

        CREATE TABLE IF NOT EXISTS settings (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        INSERT OR IGNORE INTO settings VALUES ('ear_threshold',    '0.25');
        INSERT OR IGNORE INTO settings VALUES ('sleep_threshold',  '3.0');
        INSERT OR IGNORE INTO settings VALUES ('drowsy_threshold', '1.5');
        INSERT OR IGNORE INTO settings VALUES ('alarm_sound',      'beep');
        INSERT OR IGNORE INTO settings VALUES ('alarm_volume',     '0.8');
        INSERT OR IGNORE INTO settings VALUES ('camera_index',     '0');
        INSERT OR IGNORE INTO settings VALUES ('theme',            'dark');
        INSERT OR IGNORE INTO settings VALUES ('escalation',       '1');
        INSERT OR IGNORE INTO settings VALUES ('notifications',    '1');
        INSERT OR IGNORE INTO settings VALUES ('sensitivity',      '3');
    """)
    conn.commit()
    conn.close()


# ── Settings helpers ──────────────────────────────────────────────────────────
def get_setting(key: str, default: str = "") -> str:
    conn = _connect()
    row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    conn.close()
    return row["value"] if row else default


def set_setting(key: str, value: str) -> None:
    conn = _connect()
    conn.execute("INSERT OR REPLACE INTO settings (key,value) VALUES (?,?)", (key, str(value)))
    conn.commit()
    conn.close()


def get_all_settings() -> Dict[str, str]:
    conn = _connect()
    rows = conn.execute("SELECT key,value FROM settings").fetchall()
    conn.close()
    return {r["key"]: r["value"] for r in rows}


# ── Event logging ─────────────────────────────────────────────────────────────
def log_event(event_type: str, ear: float = 0.0, head_angle: float = 0.0,
              alarm: bool = False, screenshot: str = "") -> int:
    conn = _connect()
    cur = conn.execute(
        """INSERT INTO sleep_events
           (event_type, started_at, ear_value, head_angle, alarm_triggered, screenshot_path)
           VALUES (?,?,?,?,?,?)""",
        (event_type, datetime.now().isoformat(), ear, head_angle, int(alarm), screenshot)
    )
    eid = cur.lastrowid
    conn.commit()
    conn.close()
    return eid


def close_event(event_id: int, duration: float) -> None:
    conn = _connect()
    conn.execute(
        "UPDATE sleep_events SET ended_at=?, duration_sec=? WHERE id=?",
        (datetime.now().isoformat(), duration, event_id)
    )
    conn.commit()
    conn.close()


# ── Session helpers ───────────────────────────────────────────────────────────
def start_session() -> int:
    now = datetime.now()
    conn = _connect()
    cur = conn.execute(
        "INSERT INTO session_logs (date, start_time) VALUES (?,?)",
        (now.strftime("%Y-%m-%d"), now.isoformat())
    )
    sid = cur.lastrowid
    conn.commit()
    conn.close()
    return sid


def close_session(session_id: int, monitored_sec: float,
                  sleep_events: int, drowsy_events: int,
                  alarm_count: int, quality_score: float) -> None:
    conn = _connect()
    conn.execute(
        """UPDATE session_logs
           SET end_time=?, monitored_sec=?, sleep_events=?,
               drowsy_events=?, alarm_count=?, quality_score=?
           WHERE id=?""",
        (datetime.now().isoformat(), monitored_sec, sleep_events,
         drowsy_events, alarm_count, quality_score, session_id)
    )
    conn.commit()
    conn.close()


# ── Analytics queries ─────────────────────────────────────────────────────────
def get_events(days: int = 1) -> List[Dict]:
    since = (datetime.now() - timedelta(days=days)).isoformat()
    conn = _connect()
    rows = conn.execute(
        "SELECT * FROM sleep_events WHERE started_at >= ? ORDER BY started_at DESC",
        (since,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_daily_summary(date: Optional[str] = None) -> Dict:
    date = date or datetime.now().strftime("%Y-%m-%d")
    conn = _connect()
    rows = conn.execute(
        """SELECT event_type,
                  COUNT(*)           AS cnt,
                  SUM(duration_sec)  AS total_dur,
                  SUM(alarm_triggered) AS alarms
           FROM sleep_events
           WHERE date(started_at) = ?
           GROUP BY event_type""",
        (date,)
    ).fetchall()
    conn.close()
    return {r["event_type"]: dict(r) for r in rows}


def get_weekly_chart_data() -> List[Dict]:
    conn = _connect()
    rows = conn.execute(
        """SELECT date(started_at) AS day,
                  SUM(CASE WHEN event_type='sleeping' THEN duration_sec ELSE 0 END) AS sleep_sec,
                  COUNT(CASE WHEN event_type='drowsy'   THEN 1 END) AS drowsy_cnt,
                  COUNT(CASE WHEN event_type='sleeping' THEN 1 END) AS sleep_cnt
           FROM sleep_events
           WHERE started_at >= datetime('now','-7 days')
           GROUP BY day ORDER BY day"""
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_recent_sessions(limit: int = 10) -> List[Dict]:
    conn = _connect()
    rows = conn.execute(
        "SELECT * FROM session_logs ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]
