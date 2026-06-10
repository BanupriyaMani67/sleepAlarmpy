

"""
alarm.py
--------
Pygame-based alarm system with synthesised sounds, volume escalation,
and optional voice warnings via pyttsx3.
"""

import threading
import time
import numpy as np
import pygame

# ── Initialise mixer once ─────────────────────────────────────────────────────
pygame.mixer.pre_init(frequency=44100, size=-16, channels=1, buffer=512)
pygame.mixer.init()

SAMPLE_RATE = 44100


# ── Sound synthesis helpers ───────────────────────────────────────────────────
def _to_sound(wave: np.ndarray) -> pygame.mixer.Sound:
    wave = np.clip(wave, -32767, 32767).astype(np.int16)
    # If the mixer was initialised in stereo mode (channels=2), make_sound
    # requires a 2-D array of shape (n_samples, 2).  SDL may ignore the
    # channels=1 pre_init hint and open a stereo device anyway, so we check
    # the actual mixer state at runtime instead of assuming mono.
    if pygame.mixer.get_init()[2] == 2 and wave.ndim == 1:
        wave = np.column_stack((wave, wave))
    return pygame.sndarray.make_sound(wave)


def _envelope(n: int, attack: float = 0.02, release: float = 0.05) -> np.ndarray:
    env = np.ones(n)
    a   = int(SAMPLE_RATE * attack)
    r   = int(SAMPLE_RATE * release)
    env[:a]  = np.linspace(0, 1, a)
    env[-r:] = np.linspace(1, 0, r)
    return env


def _make_beep(freq: float = 880, dur: float = 0.30) -> pygame.mixer.Sound:
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    w = np.sin(2 * np.pi * freq * t) * 32000 * _envelope(n)
    return _to_sound(w)


def _make_siren(dur: float = 1.0) -> pygame.mixer.Sound:
    n   = int(SAMPLE_RATE * dur)
    t   = np.linspace(0, dur, n, endpoint=False)
    frq = 600 + 600 * np.sin(2 * np.pi * 1.2 * t)
    phi = 2 * np.pi * np.cumsum(frq) / SAMPLE_RATE
    w   = np.sin(phi) * 30000
    return _to_sound(w)


def _make_buzzer(dur: float = 0.25) -> pygame.mixer.Sound:
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    w = np.sign(np.sin(2 * np.pi * 240 * t)) * 24000 * _envelope(n)
    return _to_sound(w)


def _make_chime() -> pygame.mixer.Sound:
    notes = [523, 659, 784, 1047]
    segs  = []
    for f in notes:
        dur = 0.14
        n   = int(SAMPLE_RATE * dur)
        t   = np.linspace(0, dur, n, endpoint=False)
        segs.append(np.sin(2 * np.pi * f * t) * np.exp(-4 * t))
    w = np.concatenate(segs)
    w = w / (np.max(np.abs(w)) + 1e-9) * 30000
    return _to_sound(w)


def _make_klaxon(dur: float = 0.50) -> pygame.mixer.Sound:
    n = int(SAMPLE_RATE * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    w = (np.sin(2 * np.pi * 466 * t) + np.sin(2 * np.pi * 554 * t)) * 0.5
    w = w / (np.max(np.abs(w)) + 1e-9) * 32000
    return _to_sound(w)


def _make_digital(dur: float = 0.20) -> pygame.mixer.Sound:
    """Harsh digital alarm blip."""
    n  = int(SAMPLE_RATE * dur)
    t  = np.linspace(0, dur, n, endpoint=False)
    w  = np.sin(2 * np.pi * 1320 * t) * np.sin(2 * np.pi * 8 * t)
    w  = w / (np.max(np.abs(w)) + 1e-9) * 32000 * _envelope(n)
    return _to_sound(w)


# ── AlarmSystem ───────────────────────────────────────────────────────────────
class AlarmSystem:
    """
    Threaded alarm with:
    * six built-in synthesised sounds
    * configurable volume
    * automatic volume escalation every N seconds
    * emergency burst mode
    * optional voice warning (pyttsx3)
    """

    SOUNDS = {
        "beep":    _make_beep,
        "siren":   _make_siren,
        "buzzer":  _make_buzzer,
        "chime":   _make_chime,
        "klaxon":  _make_klaxon,
        "digital": _make_digital,
    }

    ESCALATION_INTERVAL = 8    # seconds between volume steps
    ESCALATION_STEP     = 0.10 # volume increase per step

    def __init__(self):
        # Pre-generate all sounds
        self._sounds: dict[str, pygame.mixer.Sound] = {
            k: fn() for k, fn in self.SOUNDS.items()
        }
        self.sound_name   = "beep"
        self.volume       = 0.75
        self._base_volume = 0.75
        self.playing      = False
        self._stop        = threading.Event()
        self._voice_cd    = 0.0   # cooldown timestamp

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self, sound: str | None = None, volume: float | None = None):
        """Start looping alarm."""
        if self.playing:
            return
        if sound:
            self.sound_name = sound
        if volume is not None:
            self.volume = self._base_volume = float(volume)

        self.playing = True
        self._stop.clear()
        threading.Thread(target=self._loop,     daemon=True).start()
        threading.Thread(target=self._escalate, daemon=True).start()

    def stop(self):
        """Stop alarm and reset volume to base."""
        self.playing = False
        self._stop.set()
        self.volume = self._base_volume
        pygame.mixer.stop()

    def emergency(self):
        """Immediately play maximum-volume klaxon burst (5 cycles)."""
        self.stop()
        snd = self._sounds["klaxon"]
        snd.set_volume(1.0)
        def _burst():
            for _ in range(5):
                snd.play()
                time.sleep(snd.get_length() + 0.04)
        threading.Thread(target=_burst, daemon=True).start()

    def preview(self, sound: str):
        """Play sound once for settings preview."""
        snd = self._sounds.get(sound, self._sounds["beep"])
        snd.set_volume(self.volume)
        snd.play()

    def set_volume(self, v: float):
        self.volume = self._base_volume = max(0.0, min(1.0, float(v)))

    def set_sound(self, s: str):
        was = self.playing
        if was:
            self.stop()
        self.sound_name = s
        if was:
            self.start()

    def voice_warning(self, msg: str = "Wake up! You are falling asleep."):
        """Speak a TTS warning (pyttsx3); silently skipped if unavailable."""
        now = time.time()
        if now - self._voice_cd < 12.0:
            return
        self._voice_cd = now
        threading.Thread(target=self._speak, args=(msg,), daemon=True).start()

    # ── Private helpers ───────────────────────────────────────────────────────

    def _loop(self):
        snd = self._sounds.get(self.sound_name, self._sounds["beep"])
        while not self._stop.is_set():
            snd.set_volume(min(1.0, self.volume))
            snd.play()
            time.sleep(max(snd.get_length(), 0.05) + 0.08)

    def _escalate(self):
        while not self._stop.is_set():
            time.sleep(self.ESCALATION_INTERVAL)
            if self.playing:
                self.volume = min(1.0, self.volume + self.ESCALATION_STEP)

    @staticmethod
    def _speak(text: str):
        try:
            import pyttsx3
            eng = pyttsx3.init()
            eng.setProperty("rate", 155)
            eng.setProperty("volume", 0.95)
            eng.say(text)
            eng.runAndWait()
        except Exception:
            pass
