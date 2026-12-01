"""Tiny synthesized sound effects (no audio files to ship)."""

from __future__ import annotations

import math
import struct
import tempfile
import wave
from pathlib import Path

_RATE = 22050


def _write_tone(path: Path, freqs: list[float], dur: float = 0.06, volume: float = 0.35) -> None:
    frames = bytearray()
    per = int(_RATE * dur)
    for f in freqs:
        for i in range(per):
            env = min(1.0, i / 80) * (1 - i / per) ** 2  # quick attack, smooth decay
            frames += struct.pack("<h", int(32767 * volume * env * math.sin(2 * math.pi * f * i / _RATE)))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(_RATE)
        w.writeframes(bytes(frames))


class Sounds:
    """Plays a click per count and a chime when the count is complete.

    Falls back to silence if QtMultimedia is unavailable (e.g. headless CI).
    """

    def __init__(self) -> None:
        self.enabled = True
        self._effects = {}
        try:
            from PySide6.QtCore import QUrl
            from PySide6.QtMultimedia import QSoundEffect
        except Exception:  # pragma: no cover
            return
        tmp = Path(tempfile.mkdtemp(prefix="bloo_sfx_"))
        specs = {"click": ([1320.0], 0.035), "undo": ([660.0], 0.05), "done": ([880.0, 1108.7, 1318.5], 0.12)}
        for name, (freqs, dur) in specs.items():
            path = tmp / f"{name}.wav"
            _write_tone(path, freqs, dur)
            eff = QSoundEffect()
            eff.setSource(QUrl.fromLocalFile(str(path)))
            eff.setVolume(0.5)
            self._effects[name] = eff

    def play(self, name: str) -> None:
        if self.enabled and name in self._effects:
            self._effects[name].play()
