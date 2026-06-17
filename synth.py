"""Procedural drum synthesis. No sample files needed.

Each voice is rendered once to a float32 mono numpy array at config.AUDIO_SR and
cached. Velocity is applied at playback time by the mixer (amplitude scaling),
so the cached buffers are at full level.
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np

from . import config

SR = config.AUDIO_SR


def _t(seconds: float) -> np.ndarray:
    return np.arange(int(seconds * SR), dtype=np.float32) / SR


def _env(n: int, attack: float, decay: float) -> np.ndarray:
    a = max(int(attack * SR), 1)
    env = np.ones(n, dtype=np.float32)
    env[:a] = np.linspace(0.0, 1.0, a, dtype=np.float32)
    d = np.exp(-np.linspace(0.0, 1.0, n, dtype=np.float32) * (1.0 / max(decay, 1e-3)))
    return env * d


def _norm(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    m = float(np.max(np.abs(x))) or 1.0
    return (x / m * peak).astype(np.float32)


def kick() -> np.ndarray:
    t = _t(0.45)
    n = len(t)
    f = 120.0 * np.exp(-t * 28.0) + 45.0          # pitch drop
    phase = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * _env(n, 0.001, 0.18)
    click = (np.random.randn(n).astype(np.float32)
             * np.exp(-t * 400.0) * 0.4)
    return _norm(body + click)


def snare() -> np.ndarray:
    t = _t(0.28)
    n = len(t)
    tone = (np.sin(2 * np.pi * 185.0 * t) + np.sin(2 * np.pi * 330.0 * t)) * 0.5
    tone *= _env(n, 0.001, 0.08)
    noise = np.random.randn(n).astype(np.float32) * _env(n, 0.001, 0.12)
    # crude high emphasis on the noise
    noise = np.diff(noise, prepend=noise[0]).astype(np.float32)
    return _norm(tone * 0.5 + noise * 1.0)


def _hat(decay: float) -> np.ndarray:
    t = _t(decay * 1.4 + 0.02)
    n = len(t)
    noise = np.random.randn(n).astype(np.float32)
    noise = np.diff(noise, prepend=noise[0]).astype(np.float32)  # high-pass-ish
    noise = np.diff(noise, prepend=noise[0]).astype(np.float32)
    return _norm(noise * _env(n, 0.0005, decay))


def hihat_closed() -> np.ndarray:
    return _hat(0.03)


def hihat_open() -> np.ndarray:
    return _hat(0.22)


def _tom(freq: float) -> np.ndarray:
    t = _t(0.35)
    n = len(t)
    f = freq * np.exp(-t * 9.0) + freq * 0.6
    phase = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * _env(n, 0.001, 0.16)
    click = np.random.randn(n).astype(np.float32) * np.exp(-t * 300.0) * 0.2
    return _norm(body + click)


def tom_low() -> np.ndarray:
    return _tom(110.0)


def tom_mid() -> np.ndarray:
    return _tom(160.0)


def tom_high() -> np.ndarray:
    return _tom(220.0)


def clap() -> np.ndarray:
    t = _t(0.3)
    n = len(t)
    out = np.zeros(n, dtype=np.float32)
    for offset, amp in [(0.0, 1.0), (0.008, 0.8), (0.016, 0.6), (0.026, 0.4)]:
        start = int(offset * SR)
        burst = np.random.randn(n).astype(np.float32)
        burst = np.diff(burst, prepend=burst[0]).astype(np.float32)
        e = np.zeros(n, dtype=np.float32)
        seg = _env(n - start, 0.0005, 0.05)
        e[start:] = seg
        out += burst * e * amp
    return _norm(out)


def rim() -> np.ndarray:
    t = _t(0.08)
    n = len(t)
    tone = np.sin(2 * np.pi * 440.0 * t) + np.sin(2 * np.pi * 1700.0 * t) * 0.5
    return _norm(tone.astype(np.float32) * _env(n, 0.0005, 0.02))


def cymbal() -> np.ndarray:
    t = _t(0.9)
    n = len(t)
    out = np.zeros(n, dtype=np.float32)
    for f in (3000, 4200, 5300, 6700, 8000):
        out += np.sin(2 * np.pi * f * t + np.random.rand()).astype(np.float32)
    noise = np.random.randn(n).astype(np.float32)
    noise = np.diff(noise, prepend=noise[0]).astype(np.float32)
    return _norm((out * 0.3 + noise) * _env(n, 0.001, 0.5))


def cowbell() -> np.ndarray:
    t = _t(0.25)
    n = len(t)
    tone = np.sin(2 * np.pi * 540.0 * t) + np.sin(2 * np.pi * 800.0 * t)
    return _norm(tone.astype(np.float32) * _env(n, 0.001, 0.09))


def metronome_click(freq: float = 1000.0) -> np.ndarray:
    t = _t(0.04)
    n = len(t)
    return _norm(np.sin(2 * np.pi * freq * t).astype(np.float32)
                 * _env(n, 0.0003, 0.012), peak=0.7)


VOICES: Dict[str, Callable[[], np.ndarray]] = {
    "kick": kick,
    "snare": snare,
    "hihat_closed": hihat_closed,
    "hihat_open": hihat_open,
    "tom_low": tom_low,
    "tom_mid": tom_mid,
    "tom_high": tom_high,
    "clap": clap,
    "rim": rim,
    "cymbal": cymbal,
    "cowbell": cowbell,
}


class VoiceBank:
    """Renders and caches all drum voices."""

    def __init__(self, seed: int = 7):
        rng_state = np.random.get_state()
        np.random.seed(seed)  # deterministic noise so kits sound consistent
        try:
            self.buffers: Dict[str, np.ndarray] = {
                name: fn() for name, fn in VOICES.items()
            }
        finally:
            np.random.set_state(rng_state)

    def get(self, name: str) -> np.ndarray:
        return self.buffers[name]

    def names(self):
        return list(self.buffers.keys())
