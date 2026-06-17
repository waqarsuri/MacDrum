"""Transport, recording, looping/overdub, metronome, quantize and WAV export.

The Recorder runs a simple loop-based transport in a background thread (classic
drum-machine style). While recording, incoming hits are timestamped at their
position in the loop and overdubbed. During playback the transport re-triggers
those hits every loop and ticks a metronome.

Timing is millisecond-ish (Python threads), which is fine for a loop player.
Live hits are always triggered immediately by the app for tight feel; the
recorder only handles scheduled playback of *recorded* hits.
"""
from __future__ import annotations

import json
import os
import threading
import time
import wave
from dataclasses import dataclass, asdict
from typing import Callable, List, Optional

import numpy as np

from . import config


@dataclass
class Hit:
    t: float          # seconds, position within the loop
    pad: int
    velocity: float


class Recorder:
    def __init__(self, bpm: float = 100.0, bars: int = 2, beats_per_bar: int = 4):
        self.bpm = bpm
        self.bars = bars
        self.beats_per_bar = beats_per_bar
        self.hits: List[Hit] = []

        self.recording = False
        self.playing = False
        self.metronome_on = False
        self.quantize_div = 0          # 0 = off; else steps per beat (e.g. 4 = 16ths)

        # Callbacks wired by the app.
        self.on_trigger: Optional[Callable[[int, float], None]] = None
        self.on_metronome: Optional[Callable[[bool], None]] = None

        self._t0 = 0.0
        self._last_pos = 0.0
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.pos = 0.0                 # current transport position (for UI)

    # --- timing helpers ---
    @property
    def loop_len(self) -> float:
        return self.bars * self.beats_per_bar * (60.0 / self.bpm)

    @property
    def beat_len(self) -> float:
        return 60.0 / self.bpm

    def quantize_time(self, t: float) -> float:
        if self.quantize_div <= 0:
            return t % self.loop_len
        grid = self.beat_len / self.quantize_div
        return (round(t / grid) * grid) % self.loop_len

    # --- transport ---
    def start_transport(self) -> None:
        if self.playing:
            return
        self.playing = True
        self._stop.clear()
        self._t0 = time.perf_counter()
        self._last_pos = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop_transport(self) -> None:
        self.playing = False
        self.recording = False
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None

    def toggle_record(self) -> bool:
        self.recording = not self.recording
        if self.recording and not self.playing:
            self.start_transport()
        return self.recording

    def add_live_hit(self, pad: int, velocity: float) -> None:
        """Record a hit at the current transport position (if recording)."""
        if not self.recording:
            return
        pos = (time.perf_counter() - self._t0) % self.loop_len
        with self._lock:
            self.hits.append(Hit(t=self.quantize_time(pos), pad=pad,
                                 velocity=float(velocity)))

    def clear(self) -> None:
        with self._lock:
            self.hits = []

    def undo_last(self) -> None:
        with self._lock:
            if self.hits:
                self.hits.pop()

    def apply_quantize(self) -> None:
        """Destructively quantize everything already recorded."""
        with self._lock:
            for h in self.hits:
                h.t = self.quantize_time(h.t)

    def _run(self) -> None:
        loop = self.loop_len
        next_beat_idx = 0
        n_beats = self.bars * self.beats_per_bar
        while not self._stop.is_set():
            now = time.perf_counter() - self._t0
            pos = now % loop
            self.pos = pos
            wrapped = pos < self._last_pos

            with self._lock:
                hits = list(self.hits)

            for h in hits:
                if wrapped:
                    due = h.t > self._last_pos or h.t <= pos
                else:
                    due = self._last_pos < h.t <= pos
                if due and self.on_trigger is not None:
                    self.on_trigger(h.pad, h.velocity)

            if self.metronome_on and self.on_metronome is not None:
                while True:
                    beat_t = next_beat_idx * self.beat_len
                    bt = beat_t % loop
                    if wrapped:
                        crossed = bt > self._last_pos or bt <= pos
                    else:
                        crossed = self._last_pos < bt <= pos
                    if crossed:
                        self.on_metronome((next_beat_idx % self.beats_per_bar) == 0)
                        next_beat_idx = (next_beat_idx + 1) % n_beats
                    else:
                        break

            self._last_pos = pos
            time.sleep(0.002)

    # --- persistence ---
    def to_dict(self) -> dict:
        return {
            "bpm": self.bpm,
            "bars": self.bars,
            "beats_per_bar": self.beats_per_bar,
            "hits": [asdict(h) for h in self.hits],
        }

    def save(self, name: str) -> str:
        if not name.endswith(".json"):
            name += ".json"
        path = os.path.join(config.PATTERN_DIR, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path

    def load(self, path: str) -> None:
        with open(path) as f:
            data = json.load(f)
        with self._lock:
            self.bpm = data.get("bpm", self.bpm)
            self.bars = data.get("bars", self.bars)
            self.beats_per_bar = data.get("beats_per_bar", self.beats_per_bar)
            self.hits = [Hit(**h) for h in data.get("hits", [])]

    # --- export ---
    def render(self, get_voice: Callable[[int], Optional[np.ndarray]],
               loops: int = 2, with_metronome: bool = False,
               click: Optional[np.ndarray] = None,
               accent: Optional[np.ndarray] = None) -> np.ndarray:
        sr = config.AUDIO_SR
        loop = self.loop_len
        total = int(loop * loops * sr) + sr  # tail room
        out = np.zeros(total, dtype=np.float32)

        with self._lock:
            hits = list(self.hits)

        for rep in range(loops):
            base = rep * loop
            for h in hits:
                buf = get_voice(h.pad)
                if buf is None:
                    continue
                start = int((base + h.t) * sr)
                end = min(start + len(buf), total)
                if start < total:
                    out[start:end] += buf[: end - start] * h.velocity

            if with_metronome and click is not None:
                n_beats = self.bars * self.beats_per_bar
                for b in range(n_beats):
                    snd = accent if (b % self.beats_per_bar == 0 and accent is not None) else click
                    start = int((base + b * self.beat_len) * sr)
                    end = min(start + len(snd), total)
                    if start < total:
                        out[start:end] += snd[: end - start] * 0.6

        peak = float(np.max(np.abs(out))) or 1.0
        if peak > 1.0:
            out /= peak
        return out

    def export_wav(self, get_voice: Callable[[int], Optional[np.ndarray]],
                   name: Optional[str] = None, loops: int = 2,
                   with_metronome: bool = False,
                   click: Optional[np.ndarray] = None,
                   accent: Optional[np.ndarray] = None) -> str:
        if name is None:
            name = time.strftime("take_%Y%m%d_%H%M%S.wav")
        if not name.endswith(".wav"):
            name += ".wav"
        path = os.path.join(config.EXPORT_DIR, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        audio = self.render(get_voice, loops=loops, with_metronome=with_metronome,
                            click=click, accent=accent)
        pcm = np.clip(audio, -1.0, 1.0)
        pcm16 = (pcm * 32767.0).astype(np.int16)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(config.AUDIO_SR)
            w.writeframes(pcm16.tobytes())
        return path
