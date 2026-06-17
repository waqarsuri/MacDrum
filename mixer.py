"""Low-latency polyphonic mixer built on sounddevice.

Voices are short numpy buffers. trigger() schedules one to play immediately at
a given gain. The audio callback sums all active voices into the output block.
Optionally captures the master output so a take can be exported to WAV exactly
as it sounded (including metronome).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from . import config


@dataclass
class _Voice:
    buf: np.ndarray
    pos: int
    gain: float


class Mixer:
    def __init__(self, sample_rate: int = config.AUDIO_SR,
                 blocksize: int = config.BLOCKSIZE,
                 max_polyphony: int = config.MAX_POLYPHONY):
        self.sr = sample_rate
        self.blocksize = blocksize
        self.max_poly = max_polyphony
        self._voices: List[_Voice] = []
        self._lock = threading.Lock()
        self._stream = None
        self.master_gain = 0.8

        # Master-output capture (for WAV export of a live take).
        self._capturing = False
        self._capture_chunks: List[np.ndarray] = []

    # --- lifecycle ---
    def start(self) -> None:
        import sounddevice as sd
        self._stream = sd.OutputStream(
            samplerate=self.sr,
            blocksize=self.blocksize,
            channels=1,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    # --- playback ---
    def trigger(self, buf: np.ndarray, gain: float = 1.0) -> None:
        if buf is None or len(buf) == 0:
            return
        with self._lock:
            if len(self._voices) >= self.max_poly:
                self._voices.pop(0)
            self._voices.append(_Voice(buf=buf, pos=0, gain=float(gain)))

    # --- capture ---
    def begin_capture(self) -> None:
        with self._lock:
            self._capture_chunks = []
            self._capturing = True

    def end_capture(self) -> np.ndarray:
        with self._lock:
            self._capturing = False
            if not self._capture_chunks:
                return np.zeros(0, dtype=np.float32)
            out = np.concatenate(self._capture_chunks)
            self._capture_chunks = []
            return out

    # --- audio callback ---
    def _callback(self, outdata, frames, time_info, status):  # noqa: ARG002
        out = np.zeros(frames, dtype=np.float32)
        with self._lock:
            still: List[_Voice] = []
            for v in self._voices:
                remaining = len(v.buf) - v.pos
                if remaining <= 0:
                    continue
                n = min(frames, remaining)
                out[:n] += v.buf[v.pos:v.pos + n] * v.gain
                v.pos += n
                if v.pos < len(v.buf):
                    still.append(v)
            self._voices = still
            capturing = self._capturing
        out *= self.master_gain
        np.clip(out, -1.0, 1.0, out=out)
        if capturing:
            with self._lock:
                self._capture_chunks.append(out.copy())
        outdata[:, 0] = out
