"""Tap detection and feature extraction from a stream of accelerometer samples.

Fed one (t, x, y, z) sample at a time (values in g). When the dynamic
acceleration (gravity removed via a slow baseline) spikes past a threshold,
we capture a short window around the peak and turn it into:

  * a velocity (how hard the hit was), and
  * a fixed-length feature vector describing the *shape* of the impact, which
    differs depending on where on the chassis you tapped (the body resonates
    differently at the left palm rest vs. the lid vs. above the trackpad).

The feature vector is what the zone classifier learns from.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

from . import config


@dataclass
class Tap:
    t: float                 # timestamp of the peak (sensor seconds)
    velocity: float          # 0..1
    mag: float               # peak dynamic-accel magnitude (g)
    features: List[float]    # length config.FEATURE_LEN


class TapDetector:
    def __init__(
        self,
        threshold_g: float = config.TAP_THRESHOLD_G,
        debounce_s: float = config.TAP_DEBOUNCE_S,
        pre_s: float = config.TAP_WINDOW_PRE_S,
        post_s: float = config.TAP_WINDOW_POST_S,
        velocity_ref_g: float = config.VELOCITY_REF_G,
    ):
        self.threshold = threshold_g
        self.debounce = debounce_s
        self.pre_s = pre_s
        self.post_s = post_s
        self.vel_ref = velocity_ref_g

        # Slow gravity baseline (per axis) via exponential moving average.
        self._g = [0.0, 0.0, 0.0]
        self._g_init = False
        self._alpha = 0.02  # baseline tracking speed (slow)

        # Rolling history of recent (t, dx, dy, dz, mag) for pre-roll capture.
        self._hist: Deque[Tuple[float, float, float, float, float]] = deque(maxlen=256)

        self._last_tap_t = -1e9

        # Active capture state.
        self._capturing = False
        self._cap: List[Tuple[float, float, float, float, float]] = []
        self._cap_start_t = 0.0
        self._below_count = 0

    def reset_baseline(self) -> None:
        self._g_init = False

    def process(self, t: float, x: float, y: float, z: float) -> Optional[Tap]:
        # Update gravity baseline.
        if not self._g_init:
            self._g = [x, y, z]
            self._g_init = True
        else:
            a = self._alpha
            self._g[0] += a * (x - self._g[0])
            self._g[1] += a * (y - self._g[1])
            self._g[2] += a * (z - self._g[2])

        dx, dy, dz = x - self._g[0], y - self._g[1], z - self._g[2]
        mag = math.sqrt(dx * dx + dy * dy + dz * dz)
        rec = (t, dx, dy, dz, mag)
        self._hist.append(rec)

        if self._capturing:
            self._cap.append(rec)
            if mag < self.threshold * 0.5:
                self._below_count += 1
            else:
                self._below_count = 0
            window_done = (t - self._cap_start_t) >= self.post_s
            settled = self._below_count >= 3
            if window_done or settled:
                tap = self._finish_capture()
                self._capturing = False
                self._cap = []
                self._below_count = 0
                return tap
            return None

        # Not capturing: look for an onset.
        if mag >= self.threshold and (t - self._last_tap_t) >= self.debounce:
            self._last_tap_t = t
            self._capturing = True
            self._cap_start_t = t
            self._below_count = 0
            # Seed capture with a little pre-roll for attack shape.
            pre = [r for r in self._hist if (t - r[0]) <= self.pre_s]
            self._cap = list(pre) if pre else [rec]
        return None

    def _finish_capture(self) -> Optional[Tap]:
        cap = self._cap
        if not cap:
            return None

        mags = [r[4] for r in cap]
        peak_i = max(range(len(cap)), key=lambda i: mags[i])
        peak = cap[peak_i]
        peak_t, pdx, pdy, pdz, peak_mag = peak
        if peak_mag <= 0:
            return None

        t0 = cap[0][0]
        dur = max(cap[-1][0] - t0, 1e-4)
        rise = max(peak_t - t0, 0.0)
        decay = max(cap[-1][0] - peak_t, 0.0)

        # Peak impact direction (unit vector) -> where/how the body moved.
        ux, uy, uz = pdx / peak_mag, pdy / peak_mag, pdz / peak_mag

        # Mean absolute per-axis energy across the window.
        n = len(cap)
        max_axis = max(max(abs(r[1]), abs(r[2]), abs(r[3])) for r in cap) or 1.0
        mx = sum(abs(r[1]) for r in cap) / n / max_axis
        my = sum(abs(r[2]) for r in cap) / n / max_axis
        mz = sum(abs(r[3]) for r in cap) / n / max_axis

        # Magnitude texture: zero-crossing rate of the derivative.
        zc = 0
        for i in range(2, len(mags)):
            d1 = mags[i - 1] - mags[i - 2]
            d2 = mags[i] - mags[i - 1]
            if (d1 > 0) != (d2 > 0):
                zc += 1
        zcr = zc / max(n - 2, 1)

        # Spectral centroid of the magnitude window (resonance proxy, Hz).
        centroid = _spectral_centroid(mags, t0, cap[-1][0])

        # Attack sharpness: energy in first half vs second half of window.
        half = max(n // 2, 1)
        e_first = sum(m * m for m in mags[:half]) + 1e-9
        e_second = sum(m * m for m in mags[half:]) + 1e-9
        attack_ratio = e_first / (e_first + e_second)

        features = [
            peak_mag,
            rise * 1000.0,          # ms
            decay * 1000.0,         # ms
            ux, uy, uz,
            mx, my, mz,
            zcr,
            centroid,
            attack_ratio,
        ]
        # Pad/trim defensively to FEATURE_LEN.
        if len(features) < config.FEATURE_LEN:
            features += [0.0] * (config.FEATURE_LEN - len(features))
        features = features[: config.FEATURE_LEN]

        velocity = min(1.0, math.sqrt(peak_mag / self.vel_ref)) if peak_mag > 0 else 0.0
        return Tap(t=peak_t, velocity=velocity, mag=peak_mag, features=features)


def _spectral_centroid(mags: List[float], t0: float, t1: float) -> float:
    """Rough spectral centroid (Hz) of a short magnitude window via DFT."""
    n = len(mags)
    if n < 4:
        return 0.0
    dur = max(t1 - t0, 1e-4)
    fs = n / dur
    mean = sum(mags) / n
    sig = [m - mean for m in mags]
    half = n // 2
    num = 0.0
    den = 0.0
    for k in range(1, half):
        re = 0.0
        im = 0.0
        for i in range(n):
            ang = -2.0 * math.pi * k * i / n
            re += sig[i] * math.cos(ang)
            im += sig[i] * math.sin(ang)
        power = re * re + im * im
        freq = k * fs / n
        num += freq * power
        den += power
    return num / den if den > 0 else 0.0
