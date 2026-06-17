"""Shared configuration constants for MacDrum."""
from __future__ import annotations

import os

# --- Networking (sensor <-> app) ---
HOST = os.environ.get("MACDRUM_HOST", "127.0.0.1")
PORT = int(os.environ.get("MACDRUM_PORT", "50573"))

# --- Audio ---
AUDIO_SR = 44100
BLOCKSIZE = 128          # frames per audio callback; small = low latency
MAX_POLYPHONY = 24

# --- Sensor / detection ---
# decimation=1 gives the full ~800 Hz IMU rate, best for crisp tap onsets.
IMU_DECIMATION = 1
# A tap is registered when dynamic-acceleration magnitude (gravity removed)
# crosses this many g. Tune in the sensor with --threshold.
TAP_THRESHOLD_G = 0.06
# Minimum seconds between two taps (debounce).
TAP_DEBOUNCE_S = 0.06
# Window captured around each tap for feature extraction.
TAP_WINDOW_PRE_S = 0.004
TAP_WINDOW_POST_S = 0.035
# Reference magnitude (g) that maps to full velocity (1.0).
VELOCITY_REF_G = 1.2

FEATURE_LEN = 12

# --- Files ---
DATA_DIR = os.path.join(os.path.expanduser("~"), ".macdrum")
ZONES_PATH = os.path.join(DATA_DIR, "zones.npz")
PATTERN_DIR = os.path.join(DATA_DIR, "patterns")
EXPORT_DIR = os.path.join(DATA_DIR, "exports")

# How many taps to capture per pad while training a zone.
TRAIN_SAMPLES_PER_PAD = 8


def ensure_dirs() -> None:
    for d in (DATA_DIR, PATTERN_DIR, EXPORT_DIR):
        os.makedirs(d, exist_ok=True)
