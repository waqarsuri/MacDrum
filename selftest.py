"""Headless logic checks. Run with: python -m macdrum.app --self-test"""
from __future__ import annotations

import os
import tempfile

import numpy as np

from . import config, synth
from .classifier import ZoneClassifier
from .detector import TapDetector
from .mixer import Mixer
from .recorder import Recorder


def _check(name: str, cond: bool) -> None:
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}")
    if not cond:
        raise AssertionError(name)


def test_synth() -> None:
    print("synth:")
    vb = synth.VoiceBank()
    for n in vb.names():
        buf = vb.get(n)
        _check(f"{n} rendered, finite, in range",
               buf.size > 0 and np.all(np.isfinite(buf))
               and float(np.max(np.abs(buf))) <= 1.0001)


def test_detector() -> None:
    print("detector:")
    sr = 800.0
    dt = 1.0 / sr
    det = TapDetector(threshold_g=0.06, debounce_s=0.06)
    taps = []
    n = int(sr * 2.0)
    spike_at = {int(sr * s) for s in (0.4, 0.8, 1.2, 1.6)}
    rng = np.random.default_rng(0)
    for i in range(n):
        t = i * dt
        x, y, z = 0.0, 0.0, 1.0
        x += rng.normal(0, 0.005)
        y += rng.normal(0, 0.005)
        if i in spike_at:
            z += 0.9  # sharp impact
        elif any(0 < i - s < 8 for s in spike_at):
            z += 0.3
        tap = det.process(t, x, y, z)
        if tap:
            taps.append(tap)
    _check(f"detected ~4 taps (got {len(taps)})", 3 <= len(taps) <= 5)
    if taps:
        _check("feature vector length",
               len(taps[0].features) == config.FEATURE_LEN)
        _check("velocity in 0..1", all(0 <= t.velocity <= 1 for t in taps))


def test_classifier() -> None:
    print("classifier:")
    clf = ZoneClassifier(k=3)
    rng = np.random.default_rng(1)

    def sample(center):
        return list(np.array(center) + rng.normal(0, 0.05, config.FEATURE_LEN))

    centers = {
        0: np.linspace(0.0, 1.0, config.FEATURE_LEN),
        1: np.linspace(1.0, 0.0, config.FEATURE_LEN),
        2: np.ones(config.FEATURE_LEN) * 0.5,
    }
    for label, c in centers.items():
        for _ in range(8):
            clf.add(sample(c), label)
    correct = 0
    trials = 30
    for _ in range(trials):
        label = int(rng.integers(0, 3))
        pred, conf = clf.classify(sample(centers[label]))
        correct += (pred == label)
    _check(f"classification accuracy {correct}/{trials}", correct >= 27)

    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "z.npz")
        clf.save(p)
        clf2 = ZoneClassifier()
        _check("save/load round-trip", clf2.load(p) and clf2.count() == clf.count())


def test_mixer_offline() -> None:
    print("mixer (offline callback):")
    mx = Mixer(blocksize=128)
    buf = np.ones(64, dtype=np.float32) * 0.5
    mx.trigger(buf, gain=1.0)
    mx.trigger(buf, gain=1.0)  # polyphony
    out = np.zeros((128, 1), dtype=np.float32)
    mx._callback(out, 128, None, None)
    _check("mixed output non-zero", float(np.max(np.abs(out))) > 0)
    _check("output clipped to [-1,1]", float(np.max(np.abs(out))) <= 1.0)
    out2 = np.zeros((128, 1), dtype=np.float32)
    mx._callback(out2, 128, None, None)
    _check("voices finished after buffer consumed", float(np.max(np.abs(out2))) == 0)


def test_recorder_export() -> None:
    print("recorder / export:")
    from .recorder import Hit
    vb = synth.VoiceBank()
    rec = Recorder(bpm=120, bars=1)
    rec.hits = [Hit(0.0, 0, 1.0), Hit(0.25, 1, 0.8), Hit(0.5, 0, 0.9),
                Hit(0.75, 1, 0.7)]

    def get_voice(p):
        return vb.get("kick") if p == 0 else vb.get("snare")

    audio = rec.render(get_voice, loops=2)
    _check("render produced audio", audio.size > 0 and np.all(np.isfinite(audio)))
    with tempfile.TemporaryDirectory() as d:
        old = config.EXPORT_DIR
        try:
            config.EXPORT_DIR = d
            path = rec.export_wav(get_voice, name="t.wav", loops=1)
            _check("wav written", os.path.exists(path) and os.path.getsize(path) > 1000)
        finally:
            config.EXPORT_DIR = old

    # quantize
    rec.bpm = 120
    rec.quantize_div = 4
    rec.hits = [Hit(0.13, 0, 1.0)]
    rec.apply_quantize()
    grid = (60.0 / 120.0) / 4
    _check("quantize snaps to grid",
           abs(rec.hits[0].t - round(rec.hits[0].t / grid) * grid) < 1e-9)


def test_macimu_mock() -> None:
    print("macimu mock (no root):")
    try:
        import macimu
    except Exception as e:  # pragma: no cover
        print(f"  [SKIP] macimu not importable: {e}")
        return
    imu = macimu.IMU.mock(duration=2, rate=200, noise=0.02)
    imu.start()
    import time
    time.sleep(0.3)
    got = 0
    for _ in range(20):
        got += len(imu.read_accel_timed())
        time.sleep(0.02)
    imu.stop()
    _check(f"mock IMU produced samples ({got})", got > 0)


def run_self_test() -> None:
    print("=== MacDrum self-test ===")
    test_synth()
    test_detector()
    test_classifier()
    test_mixer_offline()
    test_recorder_export()
    test_macimu_mock()
    print("=== all checks passed ===")


if __name__ == "__main__":
    run_self_test()
