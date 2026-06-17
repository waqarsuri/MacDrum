"""Privileged sensor process.

Reads the MacBook IMU at high rate (needs sudo), detects taps on the chassis,
and streams tap events as newline-delimited JSON over a localhost TCP socket.

Run it (in its own terminal):

    sudo .venv/bin/python -m macdrum.sensor

Useful flags:
    --threshold 0.05     lower = more sensitive
    --mock               synthetic IMU, no root needed (for testing the app)
    --replay FILE.csv    replay a recording captured with macimu
    --print              also print taps to stderr so you can see hits land
"""
from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
from typing import Optional

from . import config, protocol
from .detector import TapDetector


def _log(*args) -> None:
    print(*args, file=sys.stderr, flush=True)


def _make_imu(args):
    import macimu

    if args.mock:
        _log("[sensor] using MOCK IMU (synthetic data, no root)")
        return macimu.IMU.mock(duration=86400, rate=200, noise=0.02), "mock"
    if args.replay:
        _log(f"[sensor] replaying recording: {args.replay}")
        return macimu.IMU.from_recording(args.replay), "replay"

    if not macimu.check_available():
        _log("[sensor] WARNING: lid/IMU sensor not reported available. "
             "Are you on Apple Silicon and running with sudo?")
    imu = macimu.IMU(accel=True, gyro=False, decimation=config.IMU_DECIMATION)
    return imu, "imu"


def _serve_one(server: socket.socket) -> socket.socket:
    _log(f"[sensor] waiting for app to connect on {config.HOST}:{config.PORT} ...")
    conn, addr = server.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    _log(f"[sensor] app connected from {addr}")
    return conn


def run(args) -> None:
    detector = TapDetector(threshold_g=args.threshold, debounce_s=args.debounce)

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((config.HOST, config.PORT))
    server.listen(1)

    imu, source = _make_imu(args)
    imu.start()
    time.sleep(0.3)
    try:
        rate = float(imu.effective_sample_rate or 0.0)
    except Exception:
        rate = 0.0
    _log(f"[sensor] IMU started (source={source}, ~{rate:.0f} Hz). "
         f"threshold={args.threshold} g")

    tap_count = 0
    try:
        while True:
            conn = _serve_one(server)
            detector.reset_baseline()
            try:
                conn.sendall(protocol.encode(
                    {"type": "hello", "rate": rate, "source": source}))
                while True:
                    samples = imu.read_accel_timed()
                    if not samples:
                        time.sleep(0.002)
                        continue
                    for s in samples:
                        tap = detector.process(s.t, s.x, s.y, s.z)
                        if tap is not None:
                            tap_count += 1
                            if args.print:
                                _log(f"[sensor] tap #{tap_count} "
                                     f"vel={tap.velocity:.2f} mag={tap.mag:.3f}")
                            conn.sendall(protocol.encode({
                                "type": "tap",
                                "t": round(tap.t, 6),
                                "vel": round(tap.velocity, 4),
                                "mag": round(tap.mag, 4),
                                "features": [round(f, 5) for f in tap.features],
                            }))
            except (BrokenPipeError, ConnectionResetError, OSError):
                _log("[sensor] app disconnected; waiting for a new connection.")
            finally:
                try:
                    conn.close()
                except OSError:
                    pass
    except KeyboardInterrupt:
        _log("\n[sensor] shutting down.")
    finally:
        try:
            imu.stop()
        except Exception:
            pass
        server.close()


def main(argv: Optional[list] = None) -> None:
    p = argparse.ArgumentParser(description="MacDrum privileged sensor reader")
    p.add_argument("--threshold", type=float, default=config.TAP_THRESHOLD_G,
                   help="tap detection threshold in g (lower = more sensitive)")
    p.add_argument("--debounce", type=float, default=config.TAP_DEBOUNCE_S,
                   help="minimum seconds between taps")
    p.add_argument("--mock", action="store_true",
                   help="use synthetic IMU data (no root, for testing)")
    p.add_argument("--replay", type=str, default=None,
                   help="replay a macimu CSV recording instead of live sensor")
    p.add_argument("--print", action="store_true",
                   help="print detected taps to stderr")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
