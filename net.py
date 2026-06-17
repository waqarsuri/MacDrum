"""Background client that connects to the sensor process and queues tap events.

Auto-reconnects so you can start the app first and the sensor later (or restart
the sensor) without restarting the app.
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Dict

from . import config, protocol


class SensorClient:
    def __init__(self, host: str = config.HOST, port: int = config.PORT):
        self.host = host
        self.port = port
        self.events: "queue.Queue[Dict]" = queue.Queue()
        self.connected = False
        self.source = "-"
        self.rate = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                sock = protocol.connect(self.host, self.port, timeout=1.0)
            except (OSError, ConnectionRefusedError):
                self.connected = False
                time.sleep(1.0)
                continue
            self.connected = True
            try:
                reader = protocol.LineReader(sock)
                for ev in reader:
                    if self._stop.is_set():
                        break
                    t = ev.get("type")
                    if t == "hello":
                        self.source = ev.get("source", "-")
                        self.rate = float(ev.get("rate", 0.0))
                    elif t == "tap":
                        self.events.put(ev)
            except (OSError, StopIteration):
                pass
            finally:
                self.connected = False
                try:
                    sock.close()
                except OSError:
                    pass
            time.sleep(0.5)
