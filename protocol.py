"""Newline-delimited JSON protocol over a localhost TCP socket.

The sensor process is the server; the app connects as a client and reads a
stream of one-JSON-object-per-line events.

Event shapes
------------
{"type": "hello", "rate": 812.5, "source": "imu"}
{"type": "tap", "t": 12.345, "vel": 0.73, "mag": 0.88, "features": [...]}
{"type": "bye"}
"""
from __future__ import annotations

import json
import socket
from typing import Dict, Iterator, Optional


def encode(event: Dict) -> bytes:
    return (json.dumps(event, separators=(",", ":")) + "\n").encode("utf-8")


class LineReader:
    """Buffered reader that yields decoded JSON objects from a socket."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self._buf = b""

    def __iter__(self) -> Iterator[Dict]:
        return self

    def __next__(self) -> Dict:
        while b"\n" not in self._buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise StopIteration
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        line = line.strip()
        if not line:
            return {"type": "noop"}
        try:
            return json.loads(line.decode("utf-8"))
        except json.JSONDecodeError:
            return {"type": "noop"}


def connect(host: str, port: int, timeout: Optional[float] = 2.0) -> socket.socket:
    sock = socket.create_connection((host, port), timeout=timeout)
    sock.settimeout(None)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock
