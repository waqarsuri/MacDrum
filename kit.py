"""Drum pads and kits.

A Pad is one playable zone of the instrument: it has a drum voice, a keyboard
key (for keyboard play / testing), a label, and a color for the UI. The zone
classifier maps a chassis tap to a pad index; keyboard keys trigger pads
directly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Pad:
    name: str
    voice: str
    key: str                     # single character key binding
    color: Tuple[int, int, int]
    gain: float = 1.0


@dataclass
class Kit:
    name: str
    pads: List[Pad]


def _kit_acoustic() -> Kit:
    return Kit("Acoustic", [
        Pad("Kick", "kick", "f", (235, 64, 52)),
        Pad("Snare", "snare", "j", (52, 152, 235)),
        Pad("Hi-Hat", "hihat_closed", "d", (235, 195, 52)),
        Pad("Open Hat", "hihat_open", "k", (235, 140, 52)),
        Pad("Tom Lo", "tom_low", "s", (140, 52, 235)),
        Pad("Tom Hi", "tom_high", "l", (52, 235, 140)),
        Pad("Clap", "clap", "a", (235, 52, 168)),
        Pad("Crash", "cymbal", ";", (180, 180, 200)),
    ])


def _kit_808() -> Kit:
    return Kit("808", [
        Pad("808 Kick", "kick", "f", (235, 64, 52)),
        Pad("Clap", "clap", "j", (52, 152, 235)),
        Pad("Hat", "hihat_closed", "d", (235, 195, 52)),
        Pad("Open Hat", "hihat_open", "k", (235, 140, 52)),
        Pad("Cowbell", "cowbell", "s", (140, 52, 235)),
        Pad("Tom", "tom_mid", "l", (52, 235, 140)),
        Pad("Rim", "rim", "a", (235, 52, 168)),
        Pad("Crash", "cymbal", ";", (180, 180, 200)),
    ])


def all_kits() -> List[Kit]:
    return [_kit_acoustic(), _kit_808()]
