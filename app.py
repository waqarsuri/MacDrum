"""MacDrum app: connects to the sensor, classifies taps into pads, plays drums,
and records. Runs as your normal user (NOT under sudo).

    .venv/bin/python -m macdrum.app

The window is fully playable from the keyboard even with no sensor running, so
you can try it anywhere. Run the sensor in another terminal to drum on the
chassis itself.
"""
from __future__ import annotations

import argparse
import glob
import os
import time
from typing import List, Optional

import numpy as np

from . import config, synth
from .classifier import ZoneClassifier
from .kit import Kit, all_kits
from .mixer import Mixer
from .net import SensorClient
from .recorder import Recorder

# Accept a chassis tap's predicted pad only above this confidence; below it the
# hit still plays the best guess but is flagged in the UI.
MIN_CONFIDENCE = 0.0


class MacDrumApp:
    def __init__(self, accept_conf: float = MIN_CONFIDENCE):
        config.ensure_dirs()
        self.voicebank = synth.VoiceBank()
        self.click = synth.metronome_click(1000.0)
        self.accent = synth.metronome_click(1500.0)
        self.mixer = Mixer()
        self.kits: List[Kit] = all_kits()
        self.kit_idx = 0
        self.classifier = ZoneClassifier()
        self.classifier.load()
        self.recorder = Recorder()
        self.recorder.on_trigger = self._scheduled_trigger
        self.recorder.on_metronome = self._metronome_tick
        self.sensor = SensorClient()
        self.accept_conf = accept_conf

        # UI / runtime state
        self.running = True
        self.training = False
        self.train_pad: Optional[int] = None
        self.train_counts = {}
        self._flash = {}          # pad_idx -> (time, velocity)
        self.last_velocity = 0.0
        self.last_conf = 0.0
        self.last_pad_name = "-"
        self.status_msg = "Press T to train zones, or play with the keyboard."
        self.status_until = time.time() + 6

    # --- kit helpers ---
    @property
    def kit(self) -> Kit:
        return self.kits[self.kit_idx]

    def get_voice(self, pad_idx: int) -> Optional[np.ndarray]:
        if pad_idx < 0 or pad_idx >= len(self.kit.pads):
            return None
        pad = self.kit.pads[pad_idx]
        return self.voicebank.get(pad.voice) * pad.gain

    # --- sound triggering ---
    def play_pad(self, pad_idx: int, velocity: float, record: bool = True) -> None:
        if pad_idx < 0 or pad_idx >= len(self.kit.pads):
            return
        pad = self.kit.pads[pad_idx]
        gain = (0.3 + 0.7 * max(0.0, min(1.0, velocity))) * pad.gain
        self.mixer.trigger(self.voicebank.get(pad.voice), gain=gain)
        self._flash[pad_idx] = (time.time(), velocity)
        self.last_velocity = velocity
        self.last_pad_name = pad.name
        if record:
            self.recorder.add_live_hit(pad_idx, velocity)

    def _scheduled_trigger(self, pad_idx: int, velocity: float) -> None:
        self.play_pad(pad_idx, velocity, record=False)

    def _metronome_tick(self, accent: bool) -> None:
        self.mixer.trigger(self.accent if accent else self.click, gain=0.6)

    # --- incoming sensor taps ---
    def _handle_tap(self, ev: dict) -> None:
        features = ev.get("features", [])
        velocity = float(ev.get("vel", 0.5))
        if self.training and self.train_pad is not None:
            self.classifier.add(features, self.train_pad)
            self.train_counts[self.train_pad] = \
                self.train_counts.get(self.train_pad, 0) + 1
            self._flash[self.train_pad] = (time.time(), velocity)
            self._set_status(
                f"Trained '{self.kit.pads[self.train_pad].name}': "
                f"{self.train_counts[self.train_pad]} samples")
            return
        pad, conf = self.classifier.classify(features)
        if pad is None:
            pad = 0  # untrained fallback
            conf = 0.0
            self._set_status("Zones not trained yet - press T to train.")
        self.last_conf = conf
        self.play_pad(pad, velocity, record=True)

    def _set_status(self, msg: str, secs: float = 4.0) -> None:
        self.status_msg = msg
        self.status_until = time.time() + secs

    # --- patterns / export ---
    def export(self) -> None:
        path = self.recorder.export_wav(
            self.get_voice, loops=2, with_metronome=self.recorder.metronome_on,
            click=self.click, accent=self.accent)
        self._set_status(f"Exported WAV -> {path}", 6)

    def save_pattern(self) -> None:
        name = time.strftime("pattern_%Y%m%d_%H%M%S")
        path = self.recorder.save(name)
        self._set_status(f"Saved pattern -> {path}", 6)

    def load_latest_pattern(self) -> None:
        files = sorted(glob.glob(os.path.join(config.PATTERN_DIR, "*.json")))
        if not files:
            self._set_status("No saved patterns found.")
            return
        self.recorder.load(files[-1])
        self._set_status(f"Loaded {os.path.basename(files[-1])}", 5)

    def cycle_quantize(self) -> None:
        order = [0, 4, 2, 3, 8]
        cur = order.index(self.recorder.quantize_div) if \
            self.recorder.quantize_div in order else 0
        self.recorder.quantize_div = order[(cur + 1) % len(order)]
        if self.recorder.quantize_div:
            self.recorder.apply_quantize()
        label = "off" if self.recorder.quantize_div == 0 \
            else f"1/{self.recorder.quantize_div} beat"
        self._set_status(f"Quantize: {label}")

    def toggle_training(self) -> None:
        self.training = not self.training
        if self.training:
            self.train_pad = None
            self._set_status("TRAINING: press 1-8 to pick a pad, tap that spot "
                             "several times. ESC/T to finish.", 8)
        else:
            self.train_pad = None
            self.classifier.save()
            self._set_status("Zones saved.", 5)

    # --- main loop ---
    def run(self) -> None:
        import pygame
        from . import ui

        pygame.init()
        pygame.display.set_caption("MacDrum")
        screen = pygame.display.set_mode((ui.WIDTH, ui.HEIGHT))
        clock = pygame.time.Clock()
        renderer = ui.Renderer(screen)

        self.mixer.start()
        self.sensor.start()

        key_to_pad = {}

        def rebuild_keymap():
            key_to_pad.clear()
            for i, pad in enumerate(self.kit.pads):
                key_to_pad[pad.key] = i
        rebuild_keymap()

        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    self._on_keydown(event, pygame, key_to_pad, rebuild_keymap)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    idx = renderer.pad_at(event.pos, len(self.kit.pads))
                    if idx is not None:
                        if self.training:
                            self._select_train_pad(idx)
                        else:
                            self.play_pad(idx, 0.85, record=True)
                    else:
                        control = renderer.control_at(event.pos)
                        if control:
                            self._on_control_click(control)

            # drain sensor taps
            drained = 0
            while drained < 64:
                try:
                    ev = self.sensor.events.get_nowait()
                except Exception:
                    break
                self._handle_tap(ev)
                drained += 1

            renderer.draw(self)
            pygame.display.flip()
            clock.tick(60)

        self.shutdown()
        pygame.quit()

    def _select_train_pad(self, idx: int) -> None:
        self.train_pad = idx
        self.train_counts.setdefault(idx, 0)
        self._set_status(f"Training '{self.kit.pads[idx].name}' - tap that spot "
                         f"on the chassis now.", 8)

    def _on_keydown(self, event, pygame, key_to_pad, rebuild_keymap) -> None:
        ch = event.unicode.lower() if event.unicode else ""

        if event.key == pygame.K_ESCAPE:
            if self.training:
                self.toggle_training()
            else:
                self.running = False
            return

        # number keys 1-8: select pad in training, else trigger
        if event.key in range(pygame.K_1, pygame.K_8 + 1):
            idx = event.key - pygame.K_1
            if idx < len(self.kit.pads):
                if self.training:
                    self._select_train_pad(idx)
                else:
                    self.play_pad(idx, 0.85, record=True)
            return

        # transport / controls (chosen to avoid pad letters f j d k s l a ;)
        if event.key == pygame.K_r:
            on = self.recorder.toggle_record()
            self._set_status("Recording..." if on else "Record stopped.")
            return
        if event.key == pygame.K_SPACE:
            if self.recorder.playing:
                self.recorder.stop_transport()
                self._set_status("Stopped.")
            else:
                self.recorder.start_transport()
                self._set_status("Playing loop.")
            return
        if event.key == pygame.K_m:
            self.recorder.metronome_on = not self.recorder.metronome_on
            self._set_status(f"Metronome {'on' if self.recorder.metronome_on else 'off'}.")
            return
        if event.key == pygame.K_t:
            self.toggle_training()
            return
        if event.key == pygame.K_q:
            self.cycle_quantize()
            return
        if event.key == pygame.K_e:
            self.export()
            return
        if event.key == pygame.K_w:
            self.save_pattern()
            return
        if event.key == pygame.K_o:
            self.load_latest_pattern()
            return
        if event.key == pygame.K_x:
            self.recorder.clear()
            self._set_status("Cleared recording.")
            return
        if event.key == pygame.K_z:
            self.recorder.undo_last()
            self._set_status("Undid last hit.")
            return
        if event.key == pygame.K_TAB:
            self.kit_idx = (self.kit_idx + 1) % len(self.kits)
            rebuild_keymap()
            self._set_status(f"Kit: {self.kit.name}")
            return
        if event.key == pygame.K_LEFTBRACKET:
            self.recorder.bpm = max(40, self.recorder.bpm - 5)
            self._set_status(f"BPM {self.recorder.bpm:.0f}")
            return
        if event.key == pygame.K_RIGHTBRACKET:
            self.recorder.bpm = min(240, self.recorder.bpm + 5)
            self._set_status(f"BPM {self.recorder.bpm:.0f}")
            return
        if event.key == pygame.K_c:
            self.classifier.clear()
            self.train_counts.clear()
            self._set_status("Cleared trained zones.")
            return

        # pad letter keys
        if ch in key_to_pad and not self.training:
            self.play_pad(key_to_pad[ch], 0.85, record=True)

    def _on_control_click(self, control: str) -> None:
        if control == "rec":
            on = self.recorder.toggle_record()
            self._set_status("Recording..." if on else "Record stopped.")
        elif control == "play":
            if self.recorder.playing:
                self.recorder.stop_transport()
                self._set_status("Stopped.")
            else:
                self.recorder.start_transport()
                self._set_status("Playing loop.")
        elif control == "metro":
            self.recorder.metronome_on = not self.recorder.metronome_on
            self._set_status(f"Metronome {'on' if self.recorder.metronome_on else 'off'}.")
        elif control == "train":
            self.toggle_training()
        elif control == "export":
            self.export()
        elif control == "save":
            self.save_pattern()
        elif control == "load":
            self.load_latest_pattern()
        elif control == "clear":
            self.recorder.clear()
            self._set_status("Cleared recording.")

    def shutdown(self) -> None:
        self.recorder.stop_transport()
        self.sensor.stop()
        self.mixer.stop()
        if self.classifier.trained:
            self.classifier.save()


def main(argv: Optional[list] = None) -> None:
    p = argparse.ArgumentParser(description="MacDrum app (UI + audio)")
    p.add_argument("--self-test", action="store_true",
                   help="run headless logic checks and exit")
    args = p.parse_args(argv)
    if args.self_test:
        from .selftest import run_self_test
        run_self_test()
        return
    MacDrumApp().run()


if __name__ == "__main__":
    main()
