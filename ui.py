"""Pygame rendering for MacDrum. Stateless-ish: draw(app) reads app state."""
from __future__ import annotations

import time
from typing import List, Optional, Tuple

WIDTH = 920
HEIGHT = 640

TOP_H = 84
BOTTOM_H = 96
PAD_COLS = 4
PAD_MARGIN = 14
FLASH_MS = 180.0

BG = (18, 18, 24)
PANEL = (30, 30, 40)
TEXT = (230, 230, 240)
DIM = (140, 140, 155)
GREEN = (60, 220, 120)
RED = (235, 64, 80)


def _pad_rows(n: int) -> int:
    return max(1, (n + PAD_COLS - 1) // PAD_COLS)


def _pad_rects(n: int) -> List[Tuple[int, int, int, int]]:
    rows = _pad_rows(n)
    area_x = PAD_MARGIN
    area_y = TOP_H + PAD_MARGIN
    area_w = WIDTH - 2 * PAD_MARGIN
    area_h = HEIGHT - TOP_H - BOTTOM_H - 2 * PAD_MARGIN
    cell_w = (area_w - (PAD_COLS - 1) * PAD_MARGIN) // PAD_COLS
    cell_h = (area_h - (rows - 1) * PAD_MARGIN) // rows
    rects = []
    for i in range(n):
        r, c = divmod(i, PAD_COLS)
        x = area_x + c * (cell_w + PAD_MARGIN)
        y = area_y + r * (cell_h + PAD_MARGIN)
        rects.append((x, y, cell_w, cell_h))
    return rects


class Renderer:
    def __init__(self, screen):
        import pygame
        self.pg = pygame
        self.screen = screen
        self.control_rects = {}
        self.font_xl = pygame.font.SysFont("Menlo,Monaco,monospace", 30, bold=True)
        self.font_lg = pygame.font.SysFont("Menlo,Monaco,monospace", 22, bold=True)
        self.font_md = pygame.font.SysFont("Menlo,Monaco,monospace", 17)
        self.font_sm = pygame.font.SysFont("Menlo,Monaco,monospace", 14)

    def pad_at(self, pos, n: int) -> Optional[int]:
        x, y = pos
        for i, (rx, ry, rw, rh) in enumerate(_pad_rects(n)):
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                return i
        return None

    def control_at(self, pos) -> Optional[str]:
        x, y = pos
        for name, (rx, ry, rw, rh) in self.control_rects.items():
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                return name
        return None

    def _text(self, s, font, color, x, y, center=False):
        surf = font.render(s, True, color)
        rect = surf.get_rect()
        if center:
            rect.center = (x, y)
        else:
            rect.topleft = (x, y)
        self.screen.blit(surf, rect)

    def draw(self, app) -> None:
        pg = self.pg
        self.screen.fill(BG)
        self._draw_top(app)
        self._draw_pads(app)
        self._draw_bottom(app)

    def _draw_top(self, app) -> None:
        pg = self.pg
        pg.draw.rect(self.screen, PANEL, (0, 0, WIDTH, TOP_H))
        self._text("MacDrum", self.font_xl, TEXT, 16, 10)

        # sensor status dot
        connected = app.sensor.connected
        dot = GREEN if connected else DIM
        pg.draw.circle(self.screen, dot, (210, 24), 8)
        src = app.sensor.source if connected else "keyboard-only"
        rate = f" {app.sensor.rate:.0f}Hz" if (connected and app.sensor.rate) else ""
        self._text(f"sensor: {src}{rate}", self.font_sm, DIM, 226, 16)

        zones = "trained" if app.classifier.trained else "untrained"
        self._text(f"zones: {zones} ({app.classifier.count()})",
                   self.font_sm, DIM, 226, 36)

        # transport info (right side)
        rx = WIDTH - 16
        bpm = f"{app.recorder.bpm:.0f} BPM"
        qd = app.recorder.quantize_div
        q = "Q:off" if qd == 0 else f"Q:1/{qd}"
        kit = f"Kit: {app.kit.name}"
        self._text(kit, self.font_md, TEXT, rx - 200, 10)
        self._text(f"{bpm}   {q}", self.font_md, DIM, rx - 200, 34)

        # REC / PLAY / MET badges
        bx = WIDTH - 250
        if app.recorder.recording and int(time.time() * 2) % 2 == 0:
            self._text("REC", self.font_lg, RED, bx, 52)
        if app.recorder.playing:
            self._text("PLAY", self.font_sm, GREEN, bx + 64, 58)
        if app.recorder.metronome_on:
            self._text("MET", self.font_sm, (235, 195, 52), bx + 130, 58)

        # transport position bar
        loop = app.recorder.loop_len or 1.0
        frac = (app.recorder.pos / loop) if app.recorder.playing else 0.0
        pg.draw.rect(self.screen, (50, 50, 64), (16, TOP_H - 10, 180, 5))
        pg.draw.rect(self.screen, GREEN, (16, TOP_H - 10, int(180 * frac), 5))

    def _draw_pads(self, app) -> None:
        pg = self.pg
        pads = app.kit.pads
        rects = _pad_rects(len(pads))
        now = time.time()
        for i, (pad, rect) in enumerate(zip(pads, rects)):
            base = pad.color
            flash = 0.0
            if i in app._flash:
                ft, fv = app._flash[i]
                age = (now - ft) * 1000.0
                if age < FLASH_MS:
                    flash = (1.0 - age / FLASH_MS) * (0.4 + 0.6 * fv)
            col = tuple(min(255, int(c * (0.4 + 0.6 * flash) + 40 * flash))
                        for c in base)
            pg.draw.rect(self.screen, col, rect, border_radius=12)

            selected = app.training and app.train_pad == i
            border = (255, 255, 255) if selected else (60, 60, 76)
            pg.draw.rect(self.screen, border, rect, width=3 if selected else 2,
                         border_radius=12)

            x, y, w, h = rect
            self._text(pad.name, self.font_lg, TEXT, x + w // 2, y + h // 2 - 14,
                       center=True)
            self._text(f"[{pad.key}]  ({i + 1})", self.font_sm, (20, 20, 28),
                       x + w // 2, y + h // 2 + 16, center=True)
            if app.training:
                cnt = app.train_counts.get(i, 0)
                self._text(f"{cnt} taps", self.font_sm, (15, 15, 22),
                           x + w // 2, y + h - 18, center=True)

    def _draw_bottom(self, app) -> None:
        pg = self.pg
        y0 = HEIGHT - BOTTOM_H
        pg.draw.rect(self.screen, PANEL, (0, y0, WIDTH, BOTTOM_H))
        self.control_rects = {}

        # velocity meter
        self._text("vel", self.font_sm, DIM, 16, y0 + 12)
        pg.draw.rect(self.screen, (50, 50, 64), (52, y0 + 12, 200, 12))
        pg.draw.rect(self.screen, GREEN,
                     (52, y0 + 12, int(200 * app.last_velocity), 12))
        if app.classifier.trained:
            self._text(f"conf {app.last_conf:.2f}  last: {app.last_pad_name}",
                       self.font_sm, DIM, 270, y0 + 10)

        # status line
        msg = app.status_msg if time.time() < app.status_until else ""
        if msg:
            self._text(msg, self.font_md, (235, 215, 120), 16, y0 + 34)

        # clickable transport/actions (so recording can be toggled with mouse)
        specs = [
            ("rec", "REC", app.recorder.recording, RED),
            ("play", "PLAY", app.recorder.playing, GREEN),
            ("metro", "MET", app.recorder.metronome_on, (235, 195, 52)),
            ("train", "TRAIN", app.training, (180, 120, 255)),
            ("export", "EXPORT", False, (120, 200, 255)),
            ("save", "SAVE", False, (120, 200, 255)),
            ("load", "LOAD", False, (120, 200, 255)),
            ("clear", "CLEAR", False, (210, 120, 120)),
        ]
        bx = WIDTH - 390
        by = y0 + 8
        bw = 86
        bh = 24
        gap = 8
        for i, (name, label, active, on_col) in enumerate(specs):
            x = bx + (i % 4) * (bw + gap)
            y = by + (i // 4) * (bh + 6)
            rect = (x, y, bw, bh)
            self.control_rects[name] = rect
            fill = on_col if active else (56, 56, 72)
            border = (220, 220, 235) if active else (90, 90, 112)
            pg.draw.rect(self.screen, fill, rect, border_radius=8)
            pg.draw.rect(self.screen, border, rect, width=1, border_radius=8)
            self._text(label, self.font_sm, (15, 15, 24), x + bw // 2, y + bh // 2, center=True)

        help1 = "keys: pads f d s a / j k l ;   1-8 pads   TAB kit"
        help2 = ("R rec  SPACE play  M metro  Q quant  E export  "
                 "W save  O load  X clear  Z undo  T train  [ ] bpm")
        self._text(help1, self.font_sm, DIM, 16, y0 + 58)
        self._text(help2, self.font_sm, DIM, 16, y0 + 76)
