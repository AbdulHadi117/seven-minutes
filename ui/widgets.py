"""Small reusable UI pieces: fonts, text helpers, button, text input, bar, typewriter, scene base."""
import math

import pygame

from config import settings as cfg

_render_cache = {}


def render(font, text, color):
    key = (id(font), text, color)
    img = _render_cache.get(key)
    if img is None:
        if len(_render_cache) > 2000:
            _render_cache.clear()
        img = font.render(text, True, color)
        _render_cache[key] = img
    return img


def draw_text(surf, font, text, color, pos, anchor="topleft"):
    if not text:
        return pygame.Rect(pos, (0, 0))
    img = render(font, text, color)
    rect = img.get_rect(**{anchor: pos})
    surf.blit(img, rect)
    return rect


def draw_panel(surf, rect, fill=cfg.COLOR_PANEL, border=cfg.COLOR_BORDER, radius=10):
    pygame.draw.rect(surf, fill, rect, border_radius=radius)
    pygame.draw.rect(surf, border, rect, 1, border_radius=radius)


def wrap_text(text, font, max_w):
    lines = []
    for para in str(text).split("\n"):
        cur = ""
        for word in para.split(" "):
            trial = word if not cur else cur + " " + word
            if font.size(trial)[0] <= max_w:
                cur = trial
                continue
            if cur:
                lines.append(cur)
                cur = ""
            while font.size(word)[0] > max_w and len(word) > 1:
                k = len(word)
                while k > 1 and font.size(word[:k])[0] > max_w:
                    k -= 1
                lines.append(word[:k])
                word = word[k:]
            cur = word
        lines.append(cur)
    return lines


def fmt_time(seconds):
    s = max(0, int(math.ceil(seconds)))
    return f"{s // 60}:{s % 60:02d}"


class Fonts:
    def __init__(self):
        self._c = {}

    def get(self, px, mono=False, bold=False):
        key = (px, mono, bold)
        if key not in self._c:
            self._c[key] = pygame.font.SysFont(cfg.FONT_MONO if mono else cfg.FONT_UI, px, bold=bold)
        return self._c[key]


class Scene:
    def __init__(self, app):
        self.app = app

    def on_enter(self): pass
    def on_exit(self): pass
    def handle(self, event): pass
    def update(self, dt): pass
    def draw(self, surf): pass


class Button:
    def __init__(self, label, on_click):
        self.label = label
        self.on_click = on_click
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.hover = False

    def draw(self, surf, font, selected=False):
        hot = self.hover or selected
        pygame.draw.rect(surf, cfg.COLOR_BTN_HOT if hot else cfg.COLOR_BTN, self.rect, border_radius=8)
        pygame.draw.rect(surf, cfg.COLOR_ACCENT if hot else cfg.COLOR_BORDER, self.rect, 2, border_radius=8)
        draw_text(surf, font, self.label, cfg.COLOR_TEXT, self.rect.center, "center")

    def handle(self, event):
        if event.type == pygame.MOUSEMOTION:
            self.hover = self.rect.collidepoint(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.rect.collidepoint(event.pos):
            self.on_click()
            return True
        return False


class TextInput:
    def __init__(self, max_chars):
        self.max_chars = max_chars
        self.text = ""
        self.cursor = 0

    def handle(self, event):
        """Returns the submitted string on Enter (may be ""), otherwise None."""
        if event.type == pygame.TEXTINPUT:
            room = self.max_chars - len(self.text)
            if room > 0:
                chunk = event.text[:room]
                self.text = self.text[:self.cursor] + chunk + self.text[self.cursor:]
                self.cursor += len(chunk)
        elif event.type == pygame.KEYDOWN:
            k = event.key
            if k in (pygame.K_RETURN, pygame.K_KP_ENTER):
                out = self.text
                self.text, self.cursor = "", 0
                return out
            if k == pygame.K_BACKSPACE and self.cursor > 0:
                self.text = self.text[:self.cursor - 1] + self.text[self.cursor:]
                self.cursor -= 1
            elif k == pygame.K_DELETE:
                self.text = self.text[:self.cursor] + self.text[self.cursor + 1:]
            elif k == pygame.K_LEFT:
                self.cursor = max(0, self.cursor - 1)
            elif k == pygame.K_RIGHT:
                self.cursor = min(len(self.text), self.cursor + 1)
            elif k == pygame.K_HOME:
                self.cursor = 0
            elif k == pygame.K_END:
                self.cursor = len(self.text)
        return None


class Typewriter:
    def __init__(self, text, cps):
        self.text = text
        self.cps = cps
        self.pos = 0.0 if cps > 0 else float(len(text))

    def update(self, dt):
        if self.pos < len(self.text):
            self.pos = min(float(len(self.text)), self.pos + self.cps * dt)

    def finish(self):
        self.pos = float(len(self.text))

    @property
    def visible(self):
        return self.text[:int(self.pos)]

    @property
    def done(self):
        return self.pos >= len(self.text)


class Bar:
    def __init__(self, value):
        self.shown = float(value)

    def update(self, target, dt):
        step = cfg.BAR_ANIM_SPEED * dt
        if abs(target - self.shown) <= step:
            self.shown = float(target)
        else:
            self.shown += step if target > self.shown else -step

    def draw(self, surf, rect, font, label, value, color, label_w, marker=None):
        bar = pygame.Rect(rect.x + label_w, rect.y, rect.w - label_w, rect.h)
        draw_text(surf, font, label, cfg.COLOR_MUTED, (rect.x, rect.centery), "midleft")
        pygame.draw.rect(surf, cfg.COLOR_BAR_BG, bar, border_radius=6)
        fill = bar.copy()
        fill.w = int(bar.w * max(0.0, min(100.0, self.shown)) / 100.0)
        if fill.w > 0:
            pygame.draw.rect(surf, color, fill, border_radius=6)
        pygame.draw.rect(surf, cfg.COLOR_BORDER, bar, 1, border_radius=6)
        if marker is not None:
            x = bar.x + int(bar.w * marker / 100.0)
            pygame.draw.line(surf, cfg.COLOR_TEXT, (x, bar.y - 2), (x, bar.bottom + 2), 2)
        draw_text(surf, font, str(int(round(value))), cfg.COLOR_TEXT, (bar.right - 8, bar.centery), "midright")