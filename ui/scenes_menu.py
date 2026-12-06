"""Loading, error, intro, menu, how-to-play and options scenes."""
import threading
import time
import traceback

import pygame

from config import settings as cfg
from ui.widgets import Button, Scene, draw_panel, draw_text, wrap_text

HOW_TO_PLAY = [
    "You are trapped in a room with Wesker. In 7:00 he launches the virus.",
    "Type free text and press Enter. Wesker reacts to what you mean, not to keywords.",
    "PATIENCE: if it reaches 0, Wesker attacks. It also drains over time, faster in later phases.",
    "EGO: feed his pride and get him talking about his past and his work. A high Ego loosens his tongue.",
    "To win, make Wesker slip the launch codes before time runs out.",
    "Demanding the codes will not work. Flattery alone will not work either.",
    "Repeating yourself, empty messages, gibberish and insults cost Patience.",
    "Backup may whisper hints over the radio. Wesker may interrupt you.",
    "Phases: Toying (0:00-2:00), Irritated (2:00-5:00), Desperate (5:00-7:00).",
    "Esc leaves the game. F3 shows or hides the debug panel.",
]


class LoadingScene(Scene):
    def on_enter(self):
        self.t = 0.0
        self.result = {"done": False}
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            from dialogue.replies import ReplyBank
            from nlp.pipeline import NlpPipeline
            pipe = NlpPipeline()
            pipe.warmup()
            self.result.update(pipeline=pipe, bank=ReplyBank())
        except Exception as exc:  # shown on the error screen, never swallowed
            self.result.update(error=exc, trace=traceback.format_exc())
        self.result["done"] = True

    def update(self, dt):
        self.t += dt
        if not (self.result["done"] and self.t >= cfg.LOADING_MIN_SECONDS):
            return
        if "error" in self.result:
            exc = self.result["error"]
            title = "A required model file is missing" if isinstance(exc, FileNotFoundError) else "Could not start the game"
            self.app.change(ErrorScene(self.app, title, f"{type(exc).__name__}: {exc}"))
            return
        self.app.pipeline = self.result["pipeline"]
        self.app.bank = self.result["bank"]
        if cfg.INTRO_VIDEO.exists():
            self.app.change(IntroScene(self.app))
        else:
            self.app.change(MenuScene(self.app))

    def draw(self, surf):
        s = self.app.scale
        w, h = surf.get_size()
        surf.fill(cfg.COLOR_BG)
        draw_text(surf, self.app.font(56, bold=True), "SEVEN MINUTES", cfg.COLOR_TEXT, (w // 2, h // 2 - int(40 * s)), "center")
        dots = "." * (int(self.t * 3) % 4)
        draw_text(surf, self.app.font(20), "Loading" + dots, cfg.COLOR_MUTED, (w // 2, h // 2 + int(20 * s)), "center")
        bw, bh = int(320 * s), int(6 * s)
        bar = pygame.Rect(0, 0, bw, bh)
        bar.center = (w // 2, h // 2 + int(60 * s))
        pygame.draw.rect(surf, cfg.COLOR_BAR_BG, bar, border_radius=3)
        seg = pygame.Rect(0, bar.y, bw // 4, bh)
        seg.x = bar.x + int((bw - seg.w) * (0.5 + 0.5 * __import__("math").sin(self.t * 3)))
        pygame.draw.rect(surf, cfg.COLOR_ACCENT, seg, border_radius=3)


class ErrorScene(Scene):
    def __init__(self, app, title, detail):
        super().__init__(app)
        self.title, self.detail = title, detail
        self.quit_btn = Button("Quit", self._quit)

    def _quit(self):
        self.app.running = False

    def handle(self, e):
        if e.type == pygame.KEYDOWN and e.key in (pygame.K_RETURN, pygame.K_ESCAPE):
            self._quit()
        self.quit_btn.handle(e)

    def draw(self, surf):
        s = self.app.scale
        w, h = surf.get_size()
        surf.fill(cfg.COLOR_BG)
        panel = pygame.Rect(0, 0, int(760 * s), int(360 * s))
        panel.center = (w // 2, h // 2)
        draw_panel(surf, panel)
        draw_text(surf, self.app.font(30, bold=True), self.title, cfg.COLOR_FURIOUS, (panel.x + int(28 * s), panel.y + int(24 * s)))
        font = self.app.font(17, mono=True)
        y = panel.y + int(84 * s)
        for ln in wrap_text(self.detail, font, panel.w - int(56 * s))[:8]:
            draw_text(surf, font, ln, cfg.COLOR_TEXT, (panel.x + int(28 * s), y))
            y += font.get_linesize()
        draw_text(surf, self.app.font(16), "Train the models first (see the README), then restart the game.",
                  cfg.COLOR_MUTED, (panel.x + int(28 * s), panel.bottom - int(110 * s)))
        self.quit_btn.rect = pygame.Rect(0, 0, int(160 * s), int(48 * s))
        self.quit_btn.rect.midbottom = (panel.centerx, panel.bottom - int(20 * s))
        self.quit_btn.draw(surf, self.app.font(20))


class IntroScene(Scene):
    """Plays assets/intro.mp4 through OpenCV with intro_audio.wav through pygame. Not skippable."""

    def on_enter(self):
        self.done = False
        self.cap = None
        self.sound = None
        self.start = None
        self.idx = 0
        self.frame = None
        self.dirty = False
        self.surface = None
        self.last_size = None
        try:
            import cv2
            self.cv2 = cv2
            cap = cv2.VideoCapture(str(cfg.INTRO_VIDEO))
            if not cap.isOpened():
                raise RuntimeError("cannot open intro video")
            fps = cap.get(cv2.CAP_PROP_FPS)
            self.fps = fps if fps and fps > 1 else 30.0
            self.cap = cap
        except Exception:
            self._finish()
            return
        if self.app.audio_ok and cfg.INTRO_AUDIO.exists():
            try:
                self.sound = pygame.mixer.Sound(str(cfg.INTRO_AUDIO))
                self.sound.set_volume(self.app.options.volume)
            except pygame.error:
                self.sound = None

    def _finish(self):
        if self.done:
            return
        self.done = True
        self.app.change(MenuScene(self.app))

    def on_exit(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.sound is not None:
            self.sound.stop()

    def update(self, dt):
        if self.done or self.cap is None:
            return
        if self.start is None:
            self.start = time.perf_counter()
            if self.sound is not None:
                self.sound.play()
        need = int((time.perf_counter() - self.start) * self.fps) + 1
        if need > self.idx:
            ok = True
            while self.idx < need:
                ok = self.cap.grab()
                self.idx += 1
                if not ok:
                    break
            if ok:
                ok, frame = self.cap.retrieve()
            if not ok:
                self._finish()
                return
            self.frame = frame
            self.dirty = True

    def draw(self, surf):
        surf.fill((0, 0, 0))
        if self.frame is None:
            return
        size = surf.get_size()
        if self.dirty or size != self.last_size:
            cv2 = self.cv2
            fh, fw = self.frame.shape[:2]
            k = min(size[0] / fw, size[1] / fh)
            nw, nh = max(1, int(fw * k)), max(1, int(fh * k))
            small = cv2.resize(self.frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            self.surface = pygame.image.frombytes(rgb.tobytes(), (nw, nh), "RGB")
            self.dirty = False
            self.last_size = size
        surf.blit(self.surface, self.surface.get_rect(center=(size[0] // 2, size[1] // 2)))


class MenuScene(Scene):
    def on_enter(self):
        from ui.game_scene import GameScene
        self.buttons = [
            Button("Play Game", lambda: self.app.change(GameScene(self.app))),
            Button("How to Play", lambda: self.app.change(HowToScene(self.app))),
            Button("Options", lambda: self.app.change(OptionsScene(self.app))),
        ]
        self.index = 0
        self.app.ensure_music(cfg.GAME_MUSIC)

    def handle(self, e):
        if e.type == pygame.KEYDOWN:
            if e.key in (pygame.K_UP, pygame.K_w):
                self.index = (self.index - 1) % len(self.buttons)
            elif e.key in (pygame.K_DOWN, pygame.K_s):
                self.index = (self.index + 1) % len(self.buttons)
            elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                self.buttons[self.index].on_click()
                return
        for i, b in enumerate(self.buttons):
            if b.handle(e):
                return
            if e.type == pygame.MOUSEMOTION and b.hover:
                self.index = i

    def draw(self, surf):
        s = self.app.scale
        w, h = surf.get_size()
        surf.fill(cfg.COLOR_BG)
        draw_text(surf, self.app.font(72, bold=True), "SEVEN MINUTES", cfg.COLOR_TEXT, (w // 2, int(h * 0.22)), "center")
        draw_text(surf, self.app.font(20), "He has all the time in the world. You have seven minutes.",
                  cfg.COLOR_MUTED, (w // 2, int(h * 0.22) + int(60 * s)), "center")
        bw, bh, gap = int(360 * s), int(58 * s), int(18 * s)
        y = int(h * 0.45)
        font = self.app.font(24)
        for i, b in enumerate(self.buttons):
            b.rect = pygame.Rect(0, 0, bw, bh)
            b.rect.midtop = (w // 2, y)
            b.draw(surf, font, selected=(i == self.index))
            y += bh + gap


class HowToScene(Scene):
    def on_enter(self):
        self.back = Button("Back", self._back)

    def _back(self):
        self.app.change(MenuScene(self.app))

    def handle(self, e):
        if e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_BACKSPACE):
            self._back()
            return
        self.back.handle(e)

    def draw(self, surf):
        s = self.app.scale
        w, h = surf.get_size()
        surf.fill(cfg.COLOR_BG)
        draw_text(surf, self.app.font(44, bold=True), "How to Play", cfg.COLOR_TEXT, (w // 2, int(50 * s)), "center")
        panel = pygame.Rect(0, 0, min(w - int(60 * s), int(900 * s)), h - int(250 * s))
        panel.midtop = (w // 2, int(100 * s))
        draw_panel(surf, panel)
        font = self.app.font(19)
        y = panel.y + int(20 * s)
        for para in HOW_TO_PLAY:
            for ln in wrap_text(para, font, panel.w - int(60 * s)):
                draw_text(surf, font, ln, cfg.COLOR_TEXT, (panel.x + int(30 * s), y))
                y += font.get_linesize()
            y += int(8 * s)
        self.back.rect = pygame.Rect(0, 0, int(200 * s), int(50 * s))
        self.back.rect.midbottom = (w // 2, h - int(30 * s))
        self.back.draw(surf, self.app.font(22))


class OptionsScene(Scene):
    def on_enter(self):
        self.back = Button("Back", self._back)
        self.vol_minus = Button("-", lambda: self._vol(-cfg.VOLUME_STEP))
        self.vol_plus = Button("+", lambda: self._vol(cfg.VOLUME_STEP))
        self.speed_prev = Button("<", lambda: self._speed(-1))
        self.speed_next = Button(">", lambda: self._speed(1))
        self.debug_btn = Button("", self._toggle_debug)
        self.buttons = [self.back, self.vol_minus, self.vol_plus, self.speed_prev, self.speed_next, self.debug_btn]

    def _vol(self, d):
        o = self.app.options
        o.volume = max(0.0, min(1.0, round(o.volume + d, 2)))
        self.app.apply_volume()
        o.save()

    def _speed(self, d):
        o = self.app.options
        names = list(cfg.TEXT_SPEEDS)
        o.text_speed = names[(names.index(o.text_speed) + d) % len(names)]
        o.save()

    def _toggle_debug(self):
        o = self.app.options
        o.debug_panel = not o.debug_panel
        o.save()

    def _back(self):
        self.app.options.save()
        self.app.change(MenuScene(self.app))

    def handle(self, e):
        if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
            self._back()
            return
        for b in self.buttons:
            if b.handle(e):
                return

    def draw(self, surf):
        s = self.app.scale
        w, h = surf.get_size()
        o = self.app.options
        surf.fill(cfg.COLOR_BG)
        draw_text(surf, self.app.font(44, bold=True), "Options", cfg.COLOR_TEXT, (w // 2, int(50 * s)), "center")
        panel = pygame.Rect(0, 0, int(680 * s), int(300 * s))
        panel.midtop = (w // 2, int(120 * s))
        draw_panel(surf, panel)
        label_f, val_f, btn_f = self.app.font(22), self.app.font(22, bold=True), self.app.font(24)
        row_h, bs = int(90 * s), int(46 * s)
        right = panel.right - int(30 * s)

        def row(i, label):
            cy = panel.y + int(50 * s) + i * row_h
            draw_text(surf, label_f, label, cfg.COLOR_TEXT, (panel.x + int(30 * s), cy), "midleft")
            return cy

        cy = row(0, "Volume")
        self.vol_plus.rect = pygame.Rect(right - bs, cy - bs // 2, bs, bs)
        self.vol_minus.rect = pygame.Rect(right - bs - int(150 * s), cy - bs // 2, bs, bs)
        draw_text(surf, val_f, f"{int(round(o.volume * 100))}%", cfg.COLOR_TEXT,
                  ((self.vol_minus.rect.right + self.vol_plus.rect.left) // 2, cy), "center")
        cy = row(1, "Text speed")
        self.speed_next.rect = pygame.Rect(right - bs, cy - bs // 2, bs, bs)
        self.speed_prev.rect = pygame.Rect(right - bs - int(150 * s), cy - bs // 2, bs, bs)
        draw_text(surf, val_f, o.text_speed.capitalize(), cfg.COLOR_TEXT,
                  ((self.speed_prev.rect.right + self.speed_next.rect.left) // 2, cy), "center")
        cy = row(2, "Debug panel")
        self.debug_btn.label = "On" if o.debug_panel else "Off"
        self.debug_btn.rect = pygame.Rect(right - int(150 * s) - bs, cy - bs // 2, int(150 * s) + bs, bs)
        for b in (self.vol_minus, self.vol_plus, self.speed_prev, self.speed_next):
            b.draw(surf, btn_f)
        self.debug_btn.draw(surf, btn_f)
        self.back.rect = pygame.Rect(0, 0, int(200 * s), int(50 * s))
        self.back.rect.midbottom = (w // 2, h - int(30 * s))
        self.back.draw(surf, self.app.font(22))