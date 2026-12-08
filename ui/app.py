import pygame

from config import settings as cfg
from ui.options import Options
from ui.widgets import Fonts
from engine.playlog import PlayLogger

class App:
    def __init__(self, tag=""):
        pygame.init()
        self.audio_ok = bool(pygame.mixer.get_init())
        self.options = Options.load()
        self.screen = pygame.display.set_mode(cfg.WINDOW_SIZE, pygame.RESIZABLE)
        pygame.display.set_caption(cfg.WINDOW_TITLE)
        self.clock = pygame.time.Clock()
        self.fonts = Fonts()
        self.scale = 1.0
        self.pipeline = None
        self.bank = None
        self.logger = PlayLogger(tag)
        self.on_turn = self.logger.turn
        self.running = True
        self.scene = None
        self.apply_volume()
        from ui.scenes_menu import LoadingScene
        self.change(LoadingScene(self))

    # ---- helpers ----
    def font(self, size, mono=False, bold=False):
        return self.fonts.get(max(9, int(round(size * self.scale))), mono, bold)

    def change(self, scene):
        if self.scene is not None:
            self.scene.on_exit()
        self.scene = scene
        scene.on_enter()

    def apply_volume(self):
        if self.audio_ok:
            try:
                pygame.mixer.music.set_volume(self.options.volume)
            except pygame.error:
                pass

    def play_music(self, path, loops=-1):
        if not (self.audio_ok and path.exists()):
            return
        try:
            pygame.mixer.music.load(str(path))
            pygame.mixer.music.set_volume(self.options.volume)
            pygame.mixer.music.play(loops)
        except pygame.error:
            pass

    def ensure_music(self, path):
        """Start the looping track once; do nothing if music is already playing."""
        if self.audio_ok and not pygame.mixer.music.get_busy():
            self.play_music(path)

    def stop_music(self, fade_ms=600):
        if self.audio_ok:
            try:
                pygame.mixer.music.fadeout(fade_ms)
            except pygame.error:
                pass

    def _on_resize(self, e):
        mw, mh = cfg.WINDOW_MIN
        if e.w < mw or e.h < mh:
            self.screen = pygame.display.set_mode((max(e.w, mw), max(e.h, mh)), pygame.RESIZABLE)

    # ---- main loop ----
    def run(self):
        try:
            while self.running:
                dt = min(self.clock.tick(cfg.FPS_CAP) / 1000.0, cfg.MAX_FRAME_DT)
                for e in pygame.event.get():
                    if e.type == pygame.QUIT:
                        self.running = False
                    elif e.type == pygame.VIDEORESIZE:
                        self._on_resize(e)
                    else:
                        self.scene.handle(e)
                if not self.running:
                    break
                self.screen = pygame.display.get_surface()
                w, h = self.screen.get_size()
                self.scale = min(w / cfg.WINDOW_SIZE[0], h / cfg.WINDOW_SIZE[1])
                self.scene.update(dt)
                self.scene.draw(self.screen)
                pygame.display.flip()
        finally:
            self.options.save()
            pygame.quit()