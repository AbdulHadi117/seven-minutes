"""Game screen and ending screen."""
import time
from collections import Counter

import pygame

from config import settings as cfg
from engine.game import Engine
from ui.widgets import (Bar, Button, Scene, TextInput, Typewriter, draw_panel, draw_text,
                        fmt_time, wrap_text)

PREFIX = {"player": "You: ", "wesker": "Wesker: ", "furious": "Wesker: ", "backup": ""}
KIND_COLOR = {"player": cfg.COLOR_PLAYER, "wesker": cfg.COLOR_WESKER,
              "furious": cfg.COLOR_FURIOUS, "backup": cfg.COLOR_BACKUP}

ENDING_TEXT = {
    cfg.ENDING_WIN: ("HE SLIPPED", "Wesker's ego got the better of him. The launch codes are yours.", cfg.COLOR_EGO_READY),
    cfg.ENDING_ATTACK: ("WESKER ATTACKS", "You exhausted his patience. He stopped talking.", cfg.COLOR_FURIOUS),
    cfg.ENDING_TIMEOUT: ("THE LAUNCH", "Seven minutes are up. The virus is on its way.", cfg.COLOR_FURIOUS),
}


class GameScene(Scene):
    def on_enter(self):
        app = self.app
        self.seed = int(time.time() * 1000) % (2 ** 31)
        self.engine = Engine(self.seed)
        app.logger.new_session(self.seed)
        app.bank.reset(self.seed)
        self.input = TextInput(cfg.MAX_INPUT_CHARS)
        self.messages = []
        self.scroll_px = 0.0
        self._lh = 20
        self._view = 200
        self.patience_bar = Bar(cfg.START_PATIENCE)
        self.ego_bar = Bar(cfg.START_EGO)
        self.turns = 0
        self.intent_counts = Counter()
        self.peak_ego = self.engine.ego
        self.last = None
        self.confirm = False
        self.ending_started = False
        self.end_timer = 0.0
        self.blink = 0.0
        pygame.key.start_text_input()
        self._add("wesker", app.bank.opening_line().text)

    def on_exit(self):
        pygame.key.stop_text_input()

    # ---- chat ----
    def _add(self, kind, text):
        for m in self.messages:
            if m["tw"]:
                m["tw"].finish()
        cps = cfg.TEXT_SPEEDS[self.app.options.text_speed]
        tw = None if (kind == "player" or cps <= 0) else Typewriter(text, cps)
        self.messages.append({"kind": kind, "text": text, "tw": tw, "key": None, "lines": []})
        if len(self.messages) > cfg.CHAT_MAX_MESSAGES:
            del self.messages[0]

    def _msg_lines(self, msg, width, font):
        key = (width, id(font))
        if msg["key"] != key:
            msg["key"] = key
            msg["lines"] = wrap_text(PREFIX[msg["kind"]] + msg["text"], font, width)
        return msg["lines"]

    # ---- turn logic ----
    def _submit(self, text):
        app = self.app
        t0 = time.perf_counter()
        analysis = app.pipeline.analyze(text)
        step = self.engine.submit(analysis)
        reply = app.bank.reply(analysis, step, self.engine)
        ms = (time.perf_counter() - t0) * 1000.0
        self.turns += 1
        pre = analysis.pre
        if not (pre.is_empty or pre.is_gibberish or pre.is_symbol_only):
            self.intent_counts[step.intent] += 1
        self._add("player", text if text.strip() else "(you stay silent)")
        self._add("furious" if reply.kind == "furious" else "wesker", reply.text)
        self.scroll_px = 0.0
        self.last = {"debug": analysis.debug(), "step": step, "reply_ms": ms, "reply_kind": reply.kind}
        if app.on_turn:
            app.on_turn({"seed": self.seed, "turn": self.turns, "t": round(self.engine.t, 1),
                         "phase": step.phase, "debug": self.last["debug"],
                         "d_patience": step.d_patience, "d_ego": step.d_ego, "reply": reply.text,
                         "patience": step.patience, "ego": step.ego, "tags": list(step.tags),
                         "reply_kind": reply.kind, "reply_ms": round(ms, 1), "ending": step.ending})
        if self.engine.ending and not self.ending_started:
            self._start_ending()

    def _summary(self):
        e = self.engine
        top = self.intent_counts.most_common(1)
        return {"ending": e.ending, "time": e.t, "turns": self.turns, "patience": e.patience,
                "ego": e.ego, "peak_ego": self.peak_ego, "top_intent": top[0][0] if top else "-",
                "seed": self.seed}

    def _start_ending(self):
        self.ending_started = True
        self.end_timer = cfg.ENDING_DELAY_SECONDS
        self.app.logger.end(self._summary())

    def _finish(self):
        self.app.change(EndingScene(self.app, self._summary()))

    def _leave(self):
        from ui.scenes_menu import MenuScene
        if not self.engine.ending:
            self.app.logger.end({"ending": "abandoned", "time": self.engine.t, "turns": self.turns})
        self.app.change(MenuScene(self.app))

    # ---- events ----
    def handle(self, e):
        if self.confirm:
            if e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_y, pygame.K_RETURN, pygame.K_KP_ENTER):
                    self._leave()
                elif e.key in (pygame.K_n, pygame.K_ESCAPE):
                    self.confirm = False
            return
        if self.ending_started:
            return
        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_ESCAPE:
                self.confirm = True
                return
            if e.key == pygame.K_F3:
                self.app.options.debug_panel = not self.app.options.debug_panel
                self.app.options.save()
                return
            if e.key == pygame.K_PAGEUP:
                self.scroll_px += self._view * 0.8
                return
            if e.key == pygame.K_PAGEDOWN:
                self.scroll_px = max(0.0, self.scroll_px - self._view * 0.8)
                return
        if e.type == pygame.MOUSEWHEEL:
            self.scroll_px = max(0.0, self.scroll_px + e.y * self._lh * cfg.CHAT_SCROLL_LINES)
            return
        if e.type == pygame.KEYDOWN and e.key == pygame.K_END and not self.input.text:
            self.scroll_px = 0.0
        text = self.input.handle(e)
        if text is not None:
            self._submit(text)

    def update(self, dt):
        self.blink = (self.blink + dt) % (cfg.CURSOR_BLINK_SECONDS * 2)
        for m in self.messages:
            if m["tw"]:
                m["tw"].update(dt)
        if self.confirm:
            return
        if not self.ending_started:
            for ev in self.engine.tick(dt):
                self._add("backup" if ev.kind == "backup_hint" else "wesker", self.app.bank.event_line(ev).text)
            if self.engine.ending:
                self._add("wesker", self.app.bank.ending_line(self.engine.ending).text)
                self._start_ending()
        else:
            self.end_timer -= dt
            if self.end_timer <= 0:
                self._finish()
                return
        self.patience_bar.update(self.engine.patience, dt)
        self.ego_bar.update(self.engine.ego, dt)
        self.peak_ego = max(self.peak_ego, self.engine.ego)

    # ---- drawing ----
    def draw(self, surf):
        app, e = self.app, self.engine
        s = app.scale
        w, h = surf.get_size()
        surf.fill(cfg.COLOR_BG)
        m = int(16 * s)
        dbg = app.options.debug_panel
        pw = int(w * cfg.DEBUG_PANEL_FRACTION) if dbg else 0
        mainw = w - pw - m * (3 if dbg else 2)

        # header: bars + timer
        header = pygame.Rect(m, m, mainw, int(96 * s))
        draw_panel(surf, header)
        pad = int(16 * s)
        bar_font = app.font(16, bold=True)
        bars_w = int(mainw * 0.60)
        bh = int(24 * s)
        label_w = int(100 * s)
        p_col = (cfg.COLOR_PATIENCE_HIGH if e.patience > cfg.PATIENCE_THRESHOLDS[0]
                 else cfg.COLOR_PATIENCE_MID if e.patience > cfg.PATIENCE_THRESHOLDS[1] else cfg.COLOR_PATIENCE_LOW)
        self.patience_bar.draw(surf, pygame.Rect(header.x + pad, header.y + pad, bars_w, bh), bar_font,
                               "PATIENCE", e.patience, p_col, label_w)
        self.ego_bar.draw(surf, pygame.Rect(header.x + pad, header.y + pad + bh + int(14 * s), bars_w, bh), bar_font,
                          "EGO", e.ego, cfg.COLOR_EGO_READY if e.ego >= cfg.EGO_WIN else cfg.COLOR_EGO, label_w,
                          marker=cfg.EGO_WIN if cfg.SHOW_EGO_MARKER else None)
        t_col = cfg.COLOR_FURIOUS if e.remaining < 60 else cfg.COLOR_TEXT
        draw_text(surf, app.font(46, bold=True), fmt_time(e.remaining), t_col, (header.right - pad, header.y + int(8 * s)), "topright")
        draw_text(surf, app.font(16, bold=True), e.phase.upper(), cfg.COLOR_ACCENT, (header.right - pad, header.bottom - int(14 * s)), "bottomright")

        # input
        ih = int(52 * s)
        inbox = pygame.Rect(m, h - m - ih, mainw, ih)
        chat = pygame.Rect(m, header.bottom + m, mainw, inbox.top - m - (header.bottom + m))
        self._draw_chat(surf, chat, s)
        self._draw_input(surf, inbox, s)
        if dbg:
            self._draw_debug(surf, pygame.Rect(w - pw - m, m, pw, h - 2 * m), s)
        if self.confirm:
            self._draw_confirm(surf, s)

    def _draw_chat(self, surf, chat, s):
        app = self.app
        draw_panel(surf, chat)
        font = app.font(18)
        lh = font.get_linesize() + int(2 * s)
        gap, pad = int(10 * s), int(14 * s)
        width = chat.w - 2 * pad
        blocks = [(m, self._msg_lines(m, width, font)) for m in self.messages]
        total = sum(len(l) * lh + gap for _, l in blocks)
        view = chat.h - 2 * pad
        self.scroll_px = max(0.0, min(self.scroll_px, max(0, total - view)))
        self._lh, self._view = lh, view
        y = chat.bottom - pad + self.scroll_px
        surf.set_clip(chat.inflate(-4, -4))
        for m, lines in reversed(blocks):
            top = y - len(lines) * lh
            if y > chat.top and top < chat.bottom:
                remaining = (len(PREFIX[m["kind"]]) + len(m["tw"].visible)) if m["tw"] else None
                color, ty = KIND_COLOR[m["kind"]], top
                for ln in lines:
                    if remaining is None:
                        txt = ln
                    else:
                        if remaining <= 0:
                            break
                        txt = ln[:remaining]
                        remaining -= len(ln) + 1
                    draw_text(surf, font, txt, color, (chat.x + pad, ty))
                    ty += lh
            y = top - gap
            if y < chat.top:
                break
        surf.set_clip(None)
        if self.scroll_px > 0:
            draw_text(surf, app.font(14), "scrolled up  (PageDown / End for latest)", cfg.COLOR_MUTED,
                      (chat.right - pad, chat.bottom - int(6 * s)), "bottomright")

    def _draw_input(self, surf, box, s):
        app = self.app
        active = not (self.ending_started or self.confirm)
        draw_panel(surf, box, border=cfg.COLOR_ACCENT if active else cfg.COLOR_BORDER)
        font = app.font(20)
        pad = int(14 * s)
        counter = f"{len(self.input.text)}/{cfg.MAX_INPUT_CHARS}"
        cr = draw_text(surf, app.font(14), counter, cfg.COLOR_MUTED, (box.right - pad, box.centery), "midright")
        field = pygame.Rect(box.x + pad, box.y, box.w - 3 * pad - cr.w, box.h)
        if not self.input.text:
            draw_text(surf, font, "Type your message and press Enter...", cfg.COLOR_MUTED, (field.x, field.centery), "midleft")
        else:
            from ui.widgets import render
            img = render(font, self.input.text, cfg.COLOR_TEXT)
            cx = font.size(self.input.text[:self.input.cursor])[0]
            off = max(0, cx - (field.w - 4))
            if img.get_width() > 0:
                surf.blit(img, (field.x, field.centery - img.get_height() // 2),
                          area=pygame.Rect(off, 0, min(field.w, img.get_width() - off), img.get_height()))
        if active and self.blink < cfg.CURSOR_BLINK_SECONDS:
            cx = font.size(self.input.text[:self.input.cursor])[0] if self.input.text else 0
            off = max(0, cx - (field.w - 4)) if self.input.text else 0
            x = field.x + cx - off
            pygame.draw.line(surf, cfg.COLOR_TEXT, (x, box.centery - int(11 * s)), (x, box.centery + int(11 * s)), 2)

    def _draw_debug(self, surf, rect, s):
        app, e = self.app, self.engine
        draw_panel(surf, rect, fill=cfg.COLOR_PANEL2)
        font = app.font(13, mono=True)
        lh = font.get_linesize()
        L = [("DEBUG  (F3 to hide)", cfg.COLOR_ACCENT), (f"fps {app.clock.get_fps():.0f}", cfg.COLOR_MUTED), ("", None)]
        if self.last:
            d, st = self.last["debug"], self.last["step"]
            flags = " ".join(k for k, v in d["flags"].items() if v) or "-"
            L += [("LAST MESSAGE", cfg.COLOR_ACCENT),
                  (f"text: {d['text']}", cfg.COLOR_TEXT),
                  (f"intent: {d['intent']} ({d['intent_conf']}) [{d['intent_source']}]", cfg.COLOR_TEXT),
                  (f"sentiment: {d['sentiment']}  emotion: {d['emotion']}", cfg.COLOR_TEXT),
                  (f"compound: {d['compound']}  sarcasm: {d['sarcasm']}", cfg.COLOR_TEXT),
                  (f"entities: {', '.join(d['entities']) or '-'}", cfg.COLOR_TEXT),
                  (f"flags: {flags}", cfg.COLOR_TEXT),
                  (f"nlp: {d['latency_ms']} ms   reply: {self.last['reply_ms']:.1f} ms", cfg.COLOR_TEXT),
                  ("", None), ("RULES", cfg.COLOR_ACCENT),
                  (f"d_patience: {st.d_patience:+.1f}   d_ego: {st.d_ego:+.1f}", cfg.COLOR_TEXT),
                  (f"tags: {', '.join(st.tags) or '-'}", cfg.COLOR_TEXT)]
        else:
            L.append(("no message yet", cfg.COLOR_MUTED))
        L += [("", None), ("ENGINE", cfg.COLOR_ACCENT),
              (f"phase: {e.phase}   t: {e.t:.1f}s", cfg.COLOR_TEXT),
              (f"prior lore question: {e.prior_lore}", cfg.COLOR_TEXT),
              (f"turns: {self.turns}   events: {len(e.events_fired)}", cfg.COLOR_TEXT)]
        x, y = rect.x + int(12 * s), rect.y + int(12 * s)
        for text, color in L:
            if color is None:
                y += lh // 2
                continue
            for ln in wrap_text(text, font, rect.w - int(24 * s)):
                if y + lh > rect.bottom - int(8 * s):
                    return
                draw_text(surf, font, ln, color, (x, y))
                y += lh

    def _draw_confirm(self, surf, s):
        w, h = surf.get_size()
        dim = pygame.Surface((w, h), pygame.SRCALPHA)
        dim.fill((0, 0, 0, 170))
        surf.blit(dim, (0, 0))
        box = pygame.Rect(0, 0, int(460 * s), int(170 * s))
        box.center = (w // 2, h // 2)
        draw_panel(surf, box)
        draw_text(surf, self.app.font(26, bold=True), "Leave the game?", cfg.COLOR_TEXT, (box.centerx, box.y + int(50 * s)), "center")
        draw_text(surf, self.app.font(18), "Y / Enter = leave      N / Esc = stay", cfg.COLOR_MUTED, (box.centerx, box.y + int(110 * s)), "center")


class EndingScene(Scene):
    def __init__(self, app, summary):
        super().__init__(app)
        self.sum = summary

    def on_enter(self):
        from ui.scenes_menu import MenuScene
        self.again = Button("Play Again", lambda: self.app.change(GameScene(self.app)))
        self.menu = Button("Menu", lambda: self.app.change(MenuScene(self.app)))

    def handle(self, e):
        if e.type == pygame.KEYDOWN:
            if e.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.again.on_click()
                return
            if e.key == pygame.K_ESCAPE:
                self.menu.on_click()
                return
        for b in (self.again, self.menu):
            if b.handle(e):
                return

    def draw(self, surf):
        app, S = self.app, self.sum
        s = app.scale
        w, h = surf.get_size()
        surf.fill(cfg.COLOR_BG)
        title, blurb, color = ENDING_TEXT[S["ending"]]
        draw_text(surf, app.font(64, bold=True), title, color, (w // 2, int(h * 0.14)), "center")
        draw_text(surf, app.font(20), blurb, cfg.COLOR_MUTED, (w // 2, int(h * 0.14) + int(58 * s)), "center")
        panel = pygame.Rect(0, 0, int(520 * s), int(300 * s))
        panel.midtop = (w // 2, int(h * 0.14) + int(100 * s))
        draw_panel(surf, panel)
        rows = [("Time survived", fmt_time(S["time"])), ("Messages sent", str(S["turns"])),
                ("Final Patience", str(int(round(S["patience"])))), ("Final Ego", str(int(round(S["ego"])))),
                ("Peak Ego", str(int(round(S["peak_ego"])))), ("Most used intent", S["top_intent"])]
        f = app.font(20)
        y = panel.y + int(24 * s)
        for label, val in rows:
            draw_text(surf, f, label, cfg.COLOR_MUTED, (panel.x + int(30 * s), y))
            draw_text(surf, f, val, cfg.COLOR_TEXT, (panel.right - int(30 * s), y), "topright")
            y += int(42 * s)
        bw, bh = int(220 * s), int(54 * s)
        self.again.rect = pygame.Rect(0, 0, bw, bh)
        self.again.rect.midtop = (w // 2 - bw // 2 - int(12 * s), panel.bottom + int(30 * s))
        self.menu.rect = pygame.Rect(0, 0, bw, bh)
        self.menu.rect.midtop = (w // 2 + bw // 2 + int(12 * s), panel.bottom + int(30 * s))
        self.again.draw(surf, app.font(22))
        self.menu.draw(surf, app.font(22))