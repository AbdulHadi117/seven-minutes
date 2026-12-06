import json
from dataclasses import dataclass
from pathlib import Path

from config import settings as cfg


@dataclass
class Options:
    volume: float = cfg.DEFAULT_VOLUME
    text_speed: str = cfg.DEFAULT_TEXT_SPEED
    debug_panel: bool = cfg.DEFAULT_DEBUG_PANEL

    @classmethod
    def load(cls, path=cfg.OPTIONS_FILE):
        o = cls()
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return o
        except (OSError, ValueError):
            return o
        v = data.get("volume")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            o.volume = max(0.0, min(1.0, float(v)))
        if data.get("text_speed") in cfg.TEXT_SPEEDS:
            o.text_speed = data["text_speed"]
        if isinstance(data.get("debug_panel"), bool):
            o.debug_panel = data["debug_panel"]
        return o

    def save(self, path=cfg.OPTIONS_FILE):
        try:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"volume": self.volume, "text_speed": self.text_speed,
                                     "debug_panel": self.debug_panel}, indent=2), encoding="utf-8")
        except OSError:
            pass