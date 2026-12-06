"""Regex entity matcher over the lore alias table, with optional fuzzy matching (M3c)."""
import re
import unicodedata
from dataclasses import dataclass

from config import settings as cfg
from nlp.entity_aliases import ALIASES

_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})


@dataclass(frozen=True)
class Mention:
    key: str
    text: str
    start: int
    end: int
    fuzzy: bool


@dataclass(frozen=True)
class EntityResult:
    keys: tuple        # canonical keys in order of first mention
    mentions: tuple    # Mention objects


def _osa(a: str, b: str) -> int:
    """Edit distance with insert, delete, substitute and adjacent transposition."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            c = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + c)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def _compile(table):
    out = {}
    for key, groups in table.items():
        cg = []
        for g in groups:
            pats = [(p, re.compile(r"(?<!\w)" + re.escape(p) + r"(?!\w)")) for p in g["phrases"]]
            cg.append({
                "pats": pats,
                "context": re.compile(g["context"]) if g.get("context") else None,
                "block": re.compile(g["block"]) if g.get("block") else None,
                "fuzzy": bool(g.get("fuzzy")),
                "words": [p for p in g["phrases"] if " " not in p and p.isalpha()],
            })
        out[key] = cg
    return out


def naive_table(table):
    """Same aliases with every context/block cue and fuzzy flag removed (evaluation baseline)."""
    return {k: [{"phrases": g["phrases"]} for g in groups] for k, groups in table.items()}


class EntityMatcher:
    def __init__(self, table=None, fuzzy=None):
        self._groups = _compile(table or ALIASES)
        self.fuzzy = cfg.ENTITY_FUZZY_ENABLED if fuzzy is None else fuzzy

    def extract(self, raw) -> EntityResult:
        low = unicodedata.normalize("NFKC", raw or "")[:cfg.MAX_INPUT_CHARS].translate(_QUOTES).lower()
        if not low.strip():
            return EntityResult((), ())
        found = []
        for key, groups in self._groups.items():
            seen = set()
            for g in groups:
                if g["context"] and not g["context"].search(low):
                    continue
                if g["block"] and g["block"].search(low):
                    continue
                for _, pat in g["pats"]:
                    for m in pat.finditer(low):
                        if (m.start(), m.end()) not in seen:
                            seen.add((m.start(), m.end()))
                            found.append(Mention(key, m.group(), m.start(), m.end(), False))
                if self.fuzzy and g["fuzzy"]:
                    for m in re.finditer(r"\w+", low):
                        tok = m.group()
                        if len(tok) < cfg.ENTITY_FUZZY_MIN_LEN or (m.start(), m.end()) in seen:
                            continue
                        for w in g["words"]:
                            if (tok[0] == w[0] and abs(len(tok) - len(w)) <= cfg.ENTITY_FUZZY_MAX_DIST
                                    and 0 < _osa(tok, w) <= cfg.ENTITY_FUZZY_MAX_DIST):
                                seen.add((m.start(), m.end()))
                                found.append(Mention(key, tok, m.start(), m.end(), True))
                                break
        found.sort(key=lambda x: (x.start, x.key))
        keys = []
        for m in found:
            if m.key not in keys:
                keys.append(m.key)
        return EntityResult(tuple(keys), tuple(found))