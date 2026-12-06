"""Emotion lexicons (lemmas) and phrase patterns for M3b. Pruned from the legacy sets."""
import re

LEXICON = {
    "anger": {
        "kill", "hate", "destroy", "die", "dead", "murder", "crush", "hurt", "suffer", "regret",
        "rot", "burn", "tear", "bullet", "revenge", "vengeance", "monster", "damn", "hell",
        "bastard", "fight", "rage", "furious", "scum", "filth", "insect", "blood", "bleed",
        "scream", "wreck", "smash", "gut", "stab", "beat", "hunt", "strangle", "punish", "curse",
        "rip", "shatter", "ruin", "torture", "slaughter", "wipe", "traitor", "snake", "creep",
    },
    "fear": {
        "afraid", "scared", "scare", "fear", "terrify", "terrified", "terror", "panic", "worry",
        "nervous", "shake", "shaking", "tremble", "trembling", "mercy", "plead", "pleading", "beg",
        "begging", "frightened", "horrified", "helpless", "dread", "anxious", "sob", "cry",
    },
    "joy": {
        "happy", "glad", "wonderful", "enjoy", "delight", "delighted", "pleasure", "fun", "nice",
        "pleasant", "lovely", "cheerful", "love", "excellent",
    },
    "admiration": {
        "brilliant", "genius", "superior", "intelligent", "smart", "clever", "intellect",
        "visionary", "vision", "remarkable", "impressive", "impress", "masterpiece", "incredible",
        "extraordinary", "flawless", "amazing", "awe", "admire", "respect", "legendary",
        "greatness", "unmatched", "brilliance", "elegant", "elegance", "foresight", "precision",
        "outsmart", "magnificent", "masterful", "breathtaking", "formidable", "exceptional",
    },
    "mockery": {
        "failure", "fail", "pathetic", "weak", "loser", "joke", "coward", "ridiculous",
        "laughable", "incompetent", "worthless", "idiot", "stupid", "moron", "trash", "fool",
        "dumb", "clown", "disappointment", "overrated", "embarrassing", "embarrassment",
        "delusional", "lunatic", "deranged", "freak", "garbage", "miserable", "bitter", "windbag",
        "whine", "toddler", "cartoon", "lame", "boring", "lucky",
    },
}

_P = lambda *ps: [re.compile(p) for p in ps]

PHRASES = {
    "anger": _P(r"\bmake you pay\b", r"\byou('ll| will) pay\b", r"\bend you\b", r"\bgo to hell\b",
                r"\bshut up\b", r"\bburn (it|you|everything)\b"),
    "fear": _P(r"\bdon'?t kill me\b", r"\bspare me\b", r"\bi beg you\b", r"\bhave mercy\b",
               r"\bdon'?t hurt me\b", r"\bi don'?t want to die\b"),
    "joy": _P(r"\bnice (to meet|talking)\b", r"\bpleasure (to|chatting)\b"),
    "admiration": _P(r"\bin awe\b", r"\bahead of (everyone|everybody)\b"),
    "mockery": _P(r"\bbark and no bite\b", r"\bsaid no one\b", r"\bnice try\b", r"\bkeep telling yourself\b"),
}

# Sarcasm and negated praise: surface words are positive, meaning is hostile.
SARCASM = _P(
    r"\b(said|says) no ?(one|body)( ever)?\b",
    r"\bnot (that |very |so |really )?(smart|clever|intelligent|brilliant|a genius|a god|powerful|special|great|superior)\b[^.?!;]*?,?\s*\b(just|only|merely)\b",
)