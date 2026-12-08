from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
TEST_DIR = ROOT / "data" / "test"

TRAIN_FILE = CLEAN_DIR / "train.csv"
DROPPED_FILE = CLEAN_DIR / "dropped.csv"
LLM_TEST_FILE = TEST_DIR / "LLM_test.csv"

NEW_BATCH_FILES = ["batch1.csv", "batch2.csv", "batch3.csv", "batch4.csv", "batch5.csv"]
OLD_INTENTS_FILE = "old_intents.csv"
OLD_EVAL_FILE = "old_eval_realistic.csv"
OLD_REVIEW_FILE = "old_other_review.csv"

INTENTS = [
    "stalling", "bluffing", "threatening", "flattery", "lore_question",
    "insult", "negotiation", "begging", "small_talk", "other",
]

OLD_LABEL_MAP = {
    "stalling": "stalling",
    "bluffing": "bluffing",
    "threatening": "threatening",
    "flattery": "flattery",
    "lore_question": "lore_question",
}
OLD_REVIEW_LABEL = "other"

SEED = 42
MAX_INPUT_CHARS = 200
MIN_PER_INTENT = 100
NEAR_DUP_JACCARD = 0.85

REPORTS_DIR = ROOT / "training" / "reports"
BALANCE_PLOT_FILE = REPORTS_DIR / "class_balance.png"
DATA_REPORT_FILE = REPORTS_DIR / "data_report.md"

TEST_RAW_FILES = {
    "gpt": "test_gpt.csv",
    "gemini": "test_gemini.csv",
    "perplexity": "test_perplexity.csv",
}

SPACY_MODEL = "en_core_web_sm"
NEGATORS = {"not", "no", "never", "nothing", "nobody", "none", "neither", "nor", "nowhere"}
NEGATION_WINDOW = 3
CLAUSE_BREAKS = {",", ".", ";", ":", "!", "?", "but", "however", "though"}
MAX_REPEAT_CHARS = 2
GIBBERISH_MIN_LEN = 5
GIBBERISH_CONSONANT_RUN = 6
GIBBERISH_REPEAT_RUN = 4
GIBBERISH_WORD_RATIO = 0.5
PREPROCESS_BUDGET_MS = 100

ARTIFACTS_DIR = ROOT / "nlp" / "artifacts"
INTENT_MODEL_FILE = ARTIFACTS_DIR / "intent_model.joblib"
CV_RESULTS_FILE = REPORTS_DIR / "cv_results.csv"
CV_PER_CLASS_FILE = REPORTS_DIR / "cv_per_class.csv"
INTENT_REPORT_FILE = REPORTS_DIR / "intent_report.md"
CONFUSION_ML_FILE = REPORTS_DIR / "confusion_ml_only.png"
CONFUSION_HYBRID_FILE = REPORTS_DIR / "confusion_hybrid.png"
CV_FOLDS = 5
TFIDF_NGRAM = (1, 2)
TFIDF_MIN_DF = 1
TOKEN_PATTERN = r"(?u)\b\w+\b"
NB_ALPHAS = [0.1, 0.3, 0.5, 1.0]
LR_CS = [1.0, 3.0, 10.0, 30.0]
SVM_CS = [0.1, 0.3, 1.0, 3.0]
SVM_CALIBRATION_CV = 3
LR_MAX_ITER = 2000
THRESHOLD_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
TARGET_MACRO_F1 = 0.80
MAX_INFERENCE_MS = 100
FALLBACK_INTENT = "other"

SENTIMENT_LABELS = ["positive", "neutral", "negative"]
EMOTION_LABELS = ["anger", "fear", "joy", "admiration", "mockery", "neutral"]
ENTITY_KEYS = [
    "spencer", "chris", "jill", "excella", "uroboros", "stars", "umbrella", "tricell",
    "progenitor", "raccoon", "mansion", "evolution", "humanity", "virus", "launch", "code",
    "bsaa", "ada", "birkin", "sheva", "plagas", "leon", "claire", "barry", "nemesis",
    "africa", "alex_wesker", "project_w",
]
SENT_RAW_FILES = {"gpt": "sent_gpt.csv", "gemini": "sent_gemini.csv", "perplexity": "sent_perplexity.csv"}
SENT_DEV_WRITER = "gemini"         
SENT_DEV_FILE = TEST_DIR / "sent_dev.csv"
SENT_TEST_FILE = TEST_DIR / "sent_test.csv"
SENT_REPORT_FILE = REPORTS_DIR / "sentiment_report.md"
SENT_CONFUSION_FILE = REPORTS_DIR / "confusion_sentiment.png"
EMOTION_CONFUSION_FILE = REPORTS_DIR / "confusion_emotion.png"
VADER_POS = 0.35
VADER_NEG = -0.35
VADER_CONFLICT_NEG = -0.5         
EMOTION_COUNT_WEIGHT = 0.5
EMOTION_MIN_SCORE = 0.5
SENTIMENT_TARGET_F1 = 0.75
EMOTION_TARGET_F1 = 0.60

# --- learned sentiment/emotion layer ---
SENT_MODEL_FILE = ARTIFACTS_DIR / "sentiment_model.joblib"
SENT_CV_PRED_FILE = REPORTS_DIR / "sentiment_cv_predictions.csv"
SENT_TFIDF_MIN_DF = 1
SENT_C_GRID = [0.3, 1.0, 3.0, 10.0]
SENT_DENSE_WEIGHT_GRID = [0.3, 1.0]
SENT_MIN_WRITERS = 3

ENTITY_REPORT_FILE = REPORTS_DIR / "entity_report.md"
ENTITY_FUZZY_ENABLED = True
ENTITY_FUZZY_MAX_DIST = 1
ENTITY_FUZZY_MIN_LEN = 6
ENTITY_TARGET_F1 = 0.85
ENTITY_MAX_FP_RATE = 0.10

GAME_SECONDS = 420
PHASES = [("toying", 0, 120), ("irritated", 120, 300), ("desperate", 300, 420)]
METER_MIN = 0.0
METER_MAX = 100.0
START_PATIENCE = 100.0
START_EGO = 35.0
EGO_WIN = 80.0

PATIENCE_DRAIN_PER_SEC = {"toying": 0.10, "irritated": 0.20, "desperate": 0.30}
EGO_DECAY_PER_SEC = 0.03
PHASE_PATIENCE_MULT = {"toying": 0.6, "irritated": 1.0, "desperate": 1.3}
PHASE_EGO_MULT = {"toying": 1.0, "irritated": 0.85, "desperate": 0.7}

INTENT_DELTAS = {
    "stalling": (-3, -2), "bluffing": (-4, -3), "threatening": (-6, -4),
    "flattery": (0, 8), "lore_question": (-1, 4), "insult": (-8, -3),
    "negotiation": (-2, 1), "begging": (-3, -2), "small_talk": (-1, 1), "other": (-2, 0),
}
EGO_ENTITIES = {"spencer", "uroboros", "evolution", "humanity", "project_w", "alex_wesker", "progenitor", "umbrella", "tricell"}
HATED_ENTITIES = {"chris", "jill", "stars", "bsaa", "sheva"}
GATE_ENTITIES = {"launch", "code"}
ENTITY_EGO_BONUS = 3.0
ENTITY_EGO_MAX = 2
ENTITY_HATE_PATIENCE = 2.0

SENTIMENT_PATIENCE = {"negative": -1.0, "neutral": 0.0, "positive": 0.0}
EMOTION_DELTAS = {"anger": (-1, 0), "fear": (0, 2), "joy": (0, 0), "admiration": (0, 1), "mockery": (-3, -2), "neutral": (0, 0)}
SARCASM_PATIENCE = 4.0

FLATTERY_DECAY = 0.55
COOLDOWN_GAIN_MULT = 0.3
INTENT_COOLDOWN_SECONDS = {"flattery": 45, "lore_question": 10, "negotiation": 20, "begging": 30, "small_talk": 20}
REPEAT_JACCARD = 0.8
REPEAT_WINDOW = 10
REPEAT_PENALTY = 5.0
EMPTY_PATIENCE_PENALTY = 8.0
GIBBERISH_PATIENCE_PENALTY = 6.0
GATE_FAIL_PATIENCE = 4.0
FURIOUS_PATIENCE_DROP = 8.0

ENDING_WIN = "win_codes"
ENDING_ATTACK = "lose_attack"
ENDING_TIMEOUT = "lose_timeout"

EVENT_HINT_COUNT = 3
EVENT_INTERRUPT_COUNT = 4
EVENT_MIN_TIME = 15
EVENT_MIN_GAP = 12
INTERRUPT_PATIENCE = 2.0

SIM_RUNS = 1000
SIM_TYPING_SECONDS = (6.0, 15.0)
SIM_STRATEGIST_NOISE = 0.15
STALL_WIN_MAX = 0.10
FLATTERY_WIN_MAX = 0.05

DIALOGUE_FILE = ROOT / "dialogue" / "lines.json"
MAX_LINE_CHARS = 140
MIN_VARIANTS = 8
DIALOGUE_SIM_RUNS = 50

WINDOW_TITLE = "Seven Minutes"
WINDOW_SIZE = (1280, 720)
WINDOW_MIN = (960, 540)
FPS_CAP = 60
MAX_FRAME_DT = 0.25
LOADING_MIN_SECONDS = 0.8
ENDING_DELAY_SECONDS = 3.0

ASSETS_DIR = ROOT / "assets" / "media"
INTRO_VIDEO = ASSETS_DIR / "intro.mp4"
INTRO_AUDIO = ASSETS_DIR / "intro_audio.wav"
GAME_MUSIC = ASSETS_DIR / "gameplay_loop.mp3"
OPTIONS_FILE = ROOT / "data" / "user_options.json"

DEFAULT_VOLUME = 0.7
VOLUME_STEP = 0.1
DEFAULT_TEXT_SPEED = "normal"
DEFAULT_DEBUG_PANEL = True
TEXT_SPEEDS = {"slow": 25.0, "normal": 50.0, "fast": 100.0, "instant": 0.0}  # chars/s, 0 = instant

FONT_UI = "segoeui,helveticaneue,dejavusans,arial"
FONT_MONO = "consolas,menlo,dejavusansmono,couriernew"

COLOR_BG = (10, 12, 18)
COLOR_PANEL = (22, 26, 36)
COLOR_PANEL2 = (30, 36, 50)
COLOR_BORDER = (58, 68, 90)
COLOR_TEXT = (222, 226, 236)
COLOR_MUTED = (130, 140, 156)
COLOR_ACCENT = (190, 38, 48)
COLOR_BTN = (28, 34, 48)
COLOR_BTN_HOT = (44, 54, 78)
COLOR_BAR_BG = (16, 19, 28)
COLOR_PATIENCE_HIGH = (80, 190, 120)
COLOR_PATIENCE_MID = (220, 170, 60)
COLOR_PATIENCE_LOW = (210, 60, 60)
COLOR_EGO = (90, 140, 210)
COLOR_EGO_READY = (230, 190, 70)
COLOR_PLAYER = (170, 186, 212)
COLOR_WESKER = (232, 232, 238)
COLOR_FURIOUS = (240, 84, 84)
COLOR_BACKUP = (90, 200, 175)
PATIENCE_THRESHOLDS = (60, 30)   # above first = high, above second = mid, else low
SHOW_EGO_MARKER = True            # tick on the Ego bar at EGO_WIN
BAR_ANIM_SPEED = 60.0             # bar units per second
CURSOR_BLINK_SECONDS = 0.5
CHAT_SCROLL_LINES = 3
CHAT_MAX_MESSAGES = 300
DEBUG_PANEL_FRACTION = 0.30

LOG_DIR = ROOT / "logs" / "playtest"
LOG_VERSION = 1
PLAYTEST_UNLABELED_FILE = TEST_DIR / "playtest_unlabeled.csv"
PLAYTEST_LABELED_FILE = TEST_DIR / "playtest_labeled.csv"
PLAYTEST_REPORT_FILE = REPORTS_DIR / "playtest_report.md"
PLAYTEST_ANALYSIS_FILE = REPORTS_DIR / "playtest_analysis.md"
REGRESSION_REPORT_FILE = REPORTS_DIR / "regression_report.md"
PLAYTEST_WIN_RANGE = (0.20, 0.50)   # descriptive tuning guide, not a pass/fail gate
PLAYTEST_MIN_TURNS = 3              # sessions with fewer turns are excluded from win-rate stats
PLAYTEST_TOP_FAILURES = 40