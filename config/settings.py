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