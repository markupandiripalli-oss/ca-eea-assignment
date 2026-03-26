# Central configuration: column names, paths, and thresholds.
from pathlib import Path

_ROOT = Path(__file__).resolve().parent


class Config:
    DATA_DIR = _ROOT / "data"
    CSV_FILES = ("AppGallery.csv", "Purchasing.csv")

    TICKET_SUMMARY = "Ticket Summary"
    INTERACTION_CONTENT = "Interaction content"

    TYPE_1 = "Type 1"
    TYPE_2 = "Type 2"
    TYPE_3 = "Type 3"
    TYPE_4 = "Type 4"

    GROUPED = TYPE_1
    CLASS_COL = TYPE_2
    TYPE_COLS = [TYPE_2, TYPE_3, TYPE_4]

    CHAIN_SEP = " || "

    TEST_SIZE = 0.25
    RANDOM_STATE = 0
    MIN_CLASS_SAMPLES = 2

    # TF-IDF: word + char n-grams (strong default for short noisy support text)
    TFIDF_MAX_FEATURES = 35000
    TFIDF_WORD_NGRAM = (1, 2)
    TFIDF_MIN_DF = 1
    TFIDF_MAX_DF = 0.98
    CHAR_MAX_FEATURES = 12000
    CHAR_NGRAM = (3, 5)

    # LinearSVC — typically best sparse baseline for high-dimensional text
    LINEAR_SVC_C = 1.25
    LINEAR_MAX_ITER = 10000
