from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from Config import Config
from utils import as_clean_str


def get_tfidf_embd(df: pd.DataFrame):
    summary = df[Config.TICKET_SUMMARY].map(as_clean_str)
    body = df[Config.INTERACTION_CONTENT].map(as_clean_str)
    combined = (summary + " " + body).tolist()

    word_vec = TfidfVectorizer(
        max_features=Config.TFIDF_MAX_FEATURES,
        ngram_range=Config.TFIDF_WORD_NGRAM,
        min_df=Config.TFIDF_MIN_DF,
        max_df=Config.TFIDF_MAX_DF,
        sublinear_tf=True,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=Config.CHAR_NGRAM,
        max_features=Config.CHAR_MAX_FEATURES,
        min_df=1,
        max_df=0.99,
        sublinear_tf=True,
    )
    union = FeatureUnion([("word", word_vec), ("char", char_vec)])
    return union.fit_transform(combined)
