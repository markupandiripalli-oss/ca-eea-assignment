from __future__ import annotations

import random
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from Config import Config
from utils import as_clean_str

seed = Config.RANDOM_STATE
random.seed(seed)
np.random.seed(seed)


def _mask_min_count(labels: np.ndarray, min_count: int) -> np.ndarray:
    counts = Counter(labels)
    return np.array([counts[x] >= min_count for x in labels], dtype=bool)


class Data:
    """
    Encapsulates train/test features and chained targets (Type 2, Type2+3, Type2+3+4).
    ``y_train`` / ``y_test`` reflect the active chain level (set via ``set_chain_target``).
    """

    def __init__(self, X: np.ndarray, df: pd.DataFrame) -> None:
        self.full_df = df.reset_index(drop=True)
        self.embeddings = X

        if self.embeddings.shape[0] != len(self.full_df):
            raise ValueError("Data: X rows must match dataframe rows")

        t2 = self.full_df[Config.TYPE_2].map(as_clean_str).to_numpy()
        t3 = self.full_df[Config.TYPE_3].map(as_clean_str).to_numpy()
        t4 = self.full_df[Config.TYPE_4].map(as_clean_str).to_numpy()

        m = (t2 != "") & (t3 != "") & (t4 != "")
        Xr = self.embeddings[m]
        t2, t3, t4 = t2[m], t3[m], t4[m]

        sep = Config.CHAIN_SEP
        y234 = np.array([f"{a}{sep}{b}{sep}{c}" for a, b, c in zip(t2, t3, t4)])
        m234 = _mask_min_count(y234, Config.MIN_CLASS_SAMPLES)
        Xr, t2, t3, t4, y234 = Xr[m234], t2[m234], t3[m234], t4[m234], y234[m234]

        y23 = np.array([f"{a}{sep}{b}" for a, b in zip(t2, t3)])
        m23 = _mask_min_count(y23, Config.MIN_CLASS_SAMPLES)
        Xr, t2, t3, t4, y234, y23 = Xr[m23], t2[m23], t3[m23], t4[m23], y234[m23], y23[m23]

        m2 = _mask_min_count(t2, Config.MIN_CLASS_SAMPLES)
        Xr, t2, t3, t4, y234, y23 = Xr[m2], t2[m2], t3[m2], t4[m2], y234[m2], y23[m2]

        if len(t2) == 0:
            raise ValueError("No rows left after filtering; relax MIN_CLASS_SAMPLES or check CSV.")

        self.y = pd.Series(t2)
        strat = t2 if len(np.unique(t2)) > 1 else None
        try:
            split = train_test_split(
                Xr,
                t2,
                t3,
                t4,
                y23,
                y234,
                test_size=Config.TEST_SIZE,
                random_state=Config.RANDOM_STATE,
                stratify=strat,
            )
            (
                X_train,
                X_test,
                y2_tr,
                y2_te,
                y3_tr,
                y3_te,
                y4_tr,
                y4_te,
                y23_tr,
                y23_te,
                y234_tr,
                y234_te,
            ) = split
        except ValueError:
            split = train_test_split(
                Xr,
                t2,
                t3,
                t4,
                y23,
                y234,
                test_size=Config.TEST_SIZE,
                random_state=Config.RANDOM_STATE,
                stratify=None,
            )
            (
                X_train,
                X_test,
                y2_tr,
                y2_te,
                y3_tr,
                y3_te,
                y4_tr,
                y4_te,
                y23_tr,
                y23_te,
                y234_tr,
                y234_te,
            ) = split

        self.X_train = X_train
        self.X_test = X_test
        self.y2_train = y2_tr
        self.y2_test = y2_te
        self.y3_train = y3_tr
        self.y3_test = y3_te
        self.y4_train = y4_tr
        self.y4_test = y4_te
        self.y23_train = y23_tr
        self.y23_test = y23_te
        self.y234_train = y234_tr
        self.y234_test = y234_te

        self.y_train = self.y2_train
        self.y_test = self.y2_test

    def set_chain_target(self, level: str) -> None:
        if level == "t2":
            self.y_train = self.y2_train
            self.y_test = self.y2_test
        elif level == "t23":
            self.y_train = self.y23_train
            self.y_test = self.y23_test
        elif level == "t234":
            self.y_train = self.y234_train
            self.y_test = self.y234_test
        else:
            raise ValueError(f"Unknown chain level: {level}")

    def get_type(self):
        return self.y

    def get_X_train(self):
        return self.X_train

    def get_X_test(self):
        return self.X_test

    def get_type_y_train(self):
        return self.y_train

    def get_type_y_test(self):
        return self.y_test

    def get_train_df(self):
        return self.full_df

    def get_embeddings(self):
        return self.embeddings

    def get_type_test_df(self):
        return self.full_df
