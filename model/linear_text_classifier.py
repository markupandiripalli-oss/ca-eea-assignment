from __future__ import annotations

import random

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.svm import LinearSVC

from Config import Config
from model.base import BaseModel

seed = Config.RANDOM_STATE
np.random.seed(seed)
random.seed(seed)


class LinearTextClassifier(BaseModel):
    """
    Sparse linear model on TF-IDF — strong default for high-dimensional text
    (avoids dense conversion; usually outperforms RF on TF-IDF at similar cost).
    """

    def __init__(self, model_name: str, embeddings=None, y=None) -> None:
        super().__init__()
        self.model_name = model_name
        self.mdl = LinearSVC(
            C=Config.LINEAR_SVC_C,
            class_weight="balanced",
            max_iter=Config.LINEAR_MAX_ITER,
            dual=False,
            random_state=seed,
        )
        self.predictions = np.array([])
        self.data_transform()

    def train(self, data) -> None:
        X = data.X_train
        y = data.y_train
        self.mdl.fit(X, y)

    def predict(self, data) -> None:
        self.predictions = self.mdl.predict(data.X_test)

    def print_results(self, data) -> None:
        acc = accuracy_score(data.y_test, self.predictions)
        f1_macro = f1_score(data.y_test, self.predictions, average="macro", zero_division=0)
        print(f"\n=== {self.model_name} (LinearSVC) ===")
        print(f"Accuracy: {acc:.4f}  |  Macro F1: {f1_macro:.4f}")
        print(classification_report(data.y_test, self.predictions, zero_division=0))

    def data_transform(self) -> None:
        return
