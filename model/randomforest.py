from __future__ import annotations

import random

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

from Config import Config
from model.base import BaseModel

seed = Config.RANDOM_STATE
np.random.seed(seed)
random.seed(seed)


class RandomForest(BaseModel):
    def __init__(self, model_name: str, embeddings=None, y=None) -> None:
        super().__init__()
        self.model_name = model_name
        self.mdl = RandomForestClassifier(
            n_estimators=300,
            random_state=seed,
            class_weight="balanced_subsample",
            n_jobs=-1,
        )
        self.predictions = np.array([])
        self.data_transform()

    def train(self, data) -> None:
        X = data.X_train
        y = data.y_train
        if hasattr(X, "toarray"):
            X = X.toarray()
        self.mdl.fit(X, y)

    def predict(self, data) -> None:
        X = data.X_test
        if hasattr(X, "toarray"):
            X = X.toarray()
        self.predictions = self.mdl.predict(X)

    def print_results(self, data) -> None:
        acc = accuracy_score(data.y_test, self.predictions)
        print(f"\n=== {self.model_name} ===")
        print(f"Accuracy: {acc:.4f}")
        print(classification_report(data.y_test, self.predictions, zero_division=0))

    def data_transform(self) -> None:
        return
