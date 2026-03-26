from __future__ import annotations

import random
from typing import Dict, Tuple

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.svm import LinearSVC

from Config import Config
from modelling.data_model import Data

seed = Config.RANDOM_STATE
np.random.seed(seed)
random.seed(seed)

#This is a  new linear SVC instance for each branch, to avoid issues with partial fitting and class imbalance in branches.
def _new_linear():
    return LinearSVC(
        C=Config.LINEAR_SVC_C,
        class_weight="balanced",
        max_iter=Config.LINEAR_MAX_ITER,
        dual=False,
        random_state=seed,
    )


def _fit_branch_clf(X_branch, y_branch):
    """LinearSVC needs >=2 classes; use DummyClassifier for single-class leaves."""
    if len(np.unique(y_branch)) < 2:
        clf = DummyClassifier(strategy="most_frequent")
        clf.fit(X_branch, y_branch)
        return clf
    clf = _new_linear()
    clf.fit(X_branch, y_branch)
    return clf


class HierarchicalMultiLabelModel:
    """
    Design choice 2: separate LinearSVC instances per branch (sparse features).
    """

    def __init__(self, min_branch: int | None = None) -> None:
        self.min_branch = min_branch or Config.MIN_CLASS_SAMPLES
        self.root: LinearSVC | None = None
        self.t3_models: Dict[str, object] = {}
        self.t4_models: Dict[Tuple[str, str], object] = {}

    def fit(self, data: Data) -> None:
        X = data.X_train
        y2 = data.y2_train
        y3 = data.y3_train
        y4 = data.y4_train

        self.root = _new_linear()
        self.root.fit(X, y2)

        self.t3_models.clear()
        self.t4_models.clear()

        for c2 in np.unique(y2):
            m = y2 == c2
            if m.sum() < self.min_branch:
                continue
            self.t3_models[str(c2)] = _fit_branch_clf(X[m], y3[m])

            for c3 in np.unique(y3[m]):
                m2 = m & (y3 == c3)
                if m2.sum() < self.min_branch:
                    continue
                self.t4_models[(str(c2), str(c3))] = _fit_branch_clf(X[m2], y4[m2])

    def predict(self, data: Data) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = data.X_test
        assert self.root is not None
        p2: list[str] = []
        p3: list[str] = []
        p4: list[str] = []
        for i in range(X.shape[0]):
            xi = X[i : i + 1]
            c2 = str(self.root.predict(xi)[0])
            p2.append(c2)
            clf3 = self.t3_models.get(c2)
            if clf3 is None:
                p3.append("")
                p4.append("")
                continue
            c3 = str(clf3.predict(xi)[0])
            p3.append(c3)
            clf4 = self.t4_models.get((c2, c3))
            if clf4 is None:
                p4.append("")
                continue
            p4.append(str(clf4.predict(xi)[0]))
        return np.array(p2), np.array(p3), np.array(p4)

    def evaluate(self, data: Data) -> None:
        p2, p3, p4 = self.predict(data)
        t2, t3, t4 = data.y2_test, data.y3_test, data.y4_test
        sep = Config.CHAIN_SEP

        print("\n=== Hierarchical: Type 2 (LinearSVC) ===")
        print(f"Accuracy: {accuracy_score(t2, p2):.4f}  |  Macro F1: {f1_score(t2, p2, average='macro', zero_division=0):.4f}")
        print(classification_report(t2, p2, zero_division=0))

        true23 = np.array([f"{a}{sep}{b}" for a, b in zip(t2, t3)])
        pred23 = np.array([f"{a}{sep}{b}" for a, b in zip(p2, p3)])
        mask23 = (p3 != "") & (t3 != "")
        print("\n=== Hierarchical: Type 2 + Type 3 (rows with valid Type 3 prediction) ===")
        if mask23.any():
            print(
                f"Accuracy: {accuracy_score(true23[mask23], pred23[mask23]):.4f}  |  Macro F1: "
                f"{f1_score(true23[mask23], pred23[mask23], average='macro', zero_division=0):.4f}"
            )
        else:
            print("No valid Type 3 predictions.")

        true234 = np.array([f"{a}{sep}{b}{sep}{c}" for a, b, c in zip(t2, t3, t4)])
        pred234 = np.array([f"{a}{sep}{b}{sep}{c}" for a, b, c in zip(p2, p3, p4)])
        mask234 = p4 != ""
        print("\n=== Hierarchical: Type 2 + Type 3 + Type 4 (rows with valid Type 4 prediction) ===")
        if mask234.any():
            print(
                f"Accuracy: {accuracy_score(true234[mask234], pred234[mask234]):.4f}  |  Macro F1: "
                f"{f1_score(true234[mask234], pred234[mask234], average='macro', zero_division=0):.4f}"
            )
        else:
            print("No rows with complete hierarchical predictions.")


def run_hierarchical(data: Data) -> HierarchicalMultiLabelModel:
    model = HierarchicalMultiLabelModel()
    model.fit(data)
    model.evaluate(data)
    return model
