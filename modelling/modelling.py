from __future__ import annotations

from modelling.data_model import Data
from model.linear_text_classifier import LinearTextClassifier

_CHAIN_LEVELS = (
    ("Chained: Type 2 only", "t2"),
    ("Chained: Type 2 + Type 3", "t23"),
    ("Chained: Type 2 + Type 3 + Type 4", "t234"),
)


def run_chained_multioutput(data: Data) -> None:
    """
    Design choice 1: one linear classifier per chained target (sparse TF-IDF).
    """
    for title, level in _CHAIN_LEVELS:
        data.set_chain_target(level)
        model = LinearTextClassifier(title)
        model.train(data)
        model.predict(data)
        model.print_results(data)


def model_predict(data: Data, df, name: str) -> None:
    _ = df, name
    run_chained_multioutput(data)


def model_evaluate(model: LinearTextClassifier, data: Data) -> None:
    model.print_results(data)
