# Controller: orchestrates preprocessing, embeddings, data encapsulation, and modelling.
from __future__ import annotations

import random

import numpy as np
import pandas as pd

from Config import Config
from embeddings import get_tfidf_embd
from modelling.data_model import Data
from modelling.hierarchical_modelling import run_hierarchical
from modelling.modelling import run_chained_multioutput
from preprocess import de_duplication, get_input_data, noise_remover, translate_to_en

seed = Config.RANDOM_STATE
random.seed(seed)
np.random.seed(seed)


def load_data() -> pd.DataFrame:
    return get_input_data()


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = de_duplication(df)
    df = noise_remover(df)
    df[Config.TICKET_SUMMARY] = translate_to_en(df[Config.TICKET_SUMMARY].tolist())
    return df


def get_embeddings(df: pd.DataFrame):
    X = get_tfidf_embd(df)
    return X, df


def get_data_object(X, df: pd.DataFrame) -> Data:
    return Data(X, df)


def perform_modelling(data: Data, df: pd.DataFrame) -> None:
    _ = df
    run_chained_multioutput(data)
    run_hierarchical(data)


if __name__ == "__main__":
    df = load_data()
    df = preprocess_data(df)
    df[Config.INTERACTION_CONTENT] = df[Config.INTERACTION_CONTENT].astype("U")
    df[Config.TICKET_SUMMARY] = df[Config.TICKET_SUMMARY].astype("U")

    X, _ = get_embeddings(df)
    data = get_data_object(X, df)
    perform_modelling(data, df)
