from __future__ import annotations

import html
import re
from typing import List

import pandas as pd

from Config import Config
from utils import as_clean_str


def get_input_data() -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for name in Config.CSV_FILES:
        path = Config.DATA_DIR / name
        if not path.exists():
            continue
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        df["_source_file"] = name
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No CSV files found in {Config.DATA_DIR}")
    out = pd.concat(frames, ignore_index=True)
    for col in [
        Config.TICKET_SUMMARY,
        Config.INTERACTION_CONTENT,
        Config.TYPE_1,
        Config.TYPE_2,
        Config.TYPE_3,
        Config.TYPE_4,
    ]:
        if col not in out.columns:
            out[col] = ""
    return out


def de_duplication(df: pd.DataFrame) -> pd.DataFrame:
    keys = [c for c in ("Ticket id", "Interaction id") if c in df.columns]
    if keys:
        return df.drop_duplicates(subset=keys, keep="first").reset_index(drop=True)
    return df.drop_duplicates().reset_index(drop=True)


def noise_remover(df: pd.DataFrame) -> pd.DataFrame:
    for col in (Config.TICKET_SUMMARY, Config.INTERACTION_CONTENT):
        if col not in df.columns:
            continue
        s = df[col].map(as_clean_str)
        s = s.map(lambda t: html.unescape(t))
        s = s.map(lambda t: re.sub(r"\s+", " ", t).strip())
        df[col] = s
    return df


def translate_to_en(texts: List[str]) -> List[str]:
    """
    Optional translation to English. Keeps originals if optional translator is unavailable
    (no network / dependency).
    """
    try:
        from deep_translator import GoogleTranslator  # type: ignore

        translator = GoogleTranslator(source="auto", target="en")
        out: List[str] = []
        for t in texts:
            if not t or len(t) < 3 or _mostly_ascii(t):
                out.append(t)
                continue
            try:
                out.append(translator.translate(t))
            except Exception:
                out.append(t)
        return out
    except Exception:
        return list(texts)


def _mostly_ascii(text: str, threshold: float = 0.9) -> bool:
    if not text:
        return True
    ascii_count = sum(1 for c in text if ord(c) < 128)
    return (ascii_count / max(len(text), 1)) >= threshold
