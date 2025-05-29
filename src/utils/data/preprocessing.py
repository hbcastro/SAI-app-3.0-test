"""
to-do
"""

from __future__ import annotations

import logging
from typing import Iterable

import pandas as pd

logger = logging.getLogger(__name__)


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replaces known null values.
    Keeps text columns as strings.
    """
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    df[text_cols] = (
        df[text_cols]
        .replace(["NULL", "null", "NaN", "nan", "None", " "], pd.NA)
        .fillna(pd.NA)
    )
    return df


INVALID_TOKENS = {
    "no, loop offline",
    "no, unit offline",
    "no data",
    "No Data",
    "bad input",
    "bad",
}


def clean_invalid_tokens(
    df: pd.DataFrame,
    invalid_tokens: set[str] | None = None,
) -> pd.DataFrame:
    """Replaces invalid tokens only in text columns"""
    invalid_tokens = invalid_tokens or INVALID_TOKENS
    invalid_tokens = {t.lower() for t in invalid_tokens}

    obj_cols = df.select_dtypes(include="object").columns

    def _replace(x):
        if isinstance(x, str) and x.strip().lower() in invalid_tokens:
            return pd.NA
        return x

    df[obj_cols] = df[obj_cols].applymap(_replace)
    return df


def format_sep_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replaces commas with dots.
    Converts TO float only columns that are actually numeric.
    """
    df = df.replace(",", ".", regex=True)
    for col in df.columns:
        try:
            df[col] = df[col].astype(float)
        except (ValueError, TypeError):
            # mantém como estava (ex.: timestamp, string etc.)
            continue
    return df


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """removes non-alphanumeric symbols."""
    df.columns = (
        df.columns.str.strip()
        .str.replace(" ", "_")
        .str.replace(r"[^\w]", "", regex=True)
    )
    return df


def harmonize_timestamp(
        df: pd.DataFrame, candidate_cols: Iterable[str]) -> pd.DataFrame:
    """Converts the first suitable column found to
    datetime (with coercion)."""
    for c in candidate_cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
            return df
    logger.info("Nenhuma coluna de tempo encontrada")
    return df


SECADORES_HEADERS = [
    "Timestamp", "142_SI90_I_01_WIT", "142_SECAGEM_FT43_Y_01_AT",
    "142_SECAGEM_FT44_Y_01_AT", "142_QE06_I_01_FIT", "142_FE03_QE06_I_02_PIT",
    "142_VT96_I_01_FIT", "142_VT96_I_01_PIT", "142_MO_QE06_01_E_01_FUNC",
    "142_SECAGEM_SE11_Y_01_TT", "142_SE11_I_01_PIT", "142_TC75_I_01_TT",
    "142_SI91_I_01_WIT", "142_MO_QE07_01_E_01_FUNC", "142_QE07_I_01_FIT",
    "142_FE03_QE07_I_02_PIT", "142_VT95_I_01_FIT", "142_VT95_I_01_PIT",
    "142_SECAGEM_SE12_Y_01_TT", "142_SE12_I_01_PIT", "142_TC76_I_01_TT",
]

MAGN_HEADERS = [
    "Timestamp", "142_SI92_I_01_WIT", "142_SI93_I_01_WIT",
    "142_SECAGEM_AD14_Y_01_FIT", "142_SECAGEM_AD14_Y_01_SIT",
    "142_SI94_I_01_WIT",
]

RENAME_HEADERS = {
    "PIMS - Secadores": SECADORES_HEADERS,
    "PIMS - Sep. Magnetica": MAGN_HEADERS,
}


def rename_specific_columns(df: pd.DataFrame, file_stem: str) -> pd.DataFrame:
    """
    Applies correct headers for known files
    and removes the redundant first row.
    """
    if file_stem in RENAME_HEADERS:
        df.columns = RENAME_HEADERS[file_stem]
        df = df.iloc[1:].reset_index(drop=True)
    return df


def full_preprocess(
    df: pd.DataFrame,
    *,
    file_stem: str,
    timestamp_candidates: list[str],
) -> pd.DataFrame:
    """Single pipeline used by the data loading stage"""
    df = (
        df.pipe(normalize_dataframe)
          .pipe(clean_invalid_tokens)
          .pipe(clean_column_names)
          .pipe(format_sep_numeric_columns)
          .pipe(rename_specific_columns, file_stem=file_stem)
          .pipe(harmonize_timestamp, candidate_cols=timestamp_candidates)
    )

    if "index" in df.columns:
        df = df.drop(columns="index")

    return df
