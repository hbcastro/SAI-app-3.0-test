"""
to-do
"""
from __future__ import annotations
from pathlib import Path
from typing import Generator
import logging

import pandas as pd
import openpyxl as opx

logger = logging.getLogger(__name__)


def _read_xlsx_openpyxl(path: Path) -> pd.DataFrame:
    """
    Reads ALL data from an .xlsx file using
    openpyxl (safe mode for large files)
    """
    wb = opx.load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    data = list(ws.values)
    if not data:
        return pd.DataFrame()

    header, *rows = data
    return pd.DataFrame(rows, columns=header)


def _read_csv_in_chunks(
    path: Path,
    chunk_size: int,
) -> Generator[pd.DataFrame, None, None]:
    """Reading large CSV in chuncks."""
    for chunk in pd.read_csv(
        path,
        sep=None,          # detecção automática do separador
        engine="python",
        chunksize=chunk_size,
        dtype=str,         # garante tudo como string
        keep_default_na=False,
        na_values=["", " ", "NULL", "NaN", "nan"],
    ):
        yield chunk


def load_file(path: Path, *, chunk_size: int) -> pd.DataFrame:
    """
    Loads .csv or .xlsx into a single DataFrame.
    Returns the raw DataFrame (without preprocessing).
    """
    suffix = path.suffix.lower()

    if suffix == ".xlsx":
        logger.info(f"Lendo planilha: {path.name}")
        return _read_xlsx_openpyxl(path)

    if suffix == ".csv":
        logger.info(f"Lendo CSV em chunks: {path.name}")
        df_final = pd.concat(_read_csv_in_chunks(
            path, chunk_size), ignore_index=True)
        return df_final

    raise ValueError(f"Extensão não suportada: {path}")


def _fix_mixed_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detects columns with dtype==object that contain mixed types
    (e.g., str + int). Converts only those columns to string,
    preventing errors when saving to Parquet.
    """
    obj_cols = df.select_dtypes(include="object").columns

    for col in obj_cols:
        # tipos Python diferentes presentes na série
        unique_types = {type(v)
                        for v in df[col].dropna().head(50)}  # amostra 50
        if len(unique_types) > 1:
            # só esta coluna vira string
            try:
                df[col] = df[col].astype("string[pyarrow]")
            except (TypeError, ValueError):
                df[col] = df[col].astype("string")

    return df


def save_parquet(df: pd.DataFrame, out_path: Path) -> None:
    """
    Saves DataFrame to Parquet.
    Fixes mixed `object` columns, but does not modify
    numeric/boolean columns that are already correct.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = _fix_mixed_object_columns(df.copy())

    df.to_parquet(out_path, index=False,
                  engine="pyarrow", compression="snappy")
