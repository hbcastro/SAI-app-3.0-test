"""
Group files stage: according to process
understanding and project decision
"""

from __future__ import annotations
from functools import reduce
from pathlib import Path
from typing import List

import pandas as pd
import logging

from utils.dvc.dvclogging import configure_logging
from utils.dvc.params import get_params


configure_logging()
log = logging.getLogger(__name__)


def _read_and_prepare(path: Path, keep_tags: List[str] | None) -> pd.DataFrame:
    """
    Reads the parquet, renames the first column to 'Timestamp',
    forces datetime and returns only the desired columns.
    """
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_parquet(path, engine="pyarrow").copy()
    ts_col = df.columns[0]
    df.rename(columns={ts_col: "Timestamp"}, inplace=True)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.sort_values("Timestamp").drop_duplicates("Timestamp")

    if keep_tags:
        keep = ["Timestamp"] + keep_tags
        df = df[keep]

    return df


def _outer_merge(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    """
    Outer join on Timestamp, preserving ordering.
    """
    # merge de acordo com correspondência dos registros Timestamps
    # entre as bases
    merged = pd.merge(left, right, on="Timestamp", how="outer", sort=True)
    return merged


def main() -> None:
    """
    to-do
    """
    cfg = get_params("data_aggregation")
    base_dir = Path(cfg["cleaned_dir"])
    out_path = Path(cfg["output_file"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dfs: list[pd.DataFrame] = []

    for src in cfg["sources"]:
        fp = base_dir / f"{src['file']}.parquet"
        tags = src.get("tags") or []  # lista vazia → todas
        log.info("Carregando %s (tags=%s)", fp.name,
                 "ALL" if not tags else len(tags))
        df = _read_and_prepare(fp, tags)
        dfs.append(df)

    # começa pelo 1º DataFrame
    agg_df = reduce(_outer_merge, dfs)
    agg_df = agg_df.sort_values("Timestamp").reset_index(drop=True)

    log.info("Shape final: %s  | Timestamps únicos: %d",
             agg_df.shape, agg_df['Timestamp'].nunique())

    agg_df.to_parquet(out_path, index=False,
                      engine="pyarrow", compression="snappy")
    log.info("Arquivo agregado salvo em %s", out_path)


if __name__ == "__main__":
    main()
