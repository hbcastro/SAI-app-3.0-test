"""
to-do
"""

from pathlib import Path
import logging

from utils.dvc.params import get_params
from utils.data.io import load_file, save_parquet
from utils.data.preprocessing import full_preprocess

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

params = get_params("data_loading")


def main() -> None:
    """
    to-do
    """
    input_dir = Path(params["raw_files_path"])
    output_dir = Path(params["interim_parquet_path"])

    chunk_size = params["chunk_size"]
    files = params["files"]
    timestamp_cols = params.get(
        "timestamp_columns",
        ["Timestamp",
         "Timestamps",
         "Date",
         "Período da amostra",
         "Hora de início"],
    )

    for filename in files:
        path_in = input_dir / filename

        try:
            df = load_file(path_in, chunk_size=chunk_size)
            df = full_preprocess(
                df,
                file_stem=path_in.stem,
                timestamp_candidates=timestamp_cols,
            )
            save_parquet(df, output_dir / f"{path_in.stem}.parquet")

        except Exception as exc:
            logger.exception(f"Erro processando {filename}: {exc}")


if __name__ == "__main__":
    main()
