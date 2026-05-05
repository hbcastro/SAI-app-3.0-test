"""Split preprocessed data into train, validation, and test sets."""

import logging

from utils.data.io import load_parquet_data, save_df_as_parquet
from utils.dvc.dvclogging import configure_logging
from utils.dvc.params import get_params
from utils.features.featureengineering import data_split


def _main():
    configure_logging()
    params = get_params()

    INPUT_DATA_PATH = params["preprocessed_data_path"]
    OUTPUT_DATA_PATHS = params["filepaths"]

    RATIOS = params["ratios"]

    logging.info("========== SPLITING DATA ==========\n")

    df = load_parquet_data(INPUT_DATA_PATH)
    logging.info(f"Data loaded from {INPUT_DATA_PATH}")

    df_train, df_valid, df_test = data_split(df, RATIOS)
    logging.info(f"Data splitted to train/valid/test with ratios: {RATIOS}")

    save_df_as_parquet(df_train, OUTPUT_DATA_PATHS[0])
    save_df_as_parquet(df_valid, OUTPUT_DATA_PATHS[1])
    save_df_as_parquet(df_test, OUTPUT_DATA_PATHS[2])
    logging.info(
        "saved to:\n"
        f"     {OUTPUT_DATA_PATHS[0]}\n"
        f"     {OUTPUT_DATA_PATHS[1]}\n"
        f"     {OUTPUT_DATA_PATHS[2]}\n"
    )

    logging.info("========== DATA SPLITTED ==========\n")


if __name__ == "__main__":
    _main()
