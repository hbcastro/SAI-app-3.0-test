"""Preprocess raw data for the DVC pipeline."""

import logging

from utils.data.io import load_csv_data, save_df_as_parquet
from utils.data.preprocessing import aggregate_data, insert_lag
from utils.dvc.dvclogging import configure_logging
from utils.dvc.params import get_params


def _main():
    configure_logging()
    params = get_params()

    RAW_PATH = params["raw_data_path"]
    PROCESSED_PATH = params["preprocessed_data_path"]

    RESAMPLE_TIME = params["aggregate_by"]
    AGG_METHOD = params["aggregate_with"]

    SHIFTED_FEATURES = params["use_shifted_features"]

    N_LAGS = params["n_lags"]

    logging.info("========= LOADING AND PREPROCESSING DATA  ========\n")

    raw_df = load_csv_data(RAW_PATH)
    logging.info(f"DataFrame loaded from {RAW_PATH}.")

    agg_df = aggregate_data(raw_df, "1h", "median")
    logging.info(f"Data aggregated by {RESAMPLE_TIME}, using {AGG_METHOD}")

    if SHIFTED_FEATURES:
        shifted_df = insert_lag(agg_df, N_LAGS)
        logging.info(f"New features with 1 to {N_LAGS} lags inserted.")

        save_df_as_parquet(shifted_df, PROCESSED_PATH)
        logging.info(
            "Preprocessed data with lags saved as parquet to "
            f"{PROCESSED_PATH}\n"
        )
    else:
        save_df_as_parquet(agg_df, PROCESSED_PATH)
        logging.info(
            f"Preprocessed data without lags saved as parquet to "
            f"{PROCESSED_PATH}\n"
        )

    logging.info("========= DATA PREPROCESSED SUCCESSFULLY  =========\n")


if __name__ == "__main__":
    _main()
