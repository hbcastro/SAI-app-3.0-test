"""Select features from the preprocessed dataset for model training."""

import logging

from utils.data.io import load_parquet_data, save_df_as_parquet
from utils.dvc.dvclogging import configure_logging
from utils.dvc.params import get_params
from utils.features.featureengineering import (
    feature_selection,
    save_selected_feat_to_list,
)


def _main():
    configure_logging()
    params = get_params()

    INPUT_DATA_PATH = params["data_to_select_path"]
    SPLITTED_DATA_PATHS = params["splitted_data_path"]
    FS_METHOD = params["method"]
    TARGET = params["target"]
    RF_PARAMS = params["Random_Forest_params"]
    CONSIDER_IRON_CONCENTRATE = params["consider_iron_concentrate"]
    N_FEATURES = params["n_features"]
    SELECTED_FEAT_PATH = params["selected_data_path"]
    MODEL_DATA_PATH = params["model_data_path"]

    logging.info("========== SELECTING FEATURES ==========\n")

    df_preprocessed = load_parquet_data(INPUT_DATA_PATH)
    logging.info(f"Preprocessed df loaded from {INPUT_DATA_PATH}")

    selected_features = feature_selection(
        df_preprocessed,
        FS_METHOD,
        TARGET,
        RF_PARAMS,
        CONSIDER_IRON_CONCENTRATE,
        N_FEATURES,
    )

    if CONSIDER_IRON_CONCENTRATE:
        logging.info(
            f"{len(selected_features)} features selected using {FS_METHOD} "
            "and considering % Iron Concentrate"
        )
    else:
        logging.info(
            f"{len(selected_features)} features selected using {FS_METHOD} "
            "and not considering % Iron Concentrate"
        )

    save_selected_feat_to_list(selected_features, SELECTED_FEAT_PATH)
    logging.info(f"List of selected features saved to {SELECTED_FEAT_PATH}\n")

    df_model_train = load_parquet_data(SPLITTED_DATA_PATHS[0])[
        selected_features
    ]
    df_model_valid = load_parquet_data(SPLITTED_DATA_PATHS[1])[
        selected_features
    ]
    df_model_test = load_parquet_data(SPLITTED_DATA_PATHS[2])[
        selected_features
    ]

    save_df_as_parquet(df_model_train, MODEL_DATA_PATH[0])
    save_df_as_parquet(df_model_valid, MODEL_DATA_PATH[1])
    save_df_as_parquet(df_model_test, MODEL_DATA_PATH[2])

    logging.info(
        "Data with selected features saved to:\n"
        f"{MODEL_DATA_PATH[0]}\n"
        f"{MODEL_DATA_PATH[1]}\n"
        f"{MODEL_DATA_PATH[2]}\n"
    )

    logging.info("========== FEATURES SELECTED ==========\n")


if __name__ == "__main__":
    _main()
