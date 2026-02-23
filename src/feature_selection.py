from utils.data.io import load_parquet_data, save_df_as_parquet
from utils.features.featureengineering import feature_selection
from utils.dvc.dvclogging import configure_logging
from utils.dvc.params import get_params
import logging

if __name__ == "__main__":
    configure_logging()
    params = get_params()

    INPUT_DATA_PATH = params["preprocessed_data_path"]
    FS_METHOD = params["method"]
    TARGET = params["target"]
    RF_PARAMS = params["Random_Forest_params"]
    CONSIDER_IRON_CONCENTRATE = params["consider_iron_concentrate"]
    N_FEATURES = params["n_features"]
    OUTPUT_DATA_PATH = params["selected_data_path"]

    logging.info("========== SELECTING FEATURES ==========\n")

    df_preprocessed = load_parquet_data(INPUT_DATA_PATH)
    logging.info(f"Preprocessed df loaded from {INPUT_DATA_PATH}")

    df_selected = feature_selection(
        df_preprocessed,
        FS_METHOD,
        TARGET,
        RF_PARAMS,
        CONSIDER_IRON_CONCENTRATE,
        N_FEATURES,
    )

    if CONSIDER_IRON_CONCENTRATE:
        logging.info(
            f"{len(df_selected.columns)} features selected using {FS_METHOD} and considering % Iron Concentrate"
        )
    else:
        logging.info(
            f"{len(df_selected.columns)} features selected using {FS_METHOD} and not considering % Iron Concentrate"
        )

    save_df_as_parquet(df_selected, OUTPUT_DATA_PATH)

    logging.info(f"Data with selected features saved to {OUTPUT_DATA_PATH}\n")

    logging.info("========== FEATURES SELECTED ==========\n")
