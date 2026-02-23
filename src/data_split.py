from utils.data.io import load_parquet_data
from utils.features.featureengineering import data_split
from utils.dvc.dvclogging import configure_logging
from utils.dvc.params import get_params
import logging


if __name__ == "__main__":
    
    configure_logging()
    params = get_params()

    INPUT_DATA_PATH = params["preprocessed_data_path"]
    OUTPUT_DATA_PATHS = params["filepaths"]

    RATIOS = params["ratios"]

    logging.info("========== SPLITING DATA ==========\n")

    df = load_parquet_data(INPUT_DATA_PATH)
    logging.info(f"Data loaded from {INPUT_DATA_PATH}")

    data_split(df, RATIOS, OUTPUT_DATA_PATHS)
    logging.info(f"Data splitted with raios [{RATIOS}] and saved to:\n"
                 f"{OUTPUT_DATA_PATHS}\n")

    logging.info("========== DATA SPLITTED ==========\n")
