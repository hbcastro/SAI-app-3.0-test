import logging
from src.utils.data.io import load_csv_data
from src.utils.dvc.dvclogging import configure_logging
from src.utils.dvc.params import get_params

configure_logging()
params = get_params()

FILEPATH = params["filepath"]

logging.info("=============== PREPROCESSING DATA  ===============")
raw_df = load_csv_data(FILEPATH)

logging.info("========= DATA PREPROCESSED SUCCESSFULLY  =========")
