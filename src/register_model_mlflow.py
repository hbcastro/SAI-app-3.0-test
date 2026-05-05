"""Register a trained model to MLflow."""

import logging

from utils.dvc.dvclogging import configure_logging
from utils.dvc.params import get_params
from utils.mlflow.manage_mlflow import register_mlflow_model


def _main():
    configure_logging()

    logging.info("========== REGISTERYING MODEL ON MLFLOW ==========")

    params = get_params()
    MODEL_RUN_ID = params["best_model_run_id"]
    MODEL_NAME = params["model_name"]
    MODEL_TAGS = params["model_tags"]
    MODEL_ALIAS = params["model_alias"]

    register_mlflow_model(
        model_name=MODEL_NAME,
        model_path=f"runs:/{MODEL_RUN_ID}/best_model",
        model_tags=MODEL_TAGS,
        model_alias=MODEL_ALIAS,
    )

    logging.info("========== MODEL REGISTERED ==========")


if __name__ == "__main__":
    _main()
