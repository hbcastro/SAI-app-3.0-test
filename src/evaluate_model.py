"""Evaluate model predictions using configured DVC and MLflow utilities."""

import logging

import mlflow

from utils.data.io import load_parquet_data
from utils.dvc.dvclogging import configure_logging
from utils.dvc.params import get_params
from utils.evaluation.model_eval import evaluate_prediction
from utils.models.modeling import (
    load_mlflow_model_by_run_id,
    save_to_json,
    separate_inputs_outputs,
)


def _main():
    configure_logging()
    params = get_params()

    MODEL_PATH = params["model_path"]
    DATASETS_TO_EVAL = params["datasets_to_eval"]
    TARGET = params["target"]

    FIGURES_FOLDER_PATH = params["figures_folder_path"]
    METRICS_FOLDER_PATH = params["metrics_folder_path"]

    BEST_MODEL_RUN_ID = params["best_model_run_id"]

    logging.info("=========== EVALUATING MODEL ============\n")

    logging.info(f"Loading model from run {BEST_MODEL_RUN_ID}.\n")

    XGB_model, _ = load_mlflow_model_by_run_id(BEST_MODEL_RUN_ID)

    with mlflow.start_run(run_id=BEST_MODEL_RUN_ID):

        for dataset_name, data_path in DATASETS_TO_EVAL.items():
            logging.info(
                f"Evaluating dataset '{dataset_name}' from {data_path}.\n"
            )
            data = load_parquet_data(data_path)

            data_inputs, data_targets = separate_inputs_outputs(data, TARGET)

            errors = evaluate_prediction(
                data_inputs,
                data_targets,
                XGB_model,
                FIGURES_FOLDER_PATH,
                METRICS_FOLDER_PATH,
                dataset_name,
            )

            for metric_name, metric_value in errors.items():
                logging.info(f"{metric_name}: {metric_value}\n")

            save_to_json(
                errors, f"{METRICS_FOLDER_PATH}/{dataset_name}_errors.json"
            )

    logging.info(f"Figures saved to: {FIGURES_FOLDER_PATH}.\n")
    logging.info(f"Metrics saved to: {METRICS_FOLDER_PATH}.\n")

    logging.info("=========== MODEL EVALUATED ===========\n")


if __name__ == "__main__":
    _main()
