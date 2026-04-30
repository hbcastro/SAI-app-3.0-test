import logging

from utils.data.io import load_parquet_data
from utils.dvc.dvclogging import configure_logging
from utils.dvc.params import get_params
from utils.evaluation.model_eval import evaluate_prediction
from utils.models.modeling import (
    load_model,
    save_to_json,
    separate_inputs_outputs,
)

if __name__ == "__main__":
    configure_logging()
    params = get_params()

    MODEL_PATH = params["model_path"]
    DATASETS_TO_EVAL = params["datasets_to_eval"]
    TARGET = params["target"]

    FIGURES_FOLDER_PATH = params["figures_folder_path"]
    METRICS_FOLDER_PATH = params["metrics_folder_path"]

    logging.info("=========== EVALUATING MODEL ============\n")

    logging.info(f"Loading model from {MODEL_PATH}.\n")

    #FIXME: Use only run_id saved at train_model stage to load model and log
    #       more metrics and figures inside evaluate_prediction() function

    XGB_model = load_model(MODEL_PATH)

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
