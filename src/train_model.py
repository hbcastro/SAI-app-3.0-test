import logging

from utils.data.io import load_parquet_data
from utils.dvc.dvclogging import configure_logging
from utils.dvc.params import get_params
from utils.models.modeling import (
    load_model,
    save_model,
    save_to_json,
    separate_inputs_outputs,
    train_and_evaluate_xgboost,
)

if __name__ == "__main__":
    configure_logging()
    params = get_params()

    GRID_SEARCH = params["grid_search"]
    MODEL_PARAMS_PATH = params["model_params_path"]
    TRAIN_DATA_PATH = params["model_train_data_path"]
    VALID_DATA_PATH = params["model_valid_data_path"]
    TARGET = params["target"]

    ERROR_METRICS_PATH = params["error_metrics_path"]
    MODEL_PREDS_PATH = params["model_preds_path"]
    MODEL_PATH = params["model_path"]

    MLFLOW_EXPERIMENT_NAME = params["mlflow_experiment_name"]
    MLFLOW_EXPERIMENT_TAGS = params["mlflow_experiment_tags"]
    MLFLOW_ARTIFACT_LOCATION = params["mlflow_artifact_location"]
    MLFLOW_AUTOLOG = params["mlflow_autolog"]

    if GRID_SEARCH:
        GRID_PARAMS = params["grid_params"]
        RANDOM_STATE = params["random_state"]
        N_SPLITS_CV = params["n_splits_cv"]
        SCORING_FUNC = params["scoring_func"]

        logging.info("========== TRAINING THE MODEL ==========\n")

        df_train = load_parquet_data(TRAIN_DATA_PATH)
        X_train, y_train = separate_inputs_outputs(df_train, TARGET)

        df_valid = load_parquet_data(VALID_DATA_PATH)
        X_valid, y_valid = separate_inputs_outputs(df_valid, TARGET)
        logging.info(
            "Data from training and validation loaded from:\n"
            f"{TRAIN_DATA_PATH}\n"
            f"{VALID_DATA_PATH}\n"
        )

        XGB_model, valid_predictions = train_and_evaluate_xgboost(
            GRID_PARAMS,
            X_train,
            y_train,
            X_valid,
            y_valid,
            RANDOM_STATE,
            N_SPLITS_CV,
            SCORING_FUNC,
            MLFLOW_EXPERIMENT_NAME,
            MLFLOW_EXPERIMENT_TAGS,
            MLFLOW_ARTIFACT_LOCATION,
            MLFLOW_AUTOLOG,
        )
        logging.info("Grid search done.")

        model_params = XGB_model.get_params()

        save_to_json(model_params, MODEL_PARAMS_PATH)

        save_model(XGB_model, MODEL_PATH)

        logging.info(
            f"Model and its parameters saved to:\n"
            f"{MODEL_PATH}\n"
            f"{MODEL_PARAMS_PATH}"
        )

        logging.info("========== MODEL TRAINED ==========\n")

    else:
        df_train = load_parquet_data(TRAIN_DATA_PATH)
        X_train, y_train = separate_inputs_outputs(df_train, TARGET)

        df_valid = load_parquet_data(VALID_DATA_PATH)
        X_valid, y_valid = separate_inputs_outputs(df_valid, TARGET)

        logging.info("========== USING PRE-TRAINED MODEL==========\n")
        XGB_model = load_model(MODEL_PATH)

        valid_predictions = XGB_model.predict(X_valid)

        model_params = XGB_model.get_params()

        save_to_json(model_params, MODEL_PARAMS_PATH)

        logging.info(f"Model parameters saved to: {MODEL_PARAMS_PATH}\n")

        logging.info("========== TRAINED MODEL SELECTED ==========\n")
