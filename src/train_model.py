import logging
import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
)
from utils.dvc.dvclogging import configure_logging
from utils.dvc.params import get_params
from utils.data.io import load_parquet_data
from utils.models.modeling import (
    train_and_evaluate_xgboost,
    separate_inputs_outputs,
    save_to_json,
)


if __name__ == "__main__":
    configure_logging()
    params = get_params()
    
    GRID_SEARCH = params["grid_search"]
    MODEL_PARAMS_PATH = params["model_params_path"]

    if GRID_SEARCH:

        GRID_PARAMS = params["grid_params"]
        TARGET = params["target"]
        TRAIN_DATA_PATH = params["model_train_data_path"]
        VALID_DATA_PATH = params["model_valid_data_path"]
        RANDOM_STATE = params["random_state"]
        N_SPLITS_CV = params["n_splits_cv"]
        SCORING_FUNC = params["scoring_func"]

        ERROR_METRICS_PATH = params["error_metrics_path"]
        MODEL_PREDS_PATH = params["model_preds_path"]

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

        XGB_model, valid_predictions, metric_value = train_and_evaluate_xgboost(
            GRID_PARAMS,
            X_train,
            y_train,
            X_valid,
            y_valid,
            RANDOM_STATE,
            N_SPLITS_CV,
            SCORING_FUNC,
        )
        logging.info("Grid search done.")

        model_params = XGB_model.get_params()
        errors = {
            "mae": mean_absolute_error(y_valid, valid_predictions),
            "mse": mean_squared_error(y_valid, valid_predictions),
            "rmse": root_mean_squared_error(y_valid, valid_predictions),
        }

        save_to_json(model_params, MODEL_PARAMS_PATH)
        np.save(MODEL_PREDS_PATH, valid_predictions)
        save_to_json(errors, ERROR_METRICS_PATH)

        logging.info("Model parameters, predictions and metrics saved to:\n"
                    f"{MODEL_PARAMS_PATH}\n"
                    f"{MODEL_PREDS_PATH}\n"
                    f"{ERROR_METRICS_PATH}\n")
        
        logging.info("========== MODEL TRAINED ==========\n")

    else:
        logging.info("========== USING PRE-TRAINED MODEL==========\n")
        logging.info(f"Model will be loaded from {MODEL_PARAMS_PATH}")
        logging.info("========== MODEL SELECTED ==========\n")