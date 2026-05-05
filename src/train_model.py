"""Train and tune an XGBoost model using configured DVC and MLflow utilities."""

import logging

from skopt.space import Integer, Real

from utils.data.io import load_parquet_data
from utils.dvc.dvclogging import configure_logging
from utils.dvc.params import get_params
from utils.models.modeling import (
    load_mlflow_model_by_run_id,
    save_to_json,
    separate_inputs_outputs,
    train_and_evaluate_xgboost,
)


def _main():
    configure_logging()
    params = get_params()

    HYPERPARAM_TUNIG = params["hyperparam_tuning"]
    CV_METHOD = params["cv_method"]
    MODEL_PARAMS_PATH = params["model_params_path"]
    TRAIN_DATA_PATH = params["model_train_data_path"]
    VALID_DATA_PATH = params["model_valid_data_path"]
    TARGET = params["target"]

    ERROR_METRICS_PATH = params["error_metrics_path"]
    MODEL_PREDS_PATH = params["model_preds_path"]

    MLFLOW_EXPERIMENT_NAME = params["mlflow_experiment_name"]
    MLFLOW_EXPERIMENT_TAGS = params["mlflow_experiment_tags"]
    MLFLOW_ARTIFACT_LOCATION = params["mlflow_artifact_location"]
    MLFLOW_AUTOLOG = params["mlflow_autolog"]

    if HYPERPARAM_TUNIG:
        if CV_METHOD == "baysean_opt":
            HYPERPARAMS = params['bayesian_params']
            search_spaces = {}

            for param_name, settings in HYPERPARAMS.items():
                p_type = settings['type']
                p_range = settings['range']

                if p_type == "int":
                    search_spaces[param_name] = Integer(p_range[0], p_range[1])
                elif p_type == "real":
                    prior = settings.get('prior', 'uniform')
                    search_spaces[param_name] = Real(
                        p_range[0],
                        p_range[1],
                        prior=prior
                    )
            HYPERPARAMS = search_spaces
        else:
            HYPERPARAMS = params["grid_params"]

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

        XGB_model, model_params = train_and_evaluate_xgboost(
            hyperparams=HYPERPARAMS,
            train_data_path=TRAIN_DATA_PATH,
            X_train=X_train,
            y_train=y_train,
            val_data_path=VALID_DATA_PATH,
            X_valid=X_valid,
            y_valid=y_valid,
            random_state=RANDOM_STATE,
            n_splits_cv=N_SPLITS_CV,
            scoring_func=SCORING_FUNC,
            cv_method=CV_METHOD,
            mlflow_experiment_name=MLFLOW_EXPERIMENT_NAME,
            mlflow_experiment_tags=MLFLOW_EXPERIMENT_TAGS,
            mlflow_artifact_location=MLFLOW_ARTIFACT_LOCATION,
            mlflow_autolog=MLFLOW_AUTOLOG,
        )
        logging.info("Hyperparameter tuning done.")

        save_to_json(model_params, MODEL_PARAMS_PATH)

        logging.info(
            f"Model parameters saved to: {MODEL_PARAMS_PATH}"
        )

        logging.info("========== MODEL TRAINED ==========\n")

    else:

        BEST_MODEL_RUN_ID = params["best_model_run_id"]

        df_valid = load_parquet_data(VALID_DATA_PATH)
        X_valid, y_valid = separate_inputs_outputs(df_valid, TARGET)

        logging.info("========== USING PRE-TRAINED MODEL==========\n")
        XGB_model, XGB_params = load_mlflow_model_by_run_id(
            log_model_run_id=BEST_MODEL_RUN_ID
        )

        valid_predictions = XGB_model.predict(X_valid)

        save_to_json(XGB_params, MODEL_PARAMS_PATH)

        logging.info(f"Model parameters saved to: {MODEL_PARAMS_PATH}\n")

        logging.info("========== TRAINED MODEL SELECTED ==========\n")


if __name__ == "__main__":
    _main()
