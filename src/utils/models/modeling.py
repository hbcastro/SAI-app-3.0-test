import json

import dvc.api
import joblib
import mlflow
import numpy as np
import pandas as pd
from git import Repo
from mlflow.models.signature import infer_signature
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from skopt import BayesSearchCV
from xgboost import XGBRegressor

from utils.mlflow.manage_mlflow import create_mlflow_experiment


def log_data(
    train_data_path,
    X_train,
    y_train,
    val_data_path,
    X_val,
    y_val,
) -> None:

    repo = Repo(".")
    commit_hash = repo.head.commit.hexsha
    mlflow.log_param("git_commit_hash", commit_hash)

    mlflow.log_param("X_train_shape", X_train.shape)
    mlflow.log_param("y_train_shape", y_train.shape)
    mlflow.log_param("features", X_train.columns.to_list())
    mlflow.log_param("target", y_train.name)
    mlflow.log_param('hash_data_train', ''.join(dvc.api.get_url(
            train_data_path).split('/')[-2:]))

    mlflow.log_param("X_val_shape", X_val.shape)
    mlflow.log_param("y_val_shape", y_val.shape)
    mlflow.log_param('hash_data_val', ''.join(dvc.api.get_url(
            val_data_path).split('/')[-2:]))


def mlflow_callback(res):
    # Forma robusta de pegar os nomes dos parâmetros no skopt
    param_names = [d.name for d in res.space.dimensions]
    param_values = res.x_iters[-1]
    params_dict = dict(zip(param_names, param_values, strict=True))

    current_score = res.func_vals[-1]

    with mlflow.start_run(nested=True, run_name=f"Trial_{len(res.func_vals)}"):
        mlflow.log_params(params_dict)
        mlflow.log_metric("iteration_score", -current_score)


def train_and_evaluate_xgboost(
    hyperparams: dict,
    train_data_path: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    val_data_path: str,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    random_state: int,
    n_splits_cv: int,
    scoring_func: str,
    cv_method: str,
    mlflow_experiment_name: str,
    mlflow_experiment_tags: dict,
    mlflow_artifact_location: str,
    mlflow_autolog: bool,
) -> tuple[XGBRegressor, np.ndarray[float], float]:
    """
    Train and evaluate a xgboost with hiperparameter tuning through grid
    search.

    Args:
        optimization_params: dictionary with the name and the range of the
            parameter;
        X_train: input data for training
        y_train: labels for training
        X_valid: input data for validation
        y_valid: labels for validation

    Returns:
        tuple: model and validation predictions
    """
    create_mlflow_experiment(
        artifact_location=mlflow_artifact_location,
        experiment_name=mlflow_experiment_name,
        autolog=mlflow_autolog,
    )

    tscv = TimeSeriesSplit(n_splits=n_splits_cv)

    model = XGBRegressor(
        objective="reg:squarederror",
        random_state=random_state,
    )

    if cv_method == "baysean_opt":
        with mlflow.start_run(run_name="Bayesian Opt.") as parent_run: # noqa
            mlflow.set_tags(mlflow_experiment_tags)
            mlflow.log_param("model", "XGBoost")
            mlflow.log_param("cv_strategy", "TimeSeriesSplit")
            mlflow.log_params(hyperparams)
            mlflow.log_param("scoring_metric", "neg_mean_squared_error")

            log_data(
                train_data_path=train_data_path,
                X_train=X_train,
                y_train=y_train,
                val_data_path=val_data_path,
                X_val=X_valid,
                y_val=y_valid,
            )

            opt = BayesSearchCV(
                estimator=model,
                search_spaces=hyperparams,
                n_iter=50,
                cv=tscv,
                scoring=scoring_func,
                random_state=random_state,
                n_jobs=-1
            )
            opt.fit(X_train, y_train, callback=mlflow_callback)

    if cv_method == "grid_search":
        with mlflow.start_run(run_name="Grid Search") as parent_run: # noqa
            mlflow.set_tags(mlflow_experiment_tags)
            mlflow.log_param("model", "XGBoost")
            mlflow.log_param("cv_strategy", "TimeSeriesSplit")
            mlflow.log_params(hyperparams)
            mlflow.log_param("scoring_metric", "neg_mean_squared_error")

            log_data(
                train_data_path=train_data_path,
                X_train=X_train,
                y_train=y_train,
                val_data_path=val_data_path,
                X_val=X_valid,
                y_val=y_valid,
            )

            opt = GridSearchCV(
                estimator=model,
                param_grid=hyperparams,
                cv=tscv,
                scoring=scoring_func,
                verbose=0,
                n_jobs=-1,
            )
            opt.fit(X_train, y_train)

            results = opt.cv_results_
            for i in range(len(results['params'])):
                with mlflow.start_run(run_name=f"Iteration_{i}", nested=True):
                    mlflow.log_params(results["params"][i])
                    mlflow.log_metric(
                        "mean_test_score",
                        -results["mean_test_score"][i]
                    )
                    mlflow.log_metric(
                        "std_test_score",
                        results["std_test_score"][i]
                    )

    with mlflow.start_run(run_name="Best_cv_model"):

        log_data(
            train_data_path=train_data_path,
            X_train=X_train,
            y_train=y_train,
            val_data_path=val_data_path,
            X_val=X_valid,
            y_val=y_valid,
        )

        best_model = opt.best_estimator_
        signature = infer_signature(X_train, best_model.predict(X_train))

        mlflow.xgboost.log_model(best_model, "best_model",
                                signature=signature,
                                input_example=X_train.head())
        mlflow.log_param("cv_method", cv_method)
        mlflow.log_params(opt.best_params_)

        # TODO: Save run_id on .txt file that can be accessed on
        #       evaluate_model stage, where more metrics and figures will
        #       be logged to it.

        mlflow.log_metric("best_cv_score", -opt.best_score_)

        valid_preds = best_model.predict(X_valid)
        valid_mse = mean_squared_error(y_valid, valid_preds)
        valid_rmse = np.sqrt(valid_mse)

        mlflow.log_metric("valid_mse", valid_mse)
        mlflow.log_metric("valid_rmse", valid_rmse)

    return best_model, valid_preds


def separate_inputs_outputs(
    df: pd.DataFrame, target: str
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separates the inputs variables and the target from a pandas DataFrame.

    Args:
        df: pandas DataFrame with the complete data (features and target);
        target: target column name.

    Returns:
        tuple: inputs as pd.DataFrame and target as pd.Series
    """
    inputs = df.drop(columns=[target])
    targets = df[target]

    return inputs, targets


def save_to_json(info: dict, filepath: str) -> None:
    """
    Saves any info to a json file.

    Args:
        model_params: parameters of the model to be saved;
        filepath: location of the json file
    """
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=4, ensure_ascii=False)


def load_model(model_path: str) -> XGBRegressor:
    """
    Load model from a file using joblib.

    Args:
        model_path: path to model file (ex: model.joblib)

    Returns:
        XGBRegressor model
    """
    return joblib.load(model_path)


def save_model(model: object, model_path: str) -> None:
    """
    Save model using joblib.

    Args:
        model (object): model object
        model_path (str): path to save the model (ex: model.joblib)
    """
    joblib.dump(model, model_path)
