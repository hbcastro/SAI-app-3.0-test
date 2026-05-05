"""Model training, evaluation, and MLflow logging utilities."""

import json
import os

import dvc.api
import joblib
import mlflow
import pandas as pd
from git import Repo
from mlflow.models.signature import infer_signature
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from skopt import BayesSearchCV
from xgboost import XGBRegressor

from utils.data.io import write_param_on_yaml
from utils.mlflow.manage_mlflow import (
    config_mlflow,
    create_mlflow_experiment,
)


def log_data(
    train_data_path,
    X_train,
    y_train,
    val_data_path,
    X_val,
    y_val,
) -> None:
    """Log dataset metadata to MLflow.

    The function logs repository commit information and metadata for both
    training and validation datasets, including shapes, feature names, target
    name, and DVC content hashes.

    Args:
        train_data_path: Path to the training dataset tracked by DVC.
        X_train: Training feature DataFrame.
        y_train: Training target Series.
        val_data_path: Path to the validation dataset tracked by DVC.
        X_val: Validation feature DataFrame.
        y_val: Validation target Series.

    Returns:
        None
    """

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
    """Log a Bayesian optimization trial to MLflow.

    This callback extracts the parameter names and values from the optimization
    result object, then writes the current trial as a nested MLflow run with
    its parameters and score.

    Args:
        res: Optimization result object returned by a Bayesian search.

    Returns:
        None
    """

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
) -> tuple[XGBRegressor, dict]:
    """Train and evaluate an XGBoost model with MLflow logging.

    The function creates or uses an MLflow experiment, trains an XGBoost model
    using either Bayesian optimization or grid search over the provided
    hyperparameters, and logs data metadata, parameters, metrics, and the best
    model to MLflow.

    Args:
        hyperparams: Hyperparameter search space or grid for model tuning.
        train_data_path: Path to the training dataset tracked by DVC.
        X_train: Training feature DataFrame.
        y_train: Training target Series.
        val_data_path: Path to the validation dataset tracked by DVC.
        X_valid: Validation feature DataFrame.
        y_valid: Validation target Series.
        random_state: Seed used for reproducibility.
        n_splits_cv: Number of splits for time-series cross-validation.
        scoring_func: Scoring function name for model evaluation.
        cv_method: Cross-validation method: "baysean_opt" or "grid_search".
        mlflow_experiment_name: MLflow experiment name.
        mlflow_experiment_tags: Tags to apply to MLflow runs.
        mlflow_artifact_location: Artifact storage location for MLflow.
        mlflow_autolog: Flag to enable MLflow autologging.

    Returns:
        tuple[XGBRegressor, dict]: The best trained XGBoost estimator and the
            parameters logged for the best run.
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

    with mlflow.start_run(run_name="Best_cv_model") as run:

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

        run_id = run.info.run_id
        write_param_on_yaml(
            param_name="best_model_run_id",
            param_value=run_id,
            anchor_name="best_run_id",
            stage="train_model"
        )

        mlflow.log_metric("best_cv_score", -opt.best_score_)

        client = mlflow.tracking.MlflowClient()

        run_id = run.info.run_id
        run_data = client.get_run(run_id).data

        model_params = run_data.params

    return best_model, model_params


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
        info: data to be saved;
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

def load_mlflow_model_by_run_id(
        log_model_run_id: str
    ) -> tuple[XGBRegressor, dict]:
    """
    Configura o MLflow, carrega o modelo do XGBoost e recupera os parâmetros
    originais registrados na run do MLflow.
    """
    config_mlflow()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))

    model_uri = f"runs:/{log_model_run_id}/best_model"
    XGB_model = mlflow.xgboost.load_model(model_uri)

    client = mlflow.tracking.MlflowClient()
    run_data = client.get_run(log_model_run_id).data
    XGB_params = run_data.params

    return XGB_model, XGB_params
