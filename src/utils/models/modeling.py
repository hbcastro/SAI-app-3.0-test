import json

import mlflow
import numpy as np
import pandas as pd
from mlem.api import load_meta, save
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from tqdm import tqdm
from tqdm_joblib import tqdm_joblib  # Requer: pip install tqdm-joblib
from xgboost import XGBRegressor

from src.utils.mlflow.manage_mlflow import create_mlflow_experiment


def train_and_evaluate_xgboost(
    grid_params: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    random_state: int,
    n_splits_cv: int,
    scoring_func: str,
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
    create_mlflow_experiment(artifact_location=mlflow_artifact_location,
                             experiment_name=mlflow_experiment_name,
                             autolog=mlflow_autolog)

    tscv = TimeSeriesSplit(n_splits=n_splits_cv)

    model = XGBRegressor(
        objective="reg:squarederror", random_state=random_state
    )

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=grid_params,
        cv=tscv,
        scoring=scoring_func,
        verbose=0,
        n_jobs=-1,
    )

    with mlflow.start_run(run_name="Grid_Search_Manual") as parent_run:
        mlflow.set_tags(mlflow_experiment_tags)
        mlflow.log_param("model", "XGBoost")
        mlflow.log_param("cv_strategy", "TimeSeriesSplit")
        mlflow.log_param("scoring_metric", "neg_mean_squared_error")

        grid_search.fit(X_train, y_train)

        results = grid_search.cv_results_
        for i in range(len(results['params'])):
            with mlflow.start_run(run_name=f"Iteration_{i}", nested=True):
                mlflow.log_param(results["params"][i])
                mlflow.log_metric(
                    "mean_test_score",
                    results["mean_test_score"][i]
                )
                mlflow.log_metric(
                    "std_test_score",
                    results["std_test_score"][i]
                )

        mlflow.log_param(grid_search.best_params_)
        mlflow.log_metric("best_score", grid_search.best_score_)
        mlflow.sklearn.log_model(grid_search.best_estimator_, "best_model")

    best_model = grid_search.best_estimator_
    valid_preds = best_model.predict(X_valid)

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


def load_model(mlem_path: str) -> XGBRegressor:
    """
    Load model from a .mlem file.

    Args:
        model_path: path to .mlem file

    Returns:
        XGBRegressor model
    """
    mlem_object = load_meta(mlem_path, load_value=True)

    return mlem_object.get_value()


def save_model(model: object, model_path: str) -> None:
    """
    Save model to MLEM structure and MLEM metadata.

    Args:
        model (object): model object
        model_path (str): path to save the model
    """
    save(model, model_path)
