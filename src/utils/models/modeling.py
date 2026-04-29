import json

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models.signature import infer_signature
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from skopt import BayesSearchCV
from xgboost import XGBRegressor

from utils.mlflow.manage_mlflow import create_mlflow_experiment


def mlflow_callback(res):
    # Forma robusta de pegar os nomes dos parâmetros no skopt
    param_names = [d.name for d in res.space.dimensions]
    param_values = res.x_iters[-1]
    params_dict = dict(zip(param_names, param_values, strict=True))

    current_score = res.func_vals[-1]

    with mlflow.start_run(nested=True, run_name=f"Trial_{len(res.func_vals)}"):
        mlflow.log_params(params_dict)
        # O skopt sempre minimiza, se sua métrica for 'neg_mse', 
        # -current_score vira o MSE positivo.
        mlflow.log_metric("iteration_score", -current_score)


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

    with mlflow.start_run(run_name="Bayesian_Search_Opt") as parent_run: # noqa
        mlflow.set_tags(mlflow_experiment_tags)
        mlflow.log_param("model", "XGBoost")
        mlflow.log_param("cv_strategy", "TimeSeriesSplit")

        opt = BayesSearchCV(
            estimator=model,
            search_spaces=grid_params,
            n_iter=50,
            cv=tscv,
            scoring=scoring_func,
            random_state=random_state,
            n_jobs=-1
        )
        opt.fit(X_train, y_train, callback=mlflow_callback)

    with mlflow.start_run(run_name="Best_model"):

        # TODO: log_data()

        best_model = opt.best_estimator_
        signature = infer_signature(X_train, best_model.predict(X_train))

        mlflow.xgboost.log_model(best_model, "best_model",
                                 signature=signature,
                                 input_example=X_train.head())
        mlflow.log_params(opt.best_params_)

        # TODO: log_metrics()

        mlflow.log_metric("best_cv_score", opt.best_score_)

        valid_preds = best_model.predict(X_valid)
        valid_mse = mean_squared_error(y_valid, valid_preds)
        valid_rmse = np.sqrt(valid_mse)

        mlflow.log_metric("valid_mse", valid_mse)
        mlflow.log_metric("valid_rmse", valid_rmse)

        # TODO: log_figures()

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