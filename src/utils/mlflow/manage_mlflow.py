"""Manage MLflow credentials and use."""
import os
import random
import logging

import mlflow
import numpy as np
from dotenv import load_dotenv


def config_mlflow():
    """Configure MLflow credentials and experiment."""
    load_dotenv()
    POSTGRES_USER = os.getenv("POSTGRES_USER")
    POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD")
    POSTGRES_HOST = os.getenv("POSTGRES_HOST")
    POSTGRES_DB_MLFLOW = os.getenv("POSTGRES_DB_MLFLOW")
    os.environ["MLFLOW_TRACKING_USERNAME"] = POSTGRES_USER
    os.environ["MLFLOW_TRACKING_PASSWORD"] = POSTGRES_PASSWORD
    os.environ["POSTGRES_DB_MLFLOW"] = POSTGRES_DB_MLFLOW
    os.environ["MLFLOW_TRACKING_URI"] = (
        "postgresql+psycopg2://{}:{}@{}/{}".format(
            POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_HOST,
            POSTGRES_DB_MLFLOW))
    os.environ['PYTHONHASHSEED'] = str(2506)
    np.random.seed(2506)
    random.seed(2506)


def create_mlflow_experiment(artifact_location: str,
                             experiment_name: str = "exp_mlflow",
                             autolog: bool = False):
    """
    Configure MLflow experiment.

    Args:
        artifact_location (str): Path to store artifacts.
        experiment_name (str, optional): Name of the experiment.
            Defaults to "exp_mlflow".
        autolog (bool, optional): Whether to enable autologging.
            Defaults to False.

    Returns:
        None
    """
    config_mlflow()

    try:
        mlflow.create_experiment(name=experiment_name,
                                 artifact_location=artifact_location)
    except mlflow.exceptions.MlflowException:
        pass

    mlflow.set_experiment(experiment_name)

    if autolog:
        mlflow.autolog()
    else:
        pass


def load_registered_model_by_name(model_name: str):
    """
    Loads a pre-trained model from an MLflow server.

    This function connects to an MLflow server using the provided tracking URI,
    username, and password.
    It retrieves the latest version of the model_name model registered on
    the server.
    The function then loads the model using the specified run ID and returns
    the loaded model.

    Args:
        model_name: The name of the model to load.

    Returns:
        loaded_model: The loaded pre-trained model.
    """
    config_mlflow()
    client = mlflow.MlflowClient(tracking_uri=os.getenv("MLFLOW_TRACKING_URI"))
    registered_model = client.get_registered_model(model_name)
    run_id = registered_model.latest_versions[-1].run_id
    logged_model = f"runs:/{run_id}/model"
    loaded_model = mlflow.pyfunc.load_model(logged_model)
    return loaded_model


def get_registered_model_params(model_name: str) -> list:
    """
    Get the features used to train the model.

    Args:
        model_name: The name of the model to get the features.

    Returns:
        features: The list of features used to train the model.
    """
    config_mlflow()
    client = mlflow.MlflowClient()
    registered_model = client.get_registered_model(model_name)
    run_id = registered_model.latest_versions[-1].run_id
    params = client.get_run(run_id).data.params

    return params


def delete_model_versions(model_name: str):
    """
    Delete model versions from an MLflow server, except the first one.

    This function connects to an MLflow server using the provided tracking
        URI, username, and password.
    It deletes the model versions from the server, except the first one, in
        case we want to restart the streaming process.

    Args:
        model_name: The name of the model to only keep the first version.
    """
    config_mlflow()
    logging.info(f"Deleting all versions of model {model_name} "
                 "except the first one.")
    client = mlflow.MlflowClient(tracking_uri=os.getenv("MLFLOW_TRACKING_URI"))
    for mv in client.search_model_versions(f"name='{model_name}'"):
        if mv.version != 1:
            client.delete_model_version(mv.name, mv.version)
