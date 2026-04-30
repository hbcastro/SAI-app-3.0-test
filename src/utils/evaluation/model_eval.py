import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
)
from xgboost import XGBRegressor


def evaluate_prediction(
    df_inputs: pd.DataFrame,
    df_true_outputs: pd.DataFrame,
    model: XGBRegressor,
    figures_folder_path: str,
    metrics_folder_path: str,
    dataset_name: str,
) -> dict[str:float]:
    """
    Evaluates the model predictions to a dataset. Saves the predict vs. real
    plot and the error metrics to a specific path.

    Args:
        df_inputs (pd.DataFrame): Input variables for the model prediction.
        df_true_outputs (pd.DataFrame): Expected values for the output.
        model (XGBRegressor): Model to be evaluated.
        figures_folder_path (str): Path to the folder where the plots figures
            will be saved.
        metrics_folder_path (str): Path to the folder where the error metrics
            will be saved.
        dataset_name (str): Name of the dataset (train, valid, test etc.) for
            saving.

    Returns:
        dict[str, float]: dictionary of the metrics, in the format {"name of
            the metric" : "value"}
    """

    # TODO: Add mlflow pipeline.
    #       [ ]: Load the model from mlflow with run_id (must be passed to this
    #           function)
    #       [ ]: log train/val/test metrics
    #       [ ]: log figures (plots of real vs predicted)

    model.fit(df_inputs, df_true_outputs)

    preds = model.predict(df_inputs)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df_true_outputs.index,
            y=df_true_outputs.values,
            mode="lines",
            name="Real",
            line=dict(color="blue"),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df_true_outputs.index,
            y=preds,
            mode="lines",
            name="Predictions",
            line=dict(color="red", dash="dot"),
        )
    )

    fig.update_layout(
        title=f"Real vs. Predicted - {dataset_name}",
        xaxis_title="Timestamp",
        yaxis_title="Value",
        hovermode="x unified",
    )

    fig.write_html(f"{figures_folder_path}/{dataset_name}_eval_plot.html")

    errors = {
        "mae": mean_absolute_error(df_true_outputs, preds),
        "mse": mean_squared_error(df_true_outputs, preds),
        "rmse": root_mean_squared_error(df_true_outputs, preds),
    }

    np.save(f"{metrics_folder_path}/{dataset_name}_predictions.npy", preds)

    return errors
