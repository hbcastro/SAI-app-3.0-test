import pandas as pd
import numpy as np
from xgboost import XGBRegressor


def evaluate_model(
    model: XGBRegressor, X_eval: pd.DataFrame, y_eval: pd.Series
) -> tuple[float, float, np.ndarray[float]]:
    """
    Evaluate the XGBoost model on the specific dataset.

    Args:
        
    """