import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

def train_and_evaluate_xgboost(params_grid: dict,
                               X_train: pd.DataFrame,
                               y_train: pd.Series,
                               X_valid: pd.DataFrame,
                               y_valid: pd.Series,
                               random_state: int,
                               n_splits_cv: int) -> tuple:
    """
    Train and evaluate a xgboost with hiperparameter tuning through grid search.

    Args:
        optimization_params: dictionary with the name and the range of the parameter;
        X_train: input data for training
        y_train: labels for training
        X_valid: input data for validation
        y_valid: labels for validation
    
    Returns:
        tuple: model and validation predictions
    """
    tscv = TimeSeriesSplit(n_splits=n_splits_cv)

    model = XGBRegressor(objective='reg:squarederror', random_state=random_state)

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=params_grid,
        cv=tscv,
        scoring='neg_root_mean_squared_error',
        verbose=1,
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    valid_preds = best_model.predict(X_valid)

    return best_model, valid_preds