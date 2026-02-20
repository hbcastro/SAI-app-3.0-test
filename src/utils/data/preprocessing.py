""" Module with functions to preprocess the raw data. """
import pandas as pd
import logging
from src.utils.dvc.dvclogging import configure_logging

def aggregate_data(df: pd.DataFrame, sample_time: int, method: str) -> pd.DataFrame:
    """
    Aggregates the data with a specific sample time and method.

    Args:
        df: DataFrame to be aggegated.
        sample_time: Period to resampling.
        method: MEthod of aggregation (e.g. mean, median)
    
    Returns:
        agg_df: Aggregated DataFrame
    """

    configure_logging()

    logging.info(f"Agregating the dataset by {sample_time} with {method}.")
    agg_df = df.resample(sample_time).agg(method).dropna(how="all")
    logging.info("Aggregation completed.")

    return agg_df

def insert_lag(df: pd.DataFrame, n_lags: int) -> pd.DataFrame:
    """
    Shifts the dataset to create new features with lags.

    Args:
        df: DataFrame with features to be shifted.
        n_lags: Desired number of lags per feature.

    Return:
        shifted_df: DataFrame with the new shifted features.
    """

    lags_list = [df]

    for lag in range(1, n_lags + 1):
        subset = df.shift(lag)
        subset.columns = [f"{col}_lag_{lag}" for col in subset.columns]
        lags_list.append(subset)

    shifted_df = pd.concat(lags_list, axis=1).dropna()

    return shifted_df
