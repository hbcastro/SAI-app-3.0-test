"""
Module with functions to load and save data
"""

import pandas as pd
from pathlib import Path


def load_csv_data(filepath: str) -> pd.DataFrame:
    """
    Load the CSV file and return it as a pandas DataFrame.

    Args:
        filepath: Path to CSV file.

    Returns:
        df: pandas DataFrame with the data.

    Raises:
        FileNotFoundError: If file not found.
        ValueError: If file empty or poorly formatted.
        Exception: For other unexpected I/O erros.
    """

    try:
        path = Path(filepath)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {filepath}")

        df = pd.read_csv(
            filepath, sep=",", decimal=",", index_col="date", parse_dates=["date"]
        )

        return df

    except FileNotFoundError as e:
        raise (f"Path error: {e}")

    except pd.errors.EmptyDataError:
        raise ("CSV file is empty")

    except Exception as e:
        raise (f"Unexpected error loading the data: {e}")


def load_parquet_data(filepath: str) -> pd.DataFrame:
    """
    Load the CSV file and return it as a pandas DataFrame.

    Args:
        filepath: Path to CSV file.

    Returns:
        df: pandas DataFrame with the data.

    Raises:
        FileNotFoundError: If file not found.
        ValueError: If file empty or poorly formatted.
        Exception: For other unexpected I/O erros.
    """

    try:
        path = Path(filepath)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {filepath}")

        df = pd.read_parquet(filepath)

        return df

    except FileNotFoundError as e:
        raise (f"Path error: {e}")

    except pd.errors.EmptyDataError:
        raise ("CSV file is empty")

    except Exception as e:
        raise (f"Unexpected error loading the data: {e}")


def save_df_as_parquet(df: pd.DataFrame, filepath: str) -> None:
    """
    Save a pandas DataFrame as a parquet on a specific path.

    Args:
        df: pandas DataFrame to be saved as parquet.
        filepath: specific location to save the parquet file.

    Raise:
        ValueError: If DataFrame is empty.
        Exception: For other unexpected I/O erros.
    """

    try:
        if df.empty:
            raise ValueError("Empty DataFrame. Nothing was saved.")

        df.to_parquet(filepath, index=True, engine="pyarrow", compression="snappy")

    except Exception as e:
        raise (f"Unexpected error while saving DataFrame as parquet to {filepath}: {e}")
