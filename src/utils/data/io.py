"""Module with functions to load and save data."""

from pathlib import Path

import pandas as pd
from ruamel.yaml import YAML
from ruamel.yaml.scalarstring import PlainScalarString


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
            filepath,
            sep=",",
            decimal=",",
            index_col="date",
            parse_dates=["date"],
        )

        return df

    except FileNotFoundError as e:
        raise (f"Path error: {e}") from e

    except pd.errors.EmptyDataError as e:
        raise (f"CSV file is empty: {e}") from e

    except Exception as e:
        raise (f"Unexpected error loading the data: {e}") from e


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
        raise (f"Path error: {e}") from e

    except pd.errors.EmptyDataError as e:
        raise (f"CSV file is empty: {e}") from e

    except Exception as e:
        raise (f"Unexpected error loading the data: {e}") from e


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

        df.to_parquet(
            filepath, index=True, engine="pyarrow", compression="snappy"
        )

    except Exception as e:
        raise (
            "Unexpected error while saving DataFrame as parquet to "
            f"{filepath}: {e}"
        ) from e


def write_param_on_yaml(
    param_name: str,
    param_value: str | int | float | dict | list,
    anchor_name: str = None,
    stage: str = "all",
    yaml_path: str = "params.yaml",
) -> None:
    """Write or update a parameter in a YAML file at a specific stage.

    Reads an existing YAML file, adds or updates the parameter value within
    the scope of the defined stage, and saves the changes while preserving
    original formatting and quotes. Supports YAML anchors for parameter
    references across multiple stages.

    Args:
        param_name: The name of the parameter to insert or update.
        param_value: The parameter value. Accepts primitive types (str, int,
            float) and complex data structures (dict, list).
        anchor_name: Optional YAML anchor name to create a reference that
            can be reused across stages. Defaults to None.
        stage: The scope/stage of the pipeline in YAML where the parameter
            will be saved. Defaults to "all".
        yaml_path: Path to the YAML file. Defaults to "params.yaml".

    Returns:
        None

    Raises:
        FileNotFoundError: If the file specified in yaml_path does not exist.
        TypeError: If the loaded YAML structure is not compatible with a
            dictionary.
    """
    yaml = YAML()
    yaml.preserve_quotes = True

    with open(yaml_path) as f:
        params = yaml.load(f)

    if params is None:
        params = {}

    if stage not in params:
        params[stage] = {}

    if anchor_name is not None:
        anchored_string = PlainScalarString(param_value)
        anchored_string.yaml_set_anchor(anchor_name, always_dump=True)

        params[stage][param_name] = anchored_string

        for s in params:
            if (
                s != stage
                and isinstance(params[s], dict)
                and param_name in params[s]
            ):
                params[s][param_name] = anchored_string
    else:
        params[stage][param_name] = param_value

    with open(yaml_path, "w") as f:
        yaml.dump(params, f)
