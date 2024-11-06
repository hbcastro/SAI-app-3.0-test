"""Unit tests for the get_params function in src.utils.dvc.params.

This module contains tests for the get_params function, which reads parameters
from params.yaml for specified DVC stages. The tests cover various scenarios,
including:
- Merging stage-specific parameters with global 'all' parameters.
- Handling cases where the 'all' key is absent.
- Responding to nonexistent stage names.
- Inferring stage names from the calling script's filename.
- Managing missing params.yaml files.

Fixtures are used to provide mock YAML data and simulate different
environments, ensuring that tests are isolated and reproducible.
"""

import pytest
from unittest.mock import mock_open, patch
import sys

from src.utils.dvc.params import get_params


# Fixtures for YAML contents
@pytest.fixture
def params_with_all():
    return """
    all:
      learning_rate: 0.001
      batch_size: 32
    stage1:
      epochs: 10
      optimizer: adam
    """


@pytest.fixture
def params_without_all():
    return """
    stage1:
      epochs: 10
      optimizer: adam
    """


# Fixture for mocking open with specified data
@pytest.fixture
def mock_yaml_file():
    """
    Fixture to mock the open function with specified YAML data.

    Args:
        data (str): The YAML content to be returned by the mocked open.

    Returns:
        MagicMock: A mock object simulating the open function.
    """
    def _mock_file(data):
        return mock_open(read_data=data)
    return _mock_file


# Fixture for mocking sys.argv
@pytest.fixture
def mock_sys_argv():
    """
    Fixture to mock sys.argv for inferring stage names.

    Args:
        argv (list): The list to set as sys.argv.

    Yields:
        None
    """
    def _mock_argv(argv):
        with patch.object(sys, 'argv', argv):
            yield
    return _mock_argv


def test_get_params_with_stage_fn_and_all(params_with_all, mock_yaml_file):
    """
    Test get_params with stage_fn and 'all' present in params.yaml.

    Ensures that the function correctly merges stage-specific parameters with
    the global 'all' parameters when both are available.

    Expected Outcome:
        The returned dictionary contains both stage-specific and 'all'
        parameters.
    """
    with patch("builtins.open", mock_yaml_file(params_with_all)):
        params = get_params(stage_fn="stage1")
        expected = {
            "learning_rate": 0.001,
            "batch_size": 32,
            "epochs": 10,
            "optimizer": "adam",
        }
        assert params == expected


def test_get_params_with_stage_fn_without_all(
        params_without_all, mock_yaml_file):
    """
    Test get_params with stage_fn but without 'all' in params.yaml.

    Verifies that the function returns only stage-specific parameters when
    the 'all' key is absent from params.yaml.

    Expected Outcome:
        The returned dictionary contains only stage-specific parameters.
    """
    with patch("builtins.open", mock_yaml_file(params_without_all)):
        params = get_params(stage_fn="stage1")
        expected = {
            "epochs": 10,
            "optimizer": "adam",
        }
        assert params == expected


def test_get_params_missing_stage_fn(params_without_all, mock_yaml_file):
    """
    Test get_params with a nonexistent stage_fn.

    Checks that a KeyError is raised when the specified stage_fn does not
    exist in params.yaml.

    Expected Outcome:
        A KeyError is raised with an appropriate error message.
    """
    with patch("builtins.open", mock_yaml_file(params_without_all)):
        with pytest.raises(KeyError) as exc_info:
            get_params(stage_fn="nonexistent_stage")
        assert "Is the stage file name" in str(exc_info.value)


def test_get_params_with_inferred_stage_fn_and_all(
        params_with_all, mock_yaml_file):
    """
    Test get_params without stage_fn, inferring from sys.argv with 'all'
    present.

    Ensures that the function correctly infers the stage name from sys.argv and
    merges stage-specific parameters with 'all' parameters.

    Expected Outcome:
        The returned dictionary contains both inferred stage-specific and 'all'
        parameters.
    """
    test_argv = ["stage1.py"]
    with patch.object(sys, 'argv', test_argv):
        with patch("builtins.open", mock_yaml_file(params_with_all)):
            params = get_params()
            expected = {
                "learning_rate": 0.001,
                "batch_size": 32,
                "epochs": 10,
                "optimizer": "adam",
            }
            assert params == expected


def test_get_params_with_inferred_stage_fn_without_all(
        params_without_all, mock_yaml_file):
    """
    Test get_params without stage_fn, inferring from sys.argv without 'all'.

    Verifies that the function correctly infers the stage name from sys.argv
    and returns only stage-specific parameters when 'all' is absent.

    Expected Outcome:
        The returned dictionary contains only inferred stage-specific
        parameters.
    """
    test_argv = ["stage1.py"]
    with patch.object(sys, 'argv', test_argv):
        with patch("builtins.open", mock_yaml_file(params_without_all)):
            params = get_params()
            expected = {
                "epochs": 10,
                "optimizer": "adam",
            }
            assert params == expected


def test_get_params_missing_all_and_stage(
        params_without_all, mock_yaml_file):
    """
    Test get_params without stage_fn and nonexistent inferred stage.

    Checks that a KeyError is raised when the inferred stage name from sys.argv
    does not exist in params.yaml and 'all' is also missing.

    Expected Outcome:
        A KeyError is raised with an appropriate error message.
    """
    test_argv = ["nonexistent_stage.py"]
    with patch.object(sys, 'argv', test_argv):
        with patch("builtins.open", mock_yaml_file(params_without_all)):
            with pytest.raises(KeyError) as exc_info:
                get_params()
            assert "Is the stage file name" in str(exc_info.value)


def test_get_params_yaml_not_found():
    """
    Test get_params when params.yaml is missing.

    Verifies that a FileNotFoundError is raised when params.yaml does not
    exist or cannot be opened.

    Expected Outcome:
        A FileNotFoundError is raised.
    """
    with patch("builtins.open", side_effect=FileNotFoundError):
        with pytest.raises(FileNotFoundError):
            get_params(stage_fn="stage1")
