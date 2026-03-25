"""
Unit tests for the configure_logging function in the logging_config module.

This module tests the configure_logging function, which sets up logging for
the DVC pipeline. The tests verify that logging is configured correctly by
ensuring that:
    - logging.basicConfig is called with the appropriate level and format.
    - A FileHandler is created with the correct log file path.
    - The FileHandler is set to the DEBUG level.
    - A Formatter is created and set for the FileHandler.
    - The FileHandler is added to the root logger.
"""

import logging
from unittest.mock import MagicMock, patch

from src.utils.dvc.dvclogging import configure_logging


def test_configure_logging_basic_config_called_correctly():
    """
    Test that logging.basicConfig is called with correct level and format.

    Ensures that configure_logging invokes logging.basicConfig with level INFO
    and the specified log message format.

    Expected Outcome:
        logging.basicConfig is called once with level=logging.INFO and the
        correct format string.
    """
    with patch("logging.basicConfig") as mock_basic_config:
        configure_logging()
        mock_basic_config.assert_called_once_with(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
        )


def test_configure_logging_file_handler_created():
    """
    Test that a FileHandler is created with the correct log file path.

    Verifies that configure_logging creates a FileHandler for
    'logs/dvc_logs.log'.

    Expected Outcome:
        logging.FileHandler is instantiated once with the argument
        'logs/dvc_logs.log'.
    """
    with patch("logging.FileHandler") as mock_file_handler:
        configure_logging()
        mock_file_handler.assert_called_once_with("logs/dvc_logs.log")


def test_configure_logging_file_handler_level_set():
    """
    Test that the FileHandler level is set to DEBUG.

    Ensures that the created FileHandler has its level set to logging.DEBUG.

    Expected Outcome:
        The setLevel method of the FileHandler is called once with
        logging.DEBUG.
    """
    mock_handler = MagicMock()
    with patch("logging.FileHandler", return_value=mock_handler):
        configure_logging()
        mock_handler.setLevel.assert_called_once_with(logging.DEBUG)


def test_configure_logging_formatter_set():
    """
    Test that a Formatter is created and set for the FileHandler.

    Verifies that configure_logging creates a Formatter with the correct format
    and assigns it to the FileHandler.

    Expected Outcome:
        logging.Formatter is instantiated once with the specified format
        string, and the setFormatter method of the FileHandler is called once
        with this Formatter.
    """
    mock_handler = MagicMock()
    with (
        patch("logging.FileHandler", return_value=mock_handler) as _,
        patch("logging.Formatter") as mock_formatter,
    ):
        configure_logging()
        mock_formatter.assert_called_once_with(
            "%(asctime)s - %(levelname)s - %(message)s"
        )
        mock_handler.setFormatter.assert_called_once()


def test_configure_logging_handler_added_to_logger():
    """
    Test that the FileHandler is added to the root logger.

    Ensures that configure_logging adds the created FileHandler to the root
    logger.

    Expected Outcome:
        The addHandler method of the root logger is called once with the
        FileHandler.
    """
    mock_handler = MagicMock()
    with (
        patch("logging.FileHandler", return_value=mock_handler),
        patch("logging.getLogger") as mock_get_logger,
    ):
        mock_logger = MagicMock()
        mock_get_logger.return_value = mock_logger
        configure_logging()
        mock_logger.addHandler.assert_called_once_with(mock_handler)
