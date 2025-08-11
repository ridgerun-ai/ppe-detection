# Copyright (C) 2025 RidgeRun, LLC (http://www.ridgerun.com)
# All Rights Reserved.
#
# The contents of this software are proprietary and confidential to RidgeRun,
# LLC. No part of this program may be photocopied, reproduced or translated
# into another programming language without prior written consent of
# RidgeRun, LLC. The user is free to modify the source code after obtaining
# a software license from RidgeRun. All source code changes must be provided
# back to RidgeRun without any encumbrance.

"""Application logger."""

import logging
from enum import Enum
from pathlib import Path


class LogLevel(str, Enum):
    """Log levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class CustomFormatter(logging.Formatter):
    """Custom formatter for log messages."""

    def __init__(self, format_str: str) -> None:
        """Initialize the formatter.

        Args:
            format_str (str): String description of the log message format.

        """
        super().__init__()
        self.__blue = "\x1b[34;20m"
        self.__yellow = "\x1b[33;20m"
        self.__red = "\x1b[31;20m"
        self.__green = "\x1b[32;20m"
        self.__bold_red = "\x1b[31;1m"
        self.__reset = "\x1b[0m"
        self.__format = format_str

        self.FORMATS = {
            logging.DEBUG: self.__blue + self.__format + self.__reset,
            logging.INFO: self.__green + self.__format + self.__reset,
            logging.WARNING: self.__yellow + self.__format + self.__reset,
            logging.ERROR: self.__red + self.__format + self.__reset,
            logging.CRITICAL: self.__bold_red + self.__format + self.__reset,
        }

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record.

        Args:
            record (logging.LogRecord): The log record.

        Returns:
            str: The formatted record as text.

        """
        log_fmt = self.FORMATS.get(record.levelno)
        formatter = logging.Formatter(log_fmt)
        return formatter.format(record)


class Logger:
    """Logger for the application."""

    @classmethod
    def get_logger(cls) -> logging.Logger:
        """Get logger with the given name.

        Returns:
            logging.Logger: A logger object.

        """
        return logging.getLogger()

    @classmethod
    def init(
        cls, log_level: LogLevel = LogLevel.INFO, log_file: str | None = None
    ) -> None:
        """Initialize the applicationg logger.

        Args:
            log_level (LogLevel, optional): Logging level. Defaults to INFO.
            log_file (str, optional): Log file path. Defaults to None.

        """
        logger = logging.getLogger()
        logger.setLevel(log_level.name)

        cls._create_console_handler()

        if log_file is not None:
            # Check that directory of log file exists to add file handler
            path = Path(log_file)
            if path.parent.is_dir():
                cls._create_file_handler(file=log_file)
            else:
                logger.warning(
                    "Directory of selected log file does not exist, "
                    "logging only to console"
                )

    @classmethod
    def _create_console_handler(cls) -> None:
        """Create console logger."""
        c_handler = logging.StreamHandler()
        c_format = CustomFormatter(
            "%(name)s - %(filename)-13s %(lineno)3d - %(levelname)7s: %(message)s"
        )
        c_handler.setFormatter(c_format)
        logging.getLogger().addHandler(c_handler)

    @classmethod
    def _create_file_handler(cls, file: str) -> None:
        """Create a file handler for the logger.

        Args:
            file (str): Log file path.

        """
        f_handler = logging.FileHandler(file)
        f_format = CustomFormatter(
            "%(asctime)s - %(name)s- %(filename)-13s %(lineno)3d - "
            "%(levelname)7s: %(message)s"
        )
        f_handler.setFormatter(f_format)
        logging.getLogger().addHandler(f_handler)
