import json
import logging
import os
from logging.handlers import RotatingFileHandler
from typing import Any

def setup_logger(app_name: str, log_dir: str = 'logs'):
    """Sets up logger for the app"""
    logger = logging.getLogger(app_name)
    logger.setLevel(
        logging.DEBUG
    )   # Set the logging level (DEBUG, INFO, ERROR, CRITICAL)

    # log format including app_name
    formatter = logging.Formatter(
        f'%(asctime)s - {app_name} - %(name)s - %(levelname)s - %(message)s'
    )

    # create a log directory if it does not exist
    os.makedirs(os.path.join(os.getcwd(), log_dir), exist_ok=True)

    # File handler (with rotation)
    file_handler = RotatingFileHandler(
        f"{os.path.join(os.getcwd(), log_dir)}/{app_name}.log",
        maxBytes=10*1024*1024,
        backupCount=5,  # 10 MB per file, 5 backups
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    # Add handlers to logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def log_event(logger: logging.Logger, level: int, event: str, **fields: Any) -> None:
    """Emits a logfmt-style line (``event=name key=value ...``), skipping fields that are None."""
    if not logger.isEnabledFor(level):
        return
    pairs = [f"{key}={_format_value(value)}" for key, value in fields.items() if value is not None]
    logger.log(level, "%s", " ".join([f"event={event}", *pairs]))


def _format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    text = str(value)
    if not text or any(char.isspace() or char in '"=' for char in text):
        return json.dumps(text)
    return text


pipeline_logger = setup_logger("pipeline")
loggerUtils = setup_logger("utilities")