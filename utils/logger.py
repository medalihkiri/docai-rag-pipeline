"""
Logging utilities for the document AI pipeline.

Provides structured logging with configurable levels and output formats.
"""

import sys
from pathlib import Path
from typing import Optional

# Use loguru if available, fallback to standard logging
try:
    from loguru import logger
    HAS_LOGURU = True
except ImportError:
    import logging
    HAS_LOGURU = False


def setup_logger(
    level: str = "INFO",
    log_file: Optional[Path] = None,
    rotation: str = "10 MB",
) -> None:
    """
    Configure the application logger.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR).
        log_file: Optional path to log file.
        rotation: Log rotation size when using loguru.
    """
    if HAS_LOGURU:
        logger.remove()
        logger.add(
            sys.stderr,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
            level=level,
        )
        if log_file:
            logger.add(
                str(log_file),
                rotation=rotation,
                level=level,
            )
    else:
        logging.basicConfig(
            level=getattr(logging, level.upper()),
            format="%(asctime)s | %(levelname)-8s | %(name)s - %(message)s",
            stream=sys.stderr,
        )


def get_logger(name: str):
    """
    Get a logger instance for the given module name.

    Args:
        name: Module or component name.

    Returns:
        Logger instance.
    """
    if HAS_LOGURU:
        return logger.bind(name=name)
    return __import__("logging").getLogger(name)
