"""Utility helper functions."""

import os
import random
import logging

import numpy as np
import tensorflow as tf


def set_seed(seed):
    """Set random seeds for reproducibility.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def setup_logging(log_dir):
    """Configure Python logging with file and console handlers.

    Args:
        log_dir: Directory path for log files. Created if it doesn't exist.

    Returns:
        Logger instance.
    """
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger("teum")
    logger.setLevel(logging.INFO)

    # Avoid duplicate handlers
    if logger.handlers:
        return logger

    # File handler
    fh = logging.FileHandler(os.path.join(log_dir, "training.log"))
    fh.setLevel(logging.INFO)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger


def count_parameters(variables):
    """Count total number of trainable parameters.

    Args:
        variables: List of tf.Variable objects.

    Returns:
        Integer total parameter count.
    """
    total = 0
    for var in variables:
        total += np.prod(var.shape.as_list())
    return int(total)
