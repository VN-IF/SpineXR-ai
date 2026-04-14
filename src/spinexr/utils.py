"""Shared utilities for SpineXR."""

import os
import random

import numpy as np


def set_seed(seed: int) -> None:
    """Seed Python's random, numpy, and PYTHONHASHSEED for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
