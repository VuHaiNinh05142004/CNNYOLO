"""Shared code for the CNNYOLO fabric-defect experiments.

The public import name ``fabric_common`` is kept for compatibility with the
original Kaggle notebooks. The source audit records the canonical DAC branch
separately from the experimental ``fabric_common_copy`` branch.
"""
__version__ = "1.1.0"
REPOSITORY_NAME = "CNNYOLO"

from .config import (  # noqa: F401
    CLASSES,
    DATA_VERSION,
    CONFIG_VERSION,
    SOURCES,
    BASELINES,
    SEEDS,
)
