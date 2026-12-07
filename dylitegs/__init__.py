"""DyLiteGS-SLAM: object-centric dynamic 2D Gaussian SLAM with learned
lifecycle evidence and an action-conditioned CfC tile controller.

Learned weights (object evidence network, CfC tile controller) are NOT shipped.
Place trained checkpoints under ``checkpoints/`` (see checkpoints/README.md).
"""

from .config import DyLiteGSConfig, load_config

__all__ = ["DyLiteGSConfig", "load_config"]
__version__ = "1.0.0"
