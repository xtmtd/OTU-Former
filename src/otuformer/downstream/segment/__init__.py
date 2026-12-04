"""Downstream segmentation: foreground discovery and semantic masks.

Consumers of OTU-Former spatial features. The model-free records and metrics are
import-light so CLI help and offline evaluation never construct a backbone.
"""

from __future__ import annotations

__all__ = [
    "records",
    "inputs",
    "targets",
    "reconstruction",
    "metrics",
]
