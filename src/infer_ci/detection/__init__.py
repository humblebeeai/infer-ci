"""Object detection metrics: mAP, mAP50, precision and recall, with a bootstrap over images."""

from .metrics import map, map50, precision, recall

__all__ = ["map", "map50", "precision", "recall"]
