import os

from . import _virtex
from ._core import apply

_virtex.init(os.path.join(os.path.dirname(__file__), "virtex.fatbin"))

__all__ = ["apply"]
