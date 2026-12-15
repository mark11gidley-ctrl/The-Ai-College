"""The router: send each question to the right specialist, and hand it to a bigger local model when no
specialist is sure. See `docs/router.md`."""
from aistudio.router.core import (
    CONFIG, FORMAT, Router, RouterError, evaluate, load, save,
)

__all__ = ["CONFIG", "FORMAT", "Router", "RouterError", "evaluate", "load", "save"]
