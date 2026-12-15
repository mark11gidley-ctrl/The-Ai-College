"""The scorecard: small models, the router's team and a big model scored side by side on one locked test set,
with a verdict on whether the small setup matched the big one. See `docs/scorecard.md`."""
from aistudio.scorecard.core import (
    FORMAT, ScorecardError, add_ollama, add_router, add_run, build, load, new, report,
)

__all__ = ["FORMAT", "ScorecardError", "add_ollama", "add_router", "add_run", "build", "load", "new", "report"]
