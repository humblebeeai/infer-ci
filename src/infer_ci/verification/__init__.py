"""Face verification error rates: FMR and FNMR at a threshold, resampling people."""

from .rates import RATES, verification_rate_ci

__all__ = ["verification_rate_ci", "RATES"]
