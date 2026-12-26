"""Intervals for a proportion (successes out of trials): Wilson and the other formula methods.

The intervals come from statsmodels; this module names the methods infer-ci
accepts and is the one place the library imports them from.
"""

from typing import List

from statsmodels.stats.proportion import proportion_confint

__all__ = ["proportion_confint", "proportion_conf_methods"]

proportion_conf_methods: List[str] = [
    'wilson',
    'normal',
    'agresti_coull',
    'beta',
    'jeffreys',
    'binom_test']
