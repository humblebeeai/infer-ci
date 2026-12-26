"""Keep an interval for a metric that lies in [0, 1] inside that range."""

import numpy as np


def clip_unit_interval(ci):
    """Clip a confidence interval to [0, 1].

    Normal-approximation (Wald / delta-method) intervals are symmetric around the
    estimate, so for metrics bounded in [0, 1] (precision, recall, F1, AUC) they can
    cross the boundary when the estimate is close to 0 or 1 and the sample is small.
    """
    lower, upper = ci
    return np.clip(lower, 0.0, 1.0), np.clip(upper, 0.0, 1.0)
