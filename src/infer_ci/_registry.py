"""One table that describes every metric of ``evaluate()``.

Each metric has one entry: its name, its task, the function behind it, the
interval methods it accepts, and how it treats ``pos_label``, ``plot=True`` and
``groups=``. ``MetricEvaluator`` builds everything it knows about a metric
from this table, so adding a metric, or changing what one accepts, is one
change in one place.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

from .classification import (
    accuracy_score, f1_score, fpr_score, jaccard_score, npv_score, ppv_score, precision_score,
    recall_score, roc_auc_score, tnr_score, tpr_score,
)
from .detection import map, map50, precision, recall
from .intervals.bootstrap import bootstrap_methods, regression_conf_methods
from .intervals.proportion import proportion_conf_methods
from .regression import (
    adjusted_r2_score, exp_var_score, huber_loss, iou, mae, mape,
    mean_bia_dev, med_abs_err, mse, r2_score, rmse, rmse_log, sym_mean_abs_per_error,
)
from .regression.continuous import continuous_metric

#: The method used when ``method`` is not given, without and with ``groups=``.
DEFAULT_METHOD = 'bootstrap_bca'
DEFAULT_GROUPS_METHOD = 'bootstrap_percentile'

BOOTSTRAP_METHODS: Tuple[str, ...] = tuple(bootstrap_methods)
CLASSIFICATION_METHODS: Tuple[str, ...] = tuple(proportion_conf_methods) + BOOTSTRAP_METHODS
REGRESSION_METHODS: Tuple[str, ...] = tuple(regression_conf_methods)
DETECTION_METHODS: Tuple[str, ...] = BOOTSTRAP_METHODS


@dataclass(frozen=True)
class Metric:
    """What ``evaluate()`` knows about one metric.

    ``pos_label`` says what happens to ``pos_label=``: ``"function"`` (the
    function takes it), ``"binarize"`` (``evaluate()`` maps the labels to 0/1
    first), ``"ignored"`` (accepted, not needed) or ``"none"`` (an error).

    ``plot`` says when ``plot=True`` can draw: ``"always"``, ``"binary"`` (only
    with 0/1 labels) or ``"never"``.

    ``groups`` says how ``groups=`` is served: for a classification metric the
    name of the binary metric in ``binary_metric_ci()``, for a regression
    metric the statistic of ``continuous_stat_ci()`` on ``y_pred - y_true``,
    and ``None`` when the metric has no interval that draws whole groups.

    ``percentile_only`` marks the regression metrics that exist only as such a
    statistic: ``evaluate()`` always passes them to ``continuous_stat_ci()``.
    """

    name: str
    task: str
    function: Callable
    description: str
    methods: Tuple[str, ...]
    pos_label: str = 'none'
    plot: str = 'always'
    groups: Optional[str] = None
    percentile_only: bool = False


def _classification(name, function, description, methods=CLASSIFICATION_METHODS, **options) -> Metric:
    return Metric(name, 'classification', function, description, tuple(methods), **options)


def _regression(name, function, description, **options) -> Metric:
    return Metric(name, 'regression', function, description, REGRESSION_METHODS, **options)


def _detection(name, function, description) -> Metric:
    return Metric(name, 'detection', function, description, DETECTION_METHODS)


_WITH_TAKAHASHI = CLASSIFICATION_METHODS + ('takahashi',)

#: Every metric of ``evaluate()``, in the order ``get_available_metrics()`` lists them.
METRICS: Tuple[Metric, ...] = (
    _classification('accuracy', accuracy_score, 'Accuracy',
                    pos_label='ignored', groups='accuracy'),
    _classification('precision', ppv_score, 'Positive predictive value',
                    pos_label='function', groups='precision'),
    _classification('recall', tpr_score, 'True positive rate / sensitivity',
                    pos_label='function', groups='recall'),
    _classification('specificity', tnr_score, 'True negative rate',
                    pos_label='function', groups='specificity'),
    _classification('npv', npv_score, 'Negative predictive value',
                    pos_label='function', groups='npv'),
    _classification('fpr', fpr_score, 'False positive rate',
                    pos_label='function', groups='fpr'),
    _classification('f1', f1_score, 'F1 score (binary, micro or macro)', _WITH_TAKAHASHI,
                    pos_label='binarize', plot='never', groups='f1'),
    _classification('precision_takahashi', precision_score,
                    'Precision (binary, micro or macro)', _WITH_TAKAHASHI,
                    pos_label='binarize', plot='binary'),
    _classification('recall_takahashi', recall_score,
                    'Recall (binary, micro or macro)', _WITH_TAKAHASHI,
                    pos_label='binarize', plot='binary'),
    _classification('auc', roc_auc_score, 'ROC AUC', ('delong',) + BOOTSTRAP_METHODS,
                    pos_label='function', plot='never'),
    _classification('jaccard', jaccard_score, 'Jaccard score',
                    pos_label='function', groups='jaccard'),

    _regression('mae', mae, 'Mean absolute error', groups='mean_abs'),
    _regression('mse', mse, 'Mean squared error'),
    _regression('rmse', rmse, 'Root mean squared error'),
    _regression('r2', r2_score, 'Coefficient of determination'),
    _regression('mape', mape, 'Mean absolute percentage error'),
    _regression('iou', iou, 'Intersection over union'),
    _regression('med_abs_err', med_abs_err, 'Median absolute error', groups='median_abs'),
    _regression('mean_bia_dev', mean_bia_dev, 'Mean bias deviation', groups='mean'),
    _regression('huber_loss', huber_loss, 'Huber loss (pass delta=...)'),
    _regression('exp_var_score', exp_var_score, 'Explained variance score'),
    _regression('sym_mean_abs_per_error', sym_mean_abs_per_error, 'Symmetric MAPE'),
    _regression('rmse_log', rmse_log, 'Root mean squared log error'),
    _regression('adjusted_r2_score', adjusted_r2_score, 'Adjusted R² (pass num_features=...)'),
    _regression('p95_abs_err', continuous_metric('p95_abs'),
                '95th percentile of the absolute error', groups='p95_abs', percentile_only=True),
    _regression('median_err', continuous_metric('median'),
                'Median error, with its sign', groups='median', percentile_only=True),

    _detection('map', map, 'mAP@0.5:0.95'),
    _detection('map50', map50, 'mAP@0.5'),
    _detection('precision', precision, 'Precision'),
    _detection('recall', recall, 'Recall'),
)


def metrics_for(task: str) -> Dict[str, Metric]:
    """The metrics of one task, by name, in table order."""
    return {metric.name: metric for metric in METRICS if metric.task == task}
