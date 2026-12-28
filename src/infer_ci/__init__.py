from .__version__ import __version__

# Core unified interface for confidence interval metrics
from .evaluator import MetricEvaluator, evaluate_metric, TaskType

# Classification metrics
from .classification import accuracy_score, \
    ppv_score, \
    npv_score, \
    tpr_score, \
    fpr_score, \
    tnr_score, \
    jaccard_score, \
    precision_score, \
    recall_score, \
    f1_score, \
    roc_auc_score, \
    classification_report_with_ci, \
    binary_metric_ci

# Regression metrics
from .regression import mae, \
    mse, \
    rmse,\
    r2_score,\
    mape, \
    adjusted_r2_score,\
    sym_mean_abs_per_error,\
    rmse_log,\
    med_abs_err,\
    huber_loss, \
    exp_var_score, \
    iou, \
    mean_bia_dev, \
    continuous_stat_ci

# Detection metrics
from .detection import map, \
    map50, \
    precision, \
    recall

# Face verification and model comparison
from .verification import verification_rate_ci
from .comparison import compare_models, ComparisonResult

# Result object and warning codes
from .result import CIResult
from .ci_warnings import InferCIWarning, WARNING_CODES, WARNING_MESSAGES

# Importable from the package in 0.3.0 and kept: interval methods and label helpers
from .intervals.bootstrap import bootstrap_ci, jackknife_ci, BootstrapParams, \
    bootstrap_methods, regression_conf_methods
from .classification._formulas import get_positive_negative_counts
from ._validation import binarize_labels

# Export the main interface
__all__ = [
    # Main unified interface
    'MetricEvaluator',
    'evaluate_metric',
    'TaskType',

    # Classification metrics
    'accuracy_score', 'ppv_score', 'npv_score', 'tpr_score',
    'fpr_score', 'tnr_score', 'precision_score', 'recall_score',
    'f1_score', 'roc_auc_score', 'jaccard_score', 'classification_report_with_ci',

    # Regression metrics
    'mae', 'mse', 'rmse', 'r2_score', 'mape', 'adjusted_r2_score',
    'sym_mean_abs_per_error', 'rmse_log', 'med_abs_err', 'huber_loss',
    'exp_var_score', 'mean_bia_dev', 'iou',

    # Detection metrics
    'map', 'map50', 'precision', 'recall',

    # Result object and warning codes
    'CIResult', 'compare_models', 'ComparisonResult', 'binary_metric_ci', 'continuous_stat_ci',
    'verification_rate_ci', 'InferCIWarning', 'WARNING_CODES', 'WARNING_MESSAGES',

]
