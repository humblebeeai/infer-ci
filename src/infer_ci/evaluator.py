"""
Unified evaluator for classification and regression metrics with confidence intervals.

This module provides a single interface for computing metrics with confidence intervals
for both classification and regression tasks.
"""

import inspect
import warnings
from typing import List, Union, Tuple, Optional, Dict, Any
import numpy as np
from enum import Enum
import os
from datetime import datetime

# Import classification metrics
from .binary_metrics import (
    accuracy_score, ppv_score, npv_score, tnr_score, tpr_score, fpr_score, proportion_conf_methods, jaccard_score
)
from .takahashi_methods import precision_score, recall_score, f1_score
from .utils import binarize_labels
from . import ci_warnings
from .bootstrap_engine import resolve_seed
from .result import CIResult, _optional_float
from .auc import roc_auc_score

# Import regression metrics
from .regression_metrics import (
    mae, mse, rmse, r2_score, mape, iou, regression_conf_methods,
    med_abs_err, mean_bia_dev, huber_loss, exp_var_score,
    sym_mean_abs_per_error, rmse_log, adjusted_r2_score
)

# Import detection metrics
from .object_detection_metrics import (
    map, map50, precision, recall
)


class TaskType(Enum):
    """Enumeration for task types."""
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    DETECTION = "detection"


class MetricEvaluator:
    """
    Unified evaluator for classification and regression metrics with confidence intervals.
    
    This class provides a clean interface to compute various metrics with confidence intervals
    for both classification and regression tasks without needing to import individual metrics.

    Available Metrics:
    ------------------
    Classification:
        - accuracy
        - precision (PPV)
        - recall (TPR / Sensitivity)
        - specificity (TNR)
        - npv (Negative Predictive Value)
        - fpr (False Positive Rate)
        - f1 (F1 Score, Takahashi method)
        - precision_takahashi (Takahashi method)
        - recall_takahashi (Takahashi method)
        - auc (ROC AUC Score)
    Regression:
        - mae (Mean Absolute Error)
        - mse (Mean Squared Error)
        - rmse (Root Mean Squared Error)
        - r2 (Coefficient of Determination)
        - mape (Mean Absolute Percentage Error)
        - iou (Intersection over Union)
        - med_abs_err (Median Absolute Error)
        - mean_bia_dev (Mean Bias Deviation)
        - huber_loss (Huber Loss, pass delta=...)
        - exp_var_score (Explained Variance Score)
        - sym_mean_abs_per_error (Symmetric Mean Absolute Percentage Error)
        - rmse_log (Root Mean Squared Logarithmic Error)
        - adjusted_r2_score (Adjusted R², pass num_features=...)

    Detection:
        - map (mAP@0.5:0.95 with CI)
        - map50 (mAP@0.5 with CI)
        - precision (Precision with CI)
        - recall (Recall with CI)
    
    Example:
    --------
    >>> evaluator = MetricEvaluator()
    >>> 
    >>> # For regression
    >>> result = evaluator.evaluate(
    ...     y_true=[1, 2, 3, 4, 5], 
    ...     y_pred=[1.1, 2.2, 2.8, 4.1, 4.9],
    ...     task='regression',
    ...     metric='mae',
    ...     method='bootstrap_bca',
    ...     plot=True
    ... ) 
    ... # Specific metric function can also be called directly:  
    >>> mae_val, ci = evaluator.mae(
    ...     y_true=[1, 2, 3, 4, 5], 
    ...     y_pred=[1.1, 2.2, 2.8, 4.1, 4.9],
    ...     confidence_level=0.95,
    ...     method='jackknife'
    ... )
    >>> 
    >>> # For classification  
    >>> result = evaluator.evaluate(
    ...     y_true=[0, 1, 1, 0, 1], 
    ...     y_pred=[0, 1, 0, 0, 1],
    ...     task='classification',
    ...     metric='accuracy',
    ...     method='wilson'
    ... )
    """
    
    def __init__(self):
        """Initialize the MetricEvaluator with available metrics and methods."""
        
        # Classification metrics mapping
        self.classification_metrics = {
            'accuracy': accuracy_score,
            'precision': ppv_score,  # Positive Predictive Value
            'recall': tpr_score,     # True Positive Rate / Sensitivity
            'specificity': tnr_score, # True Negative Rate
            'npv': npv_score,        # Negative Predictive Value
            'fpr': fpr_score,        # False Positive Rate
            'f1': f1_score,          # F1 Score (Takahashi method)
            'precision_takahashi': precision_score,  # Takahashi precision
            'recall_takahashi': recall_score,        # Takahashi recall
            'auc': roc_auc_score,    # ROC AUC Score
            'jaccard': jaccard_score  # Jaccard Score
        }
        
        # Binary metrics that take pos_label directly, and binary-capable metrics
        # whose labels evaluate() maps to 0/1 when pos_label is given.
        self.pos_label_metrics = ('precision', 'recall', 'specificity', 'npv', 'fpr', 'jaccard')
        self.binarized_metrics = ('f1', 'precision_takahashi', 'recall_takahashi')

        # Regression metrics mapping
        self.regression_metrics = {
            'mae': mae,           # Mean Absolute Error
            'mse': mse,           # Mean Squared Error
            'rmse': rmse,         # Root Mean Squared Error
            'r2': r2_score,       # Coefficient of Determination
            'mape': mape,         # Mean Absolute Percentage Error
            'iou': iou,           # Intersection over Union
            'med_abs_err': med_abs_err,                        # Median Absolute Error
            'mean_bia_dev': mean_bia_dev,                      # Mean Bias Deviation
            'huber_loss': huber_loss,                          # Huber Loss (pass delta=...)
            'exp_var_score': exp_var_score,                    # Explained Variance Score
            'sym_mean_abs_per_error': sym_mean_abs_per_error,  # Symmetric MAPE
            'rmse_log': rmse_log,                              # Root Mean Squared Log Error
            'adjusted_r2_score': adjusted_r2_score,            # Adjusted R² (pass num_features=...)
        }

        # Detection metrics mapping
        self.detection_metrics = {
            'map': map,               # mAP@0.5:0.95 with CI
            'map50': map50,           # mAP@0.5 with CI
            'precision': precision,   # Precision with CI
            'recall': recall          # Recall with CI
        }

        # Available methods for each task type
        self.classification_methods = proportion_conf_methods + ['bootstrap_bca', 'bootstrap_percentile', 'bootstrap_basic']
        # Methods that only some classification metrics support, and metrics that
        # accept only some of the methods above.
        bootstrap = ['bootstrap_bca', 'bootstrap_percentile', 'bootstrap_basic']
        self.metric_methods = {
            'f1': self.classification_methods + ['takahashi'],
            'precision_takahashi': self.classification_methods + ['takahashi'],
            'recall_takahashi': self.classification_methods + ['takahashi'],
            'auc': ['delong'] + bootstrap,
        }
        # Metrics whose functions cannot draw a plot (always, or with 3+ classes).
        self.no_plot_metrics = ('f1', 'auc')
        self.binary_plot_only_metrics = ('precision_takahashi', 'recall_takahashi')
        self.regression_methods = regression_conf_methods
        # Detection uses bootstrap methods
        self.detection_methods = ['bootstrap_bca', 'bootstrap_percentile', 'bootstrap_basic']
        
        # Expose individual metric functions as instance methods
        # Classification metrics
        self.accuracy_score = accuracy_score
        self.ppv_score = ppv_score
        self.tpr_score = tpr_score
        self.tnr_score = tnr_score
        self.fpr_score = fpr_score
        self.npv_score = npv_score
        self.f1_score = f1_score
        self.precision_score = precision_score
        self.recall_score = recall_score
        self.roc_auc_score = roc_auc_score
        self.jaccard_score = jaccard_score
        
        # Regression metrics
        self.mae = mae
        self.mse = mse
        self.rmse = rmse
        self.r2_score = r2_score
        self.mape = mape
        self.iou = iou

        # Detection metrics
        self.map = map
        self.map50 = map50
        self.precision = precision
        self.recall = recall
        
    def get_available_metrics(self, task: Union[str, TaskType]) -> List[str]:
        """
        Get list of available metrics for a given task type.
        
        Parameters:
        -----------
        task : str or TaskType
            The task type ('classification' or 'regression')
            
        Returns:
        --------
        List[str]: List of available metric names
        """
        task_str = task.value if isinstance(task, TaskType) else task.lower()

        if task_str == 'classification':
            return list(self.classification_metrics.keys())
        elif task_str == 'regression':
            return list(self.regression_metrics.keys())
        elif task_str == 'detection':
            return list(self.detection_metrics.keys())
        else:
            raise ValueError(f"Unknown task type: {task}. Use 'classification', 'regression', or 'detection'")
    
    def get_available_methods(self, task: Union[str, TaskType]) -> List[str]:
        """
        Get list of available confidence interval methods for a given task type.
        
        Parameters:
        -----------
        task : str or TaskType
            The task type ('classification' or 'regression')
            
        Returns:
        --------
        List[str]: List of available method names
        """
        task_str = task.value if isinstance(task, TaskType) else task.lower()

        if task_str == 'classification':
            return self.classification_methods
        elif task_str == 'regression':
            return self.regression_methods
        elif task_str == 'detection':
            return self.detection_methods
        else:
            raise ValueError(f"Unknown task type: {task}. Use 'classification', 'regression', or 'detection'")
    
    def evaluate(self,
                 y_true: Optional[List[Union[int, float]]] = None,
                 y_pred: Optional[List[Union[int, float]]] = None,
                 task: Union[str, TaskType] = None,
                 metric: str = None,
                 method: str = 'bootstrap_bca',
                 confidence_level: float = 0.95,
                 compute_ci: bool = True,
                 plot: bool = False,
                 model: Optional[Any] = None,
                 data: Optional[str] = None,
                 pos_label: Optional[Any] = None,
                 seed: Optional[int] = None,
                 **kwargs) -> Union[CIResult, float, Tuple[float, Tuple[float, float]], Dict[str, Tuple[float, Tuple[float, float]]]]:
        """
        Evaluate a metric with confidence intervals.

        Parameters:
        -----------
        y_true : List[Union[int, float]], optional
            True labels/values (required for classification and regression tasks)
        y_pred : List[Union[int, float]], optional
            Predicted labels/values (required for classification and regression tasks)
        task : str or TaskType
            Task type ('classification', 'regression', or 'detection')
        metric : str
            Metric name (e.g., 'accuracy', 'mae', 'f1', 'map')
        method : str, optional
            Confidence interval method (default: 'bootstrap_bca')
        confidence_level : float, optional
            Confidence level (default: 0.95)
        compute_ci : bool, optional
            Whether to compute confidence intervals (default: True)
        plot : bool, optional
            Whether to create histogram plot for bootstrap methods (default: False)
        model : Any, optional
            Model object or path (required for detection tasks)
        data : str, optional
            Dataset configuration path (required for detection tasks)
        pos_label : optional
            The positive class for binary classification metrics (precision,
            recall, specificity, npv, fpr, jaccard, f1, precision_takahashi,
            recall_takahashi). By default (None) the labels must be 0 and 1 and
            class 1 is positive. Pass it for other labels, for example
            ``pos_label="yes"`` or ``pos_label=0``. Accuracy does not depend on
            it. Not supported for auc or for regression and detection tasks.
        seed : Optional[int]
            Seed for the bootstrap methods, so that a run can be repeated. With
            a bootstrap method the result always records the seed that was used
            in ``result.seed``; if none is given, one is drawn. ``random_state=``
            still works; passing both raises a ``ValueError``.
        **kwargs : dict
            Additional arguments (e.g., n_resamples for bootstrap methods,
            n_iterations for detection tasks)

        Returns:
        --------
        CIResult
            For classification and regression: a :class:`~infer_ci.result.CIResult`
            with ``estimate``, ``ci_lower``, ``ci_upper``, ``method``, ``confidence``,
            ``n``, ``n_resamples``, ``seed`` and ``warnings``. It also unpacks like
            the tuple returned up to 0.3.0: ``value, (lower, upper) = result``
            (with ``plot=True`` and a saved plot: ``value, (lower, upper), plot_path``).
            Undefined values are ``None`` in the named fields and NaN when unpacked.
            With compute_ci=False the result holds the estimate only: ``ci_lower``,
            ``ci_upper`` and ``method`` are ``None``.
        For detection: what the detection function returns, for example
            (mean_metric, (lower_CI, upper_CI)) or a dictionary with class names
            as keys. Detection results are not a CIResult.

        Example:
        --------
        >>> evaluator = MetricEvaluator()
        >>> # Regression example
        >>> mae_val, ci = evaluator.evaluate(
        ...     y_true=[1, 2, 3, 4, 5],
        ...     y_pred=[1.1, 2.1, 2.9, 4.1, 4.9],
        ...     task='regression',
        ...     metric='mae',
        ...     method='jackknife'
        ... )
        >>> print(f"MAE: {mae_val:.3f}, 95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]")
        >>>
        >>> # Detection example
        >>> from ultralytics import YOLO
        >>> model = YOLO('yolov8n.pt')
        >>> results = model.predict(source='dataset/images')
        >>> map_val, (lower, upper) = evaluator.evaluate(
        ...     y_true='dataset',
        ...     y_pred=results,
        ...     task='detection',
        ...     metric='map',
        ...     method='bootstrap_percentile',
        ...     n_resamples=1000
        ... )
        >>> print(f"mAP@0.5:0.95: {map_val:.3f} [{lower:.3f}, {upper:.3f}]")
        """

        # Validate and normalize task type
        task_str = task.value if isinstance(task, TaskType) else task.lower()
        if task_str not in ['classification', 'regression', 'detection']:
            raise ValueError(f"Unknown task type: {task}. Use 'classification', 'regression', or 'detection'")

        # Handle detection tasks separately (different interface)
        if task_str == 'detection':
            if pos_label is not None:
                raise ValueError("pos_label is only used for classification metrics.")
            # Detection tasks require y_true (dataset path) and y_pred (Results objects)
            if y_true is None or y_pred is None:
                raise ValueError(
                    "Detection tasks require:\n"
                    "  - 'y_true': Path to validation dataset directory (e.g., 'val-dataset')\n"
                    "  - 'y_pred': List of ultralytics Results objects from model.predict()"
                )

            if metric not in self.detection_metrics:
                available = ', '.join(self.detection_metrics.keys())
                raise ValueError(f"Unknown detection metric: {metric}. Available: {available}")

            metric_func = self.detection_metrics[metric]
            if seed is not None:
                if kwargs.get('random_state') is not None:
                    raise ValueError("Pass seed= or random_state=, not both.")
                kwargs['random_state'] = resolve_seed(seed)

            # Call the detection metric function
            try:
                result = metric_func(
                    y_true=y_true,
                    y_pred=y_pred,
                    confidence_level=confidence_level,
                    method=method,
                    compute_ci=compute_ci,
                    plot=plot,
                    **kwargs
                )
                return result

            except Exception as e:
                raise RuntimeError(f"Error computing {metric}: {str(e)}")

        # Handle classification and regression tasks
        if y_true is None or y_pred is None:
            raise ValueError("Classification and regression tasks require 'y_true' and 'y_pred' parameters")

        # Get the appropriate metric function and validate
        if task_str == 'classification':
            if metric not in self.classification_metrics:
                available = ', '.join(self.classification_metrics.keys())
                raise ValueError(f"Unknown classification metric: {metric}. Available: {available}")
            metric_func = self.classification_metrics[metric]

            # Validate method for classification
            allowed = self.metric_methods.get(metric, self.classification_methods)
            if method not in allowed:
                available = ', '.join(allowed)
                raise ValueError(f"Unknown classification method for {metric}: {method}. Available: {available}")

            if pos_label is not None:
                if metric in self.pos_label_metrics:
                    kwargs['pos_label'] = pos_label
                elif metric in self.binarized_metrics:
                    # These metrics take 0/1 labels: map pos_label to 1 first.
                    y_true, y_pred = binarize_labels(y_true, y_pred, pos_label)
                elif metric != 'accuracy':
                    raise ValueError(f"pos_label is not supported for metric {metric!r}.")

        else:  # regression
            if pos_label is not None:
                raise ValueError("pos_label is only used for classification metrics.")
            if metric not in self.regression_metrics:
                available = ', '.join(self.regression_metrics.keys())
                raise ValueError(f"Unknown regression metric: {metric}. Available: {available}")
            metric_func = self.regression_metrics[metric]

            if metric == 'adjusted_r2_score' and 'num_features' not in kwargs:
                raise ValueError("adjusted_r2_score needs num_features=<number of model features>")

            # Validate method for regression
            if method not in self.regression_methods:
                available = ', '.join(self.regression_methods)
                raise ValueError(f"Unknown regression method: {method}. Available: {available}")

        # Set default kwargs for different methods
        is_bootstrap = method.startswith('bootstrap')
        if is_bootstrap and 'n_resamples' not in kwargs:
            kwargs['n_resamples'] = 9999

        # One seed per bootstrap run, recorded in the result. random_state= is
        # the 0.3.0 name and keeps working; a generator object is passed on as
        # it is, and its seed cannot be recorded.
        random_state = kwargs.get('random_state')
        if seed is not None and random_state is not None:
            raise ValueError("Pass seed= or random_state=, not both.")
        seed_used = None
        if seed is not None:
            seed = resolve_seed(seed)
        if is_bootstrap and compute_ci:
            if random_state is None:
                seed_used = resolve_seed(seed)
                kwargs['random_state'] = seed_used
            elif isinstance(random_state, (int, np.integer)) and not isinstance(random_state, (bool, np.bool_)):
                seed_used = int(random_state)

        # Pass plot only when a plot is asked for, and only to metrics that can
        # draw one: the bootstrap helpers behind some metrics reject plot=.
        if plot:
            binary = set(np.unique(y_true)) | set(np.unique(y_pred)) <= {0, 1}
            if task_str == 'classification' and (
                    metric in self.no_plot_metrics
                    or (metric in self.binary_plot_only_metrics and not binary)):
                warnings.warn(f"plot=True is not supported for {metric!r} with these labels; "
                              "no plot is drawn.", UserWarning, stacklevel=2)
            else:
                kwargs['plot'] = True

        # Pass compute_ci only to functions that have it (roc_auc_score does not).
        takes_compute_ci = 'compute_ci' in inspect.signature(metric_func).parameters
        if takes_compute_ci:
            kwargs['compute_ci'] = compute_ci

        # Call the metric function
        try:
            result = metric_func(
                y_true=y_true,
                y_pred=y_pred,
                confidence_level=confidence_level,
                method=method,
                **kwargs
            )
        except Exception as e:
            raise RuntimeError(f"Error computing {metric} with method {method}: {str(e)}")
        return self._to_result(
            result, metric=metric, method=method, confidence_level=confidence_level,
            n=len(y_true), has_interval=compute_ci,
            n_resamples=kwargs.get('n_resamples') if is_bootstrap else None,
            seed=seed_used)

    @staticmethod
    def _to_result(result, metric, method, confidence_level, n, has_interval,
                   n_resamples, seed) -> CIResult:
        """Wrap what a metric function returned into a :class:`CIResult`.

        ``result`` is ``(value, (lower, upper))``, with a plot path as a third
        item when a plot was saved. Without an interval it is the value alone,
        or the same tuple from a function that ignores ``compute_ci`` (for
        example ``roc_auc_score``); then only the value is used.
        An undefined value gets ``ZERO_DENOMINATOR``; a defined value with an
        undefined bound gets ``INTERVAL_UNDEFINED``. The codes are also emitted
        as ``InferCIWarning``.
        """
        extra = {}
        if not has_interval:
            value = result[0] if isinstance(result, tuple) else result
            lower = upper = method = n_resamples = seed = None
        else:
            value, (lower, upper) = result[0], result[1]
            if len(result) > 2:
                extra['plot_path'] = result[2]
        codes = []
        if _optional_float(value) is None:
            codes.append(ci_warnings.ZERO_DENOMINATOR)
        elif has_interval and (_optional_float(lower) is None or _optional_float(upper) is None):
            codes.append(ci_warnings.INTERVAL_UNDEFINED)
        ci_warnings.emit(codes, stacklevel=4)
        return CIResult(
            estimate=value, ci_lower=lower, ci_upper=upper, method=method,
            confidence=confidence_level, n=n, n_resamples=n_resamples, seed=seed,
            warnings=codes, metric=metric, extra=extra)
    
    def evaluate_multiple(self,
                         y_true: List[Union[int, float]], 
                         y_pred: List[Union[int, float]], 
                         task: Union[str, TaskType],
                         metrics: List[str],
                         method: str = 'bootstrap_bca',
                         confidence_level: float = 0.95,
                         compute_ci: bool = True,
                         plot: bool = False,
                         seed: Optional[int] = None,
                         **kwargs) -> Dict[str, CIResult]:
        """
        Evaluate multiple metrics at once.
        
        Parameters:
        -----------
        y_true, y_pred, task, method, confidence_level, compute_ci, plot, seed, **kwargs
            Same as evaluate() method. With a seed, every metric uses the same seed.
        metrics : List[str]
            List of metric names to evaluate
            
        Returns:
        --------
        Dict[str, CIResult]
            Dictionary with metric names as keys and the results of evaluate()
            as values. Each result also unpacks as ``value, (lower, upper)``.
            
        Example:
        --------
        >>> evaluator = MetricEvaluator()
        >>> results = evaluator.evaluate_multiple(
        ...     y_true=[1, 2, 3, 4, 5],
        ...     y_pred=[1.1, 2.1, 2.9, 4.1, 4.9],
        ...     task='regression',
        ...     metrics=['mae', 'rmse', 'r2'],
        ...     method='jackknife'
        ... )
        >>> for metric, (value, ci) in results.items():
        ...     print(f"{metric}: {value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
        """
        results = {}
        for metric in metrics:
            results[metric] = self.evaluate(
                y_true=y_true,
                y_pred=y_pred,
                task=task,
                metric=metric,
                method=method,
                confidence_level=confidence_level,
                compute_ci=compute_ci,
                plot=plot,
                seed=seed,
                **kwargs
            )
        return results
    
    def info(self) -> Dict[str, Any]:
        """
        Get information about available tasks, metrics, and methods.

        Returns:
        --------
        Dict[str, Any]: Dictionary containing all available options
        """
        return {
            'tasks': ['classification', 'regression', 'detection'],
            'classification': {
                'metrics': list(self.classification_metrics.keys()),
                'methods': self.classification_methods
            },
            'regression': {
                'metrics': list(self.regression_metrics.keys()),
                'methods': self.regression_methods
            },
            'detection': {
                'metrics': list(self.detection_metrics.keys()),
                'methods': self.detection_methods
            }
        }
    
    def print_info(self):
        """Print formatted information about available options."""
        print("MetricEvaluator - Available Options")
        print("=" * 40)

        print("\n📊 CLASSIFICATION METRICS:")
        for metric in self.classification_metrics.keys():
            print(f"   - {metric}")

        print(f"\n🔧 Classification Methods: {len(self.classification_methods)}")
        for method in self.classification_methods:
            print(f"   - {method}")

        print("\n📈 REGRESSION METRICS:")
        for metric in self.regression_metrics.keys():
            print(f"   - {metric}")

        print(f"\n🔧 Regression Methods: {len(self.regression_methods)}")
        for method in self.regression_methods:
            print(f"   - {method}")

        print("\n🎯 DETECTION METRICS:")
        for metric in self.detection_metrics.keys():
            print(f"   - {metric}")

        print(f"\n🔧 Detection Methods: {len(self.detection_methods)}")
        for method in self.detection_methods:
            print(f"   - {method}")

        print(f"\nDefault method: bootstrap_bca")
        print(f"Default confidence level: 0.95")


# Convenience function for direct evaluation
def evaluate_metric(y_true: List[Union[int, float]], 
                   y_pred: List[Union[int, float]], 
                   task: Union[str, TaskType],
                   metric: str,
                   method: str = 'bootstrap_bca',
                   confidence_level: float = 0.95,
                   compute_ci: bool = True,
                   plot: bool = False,
                   seed: Optional[int] = None,
                   **kwargs) -> CIResult:
    """
    Convenience function to evaluate a single metric with confidence intervals.
    
    This is a shortcut for MetricEvaluator().evaluate() for quick one-off evaluations.
    
    Parameters and returns are the same as MetricEvaluator.evaluate()
    
    Example:
    --------
    >>> from infer_ci import evaluate_metric
    >>> 
    >>> # Quick regression evaluation  
    >>> mae_val, ci = evaluate_metric(
    ...     y_true=[1, 2, 3, 4, 5],
    ...     y_pred=[1.1, 2.1, 2.9, 4.1, 4.9],
    ...     task='regression', 
    ...     metric='mae'
    ... )
    """
    evaluator = MetricEvaluator()
    return evaluator.evaluate(
        y_true=y_true,
        y_pred=y_pred, 
        task=task,
        metric=metric,
        method=method,
        confidence_level=confidence_level,
        compute_ci=compute_ci,
        plot=plot,
        seed=seed,
        **kwargs
    )