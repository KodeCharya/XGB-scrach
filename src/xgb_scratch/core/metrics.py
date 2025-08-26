"""Evaluation metrics for XGBoost."""

import numpy as np
from abc import ABC, abstractmethod
from typing import Union
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score


class Metric(ABC):
    """Base class for evaluation metrics."""
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Metric name."""
        pass
    
    @abstractmethod
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Evaluate the metric.
        
        Args:
            y_true: True labels
            y_pred: Predictions
            
        Returns:
            Metric value
        """
        pass


class RMSEMetric(Metric):
    """Root Mean Squared Error metric."""
    
    @property
    def name(self) -> str:
        return "rmse"
    
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute RMSE."""
        return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


class MAEMetric(Metric):
    """Mean Absolute Error metric."""
    
    @property
    def name(self) -> str:
        return "mae"
    
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute MAE."""
        return float(np.mean(np.abs(y_true - y_pred)))


class LogLossMetric(Metric):
    """Log Loss metric for binary classification."""
    
    @property
    def name(self) -> str:
        return "logloss"
    
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute log loss."""
        if y_pred.ndim == 1:
            # Convert raw predictions to probabilities
            y_prob = 1 / (1 + np.exp(-np.clip(y_pred, -250, 250)))
        else:
            # Already probabilities
            y_prob = y_pred[:, 1] if y_pred.shape[1] == 2 else y_pred
        
        return float(log_loss(y_true, y_prob))


class MultiLogLossMetric(Metric):
    """Multi-class log loss metric."""
    
    @property
    def name(self) -> str:
        return "mlogloss"
    
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute multi-class log loss."""
        if y_pred.ndim == 2:
            # Convert raw predictions to probabilities
            exp_pred = np.exp(y_pred - np.max(y_pred, axis=1, keepdims=True))
            y_prob = exp_pred / np.sum(exp_pred, axis=1, keepdims=True)
        else:
            y_prob = y_pred
        
        return float(log_loss(y_true, y_prob))


class ErrorRateMetric(Metric):
    """Classification error rate metric."""
    
    @property
    def name(self) -> str:
        return "error"
    
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute error rate."""
        if y_pred.ndim == 1:
            # Binary classification with raw predictions
            y_pred_class = (y_pred > 0).astype(int)
        elif y_pred.ndim == 2:
            # Multi-class or binary with probabilities
            y_pred_class = np.argmax(y_pred, axis=1)
        else:
            y_pred_class = y_pred
        
        return float(1.0 - accuracy_score(y_true, y_pred_class))


class AUCMetric(Metric):
    """Area Under the ROC Curve metric."""
    
    @property
    def name(self) -> str:
        return "auc"
    
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute AUC."""
        if y_pred.ndim == 1:
            # Convert raw predictions to probabilities
            y_prob = 1 / (1 + np.exp(-np.clip(y_pred, -250, 250)))
        else:
            # Already probabilities
            y_prob = y_pred[:, 1] if y_pred.shape[1] == 2 else y_pred
        
        try:
            return float(roc_auc_score(y_true, y_prob))
        except ValueError:
            # Handle case where only one class is present
            return 0.5


def get_metric(metric_name: str) -> Metric:
    """Get metric by name.
    
    Args:
        metric_name: Metric name
        
    Returns:
        Metric instance
    """
    metric_map = {
        "rmse": RMSEMetric,
        "mae": MAEMetric,
        "logloss": LogLossMetric,
        "mlogloss": MultiLogLossMetric,
        "error": ErrorRateMetric,
        "auc": AUCMetric,
    }
    
    if metric_name not in metric_map:
        raise ValueError(f"Unknown metric: {metric_name}")
    
    return metric_map[metric_name]()