"""Objective functions for XGBoost with gradients and hessians."""

import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Union


class Objective(ABC):
    """Base class for objective functions."""
    
    @abstractmethod
    def gradient_hessian(self, y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute gradients and hessians.
        
        Args:
            y_true: True labels
            y_pred: Predicted values (raw scores)
            
        Returns:
            Tuple of (gradients, hessians)
        """
        pass
    
    @abstractmethod
    def loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute loss value."""
        pass


class SquaredErrorObjective(Objective):
    """Squared error objective for regression."""
    
    def gradient_hessian(self, y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute gradients and hessians for squared error.
        
        For L(y, f) = 0.5 * (y - f)^2:
        - gradient = f - y
        - hessian = 1
        """
        grad = y_pred - y_true
        hess = np.ones_like(y_true)
        return grad, hess
    
    def loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean squared error."""
        return float(np.mean((y_true - y_pred) ** 2))


class LogisticObjective(Objective):
    """Logistic objective for binary classification."""
    
    def gradient_hessian(self, y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute gradients and hessians for logistic loss.
        
        For L(y, f) = log(1 + exp(-y*f)) where y ∈ {-1, 1}:
        - gradient = -y / (1 + exp(y*f))
        - hessian = exp(y*f) / (1 + exp(y*f))^2
        
        We use the sigmoid parameterization where y ∈ {0, 1} and p = sigmoid(f):
        - gradient = p - y
        - hessian = p * (1 - p)
        """
        # Clip predictions to avoid overflow
        y_pred_clipped = np.clip(y_pred, -250, 250)
        prob = self._sigmoid(y_pred_clipped)
        
        grad = prob - y_true
        hess = prob * (1 - prob)
        
        # Ensure hessian is not too small for numerical stability
        hess = np.maximum(hess, 1e-16)
        
        return grad, hess
    
    def loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Binary cross-entropy loss."""
        y_pred_clipped = np.clip(y_pred, -250, 250)
        prob = self._sigmoid(y_pred_clipped)
        prob = np.clip(prob, 1e-15, 1 - 1e-15)
        
        return float(-np.mean(y_true * np.log(prob) + (1 - y_true) * np.log(1 - prob)))
    
    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        """Numerically stable sigmoid function."""
        return np.where(
            x >= 0,
            1 / (1 + np.exp(-x)),
            np.exp(x) / (1 + np.exp(x))
        )


class SoftmaxObjective(Objective):
    """Softmax objective for multi-class classification."""
    
    def __init__(self, num_classes: int):
        self.num_classes = num_classes
    
    def gradient_hessian(self, y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute gradients and hessians for softmax loss.
        
        Args:
            y_true: One-hot encoded labels, shape (n_samples, n_classes)
            y_pred: Raw predictions, shape (n_samples, n_classes)
            
        Returns:
            Gradients and hessians, both shape (n_samples, n_classes)
        """
        # Compute softmax probabilities
        prob = self._softmax(y_pred)
        
        # Gradient: p - y
        grad = prob - y_true
        
        # Hessian: p * (1 - p) for diagonal, -p_i * p_j for off-diagonal
        # For XGBoost, we use the diagonal approximation: p * (1 - p)
        hess = prob * (1 - prob)
        
        # Ensure hessian is not too small
        hess = np.maximum(hess, 1e-16)
        
        return grad, hess
    
    def loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Multi-class cross-entropy loss."""
        prob = self._softmax(y_pred)
        prob = np.clip(prob, 1e-15, 1 - 1e-15)
        
        return float(-np.mean(np.sum(y_true * np.log(prob), axis=1)))
    
    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        """Numerically stable softmax function."""
        # Subtract max for numerical stability
        x_shifted = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(x_shifted)
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def get_objective(objective: str, num_classes: int = 2) -> Objective:
    """Get objective function by name.
    
    Args:
        objective: Objective name ('reg:squarederror', 'binary:logistic', 'multi:softprob')
        num_classes: Number of classes for multi-class
        
    Returns:
        Objective instance
    """
    if objective == "reg:squarederror":
        return SquaredErrorObjective()
    elif objective == "binary:logistic":
        return LogisticObjective()
    elif objective == "multi:softprob":
        return SoftmaxObjective(num_classes)
    else:
        raise ValueError(f"Unknown objective: {objective}")