"""Utility functions for XGBoost implementation."""

import numpy as np
from typing import Tuple, Optional, Union, List
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def check_X_y(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Validate input arrays X and y.
    
    Args:
        X: Feature matrix
        y: Target vector
        
    Returns:
        Validated X and y arrays
        
    Raises:
        ValueError: If arrays are invalid
    """
    X = np.asarray(X)
    y = np.asarray(y)
    
    if X.ndim != 2:
        raise ValueError(f"X must be 2D array, got {X.ndim}D")
    
    if y.ndim != 1:
        raise ValueError(f"y must be 1D array, got {y.ndim}D")
    
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X and y must have same number of samples: {X.shape[0]} vs {y.shape[0]}")
    
    if X.shape[0] == 0:
        raise ValueError("X and y cannot be empty")
    
    return X, y


def check_array(X: np.ndarray, ensure_2d: bool = True) -> np.ndarray:
    """Validate input array.
    
    Args:
        X: Input array
        ensure_2d: Whether to ensure 2D shape
        
    Returns:
        Validated array
    """
    X = np.asarray(X)
    
    if ensure_2d and X.ndim == 1:
        X = X.reshape(1, -1)
    
    if ensure_2d and X.ndim != 2:
        raise ValueError(f"Array must be 2D, got {X.ndim}D")
    
    return X


def train_test_split_stratified(X: np.ndarray, y: np.ndarray, test_size: float = 0.2,
                               random_state: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train-test split.
    
    Args:
        X: Feature matrix
        y: Target vector
        test_size: Fraction of data for test set
        random_state: Random seed
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def encode_labels(y: np.ndarray) -> Tuple[np.ndarray, LabelEncoder]:
    """Encode string labels to integers.
    
    Args:
        y: Label array
        
    Returns:
        Encoded labels and fitted encoder
    """
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    return y_encoded, encoder


def compute_sample_weights(y: np.ndarray, class_weight: Optional[Union[str, dict]] = None) -> np.ndarray:
    """Compute sample weights based on class weights.
    
    Args:
        y: Target labels
        class_weight: Class weight specification
        
    Returns:
        Sample weights
    """
    if class_weight is None:
        return np.ones(len(y))
    
    if class_weight == "balanced":
        # Compute balanced weights
        unique_classes, class_counts = np.unique(y, return_counts=True)
        n_samples = len(y)
        n_classes = len(unique_classes)
        
        # Weight inversely proportional to class frequency
        class_weights = n_samples / (n_classes * class_counts)
        weight_dict = dict(zip(unique_classes, class_weights))
    elif isinstance(class_weight, dict):
        weight_dict = class_weight
    else:
        raise ValueError("class_weight must be None, 'balanced', or a dictionary")
    
    # Map weights to samples
    sample_weights = np.array([weight_dict.get(label, 1.0) for label in y])
    return sample_weights


def validate_params(**params) -> None:
    """Validate hyperparameters.
    
    Args:
        **params: Parameter dictionary
        
    Raises:
        ValueError: If parameters are invalid
    """
    if "n_estimators" in params:
        if params["n_estimators"] <= 0:
            raise ValueError("n_estimators must be positive")
    
    if "learning_rate" in params:
        if params["learning_rate"] <= 0:
            raise ValueError("learning_rate must be positive")
    
    if "max_depth" in params:
        if params["max_depth"] <= 0:
            raise ValueError("max_depth must be positive")
    
    if "min_child_weight" in params:
        if params["min_child_weight"] < 0:
            raise ValueError("min_child_weight must be non-negative")
    
    if "reg_lambda" in params:
        if params["reg_lambda"] < 0:
            raise ValueError("reg_lambda must be non-negative")
    
    if "reg_alpha" in params:
        if params["reg_alpha"] < 0:
            raise ValueError("reg_alpha must be non-negative")
    
    if "gamma" in params:
        if params["gamma"] < 0:
            raise ValueError("gamma must be non-negative")
    
    if "subsample" in params:
        if not 0 < params["subsample"] <= 1:
            raise ValueError("subsample must be in (0, 1]")
    
    for param in ["colsample_bytree", "colsample_bylevel", "colsample_bynode"]:
        if param in params:
            if not 0 < params[param] <= 1:
                raise ValueError(f"{param} must be in (0, 1]")


def clip_predictions(predictions: np.ndarray, clip_value: float = 250.0) -> np.ndarray:
    """Clip predictions to avoid numerical overflow.
    
    Args:
        predictions: Raw predictions
        clip_value: Clipping threshold
        
    Returns:
        Clipped predictions
    """
    return np.clip(predictions, -clip_value, clip_value)


def safe_log(x: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    """Compute log with numerical stability.
    
    Args:
        x: Input array
        eps: Small value to add for stability
        
    Returns:
        Log of x
    """
    return np.log(np.maximum(x, eps))


def safe_exp(x: np.ndarray, clip_value: float = 250.0) -> np.ndarray:
    """Compute exp with numerical stability.
    
    Args:
        x: Input array
        clip_value: Clipping threshold
        
    Returns:
        Exp of x
    """
    x_clipped = np.clip(x, -clip_value, clip_value)
    return np.exp(x_clipped)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid function.
    
    Args:
        x: Input array
        
    Returns:
        Sigmoid of x
    """
    return np.where(
        x >= 0,
        1 / (1 + np.exp(-x)),
        np.exp(x) / (1 + np.exp(x))
    )


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax function.
    
    Args:
        x: Input array
        axis: Axis along which to compute softmax
        
    Returns:
        Softmax of x
    """
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def get_n_jobs(n_jobs: int) -> int:
    """Get actual number of jobs for parallel processing.
    
    Args:
        n_jobs: Requested number of jobs
        
    Returns:
        Actual number of jobs
    """
    if n_jobs == 0:
        return 1
    elif n_jobs < 0:
        import multiprocessing
        return max(1, multiprocessing.cpu_count() + n_jobs + 1)
    else:
        return n_jobs


def memory_usage_mb() -> float:
    """Get current memory usage in MB.
    
    Returns:
        Memory usage in MB
    """
    try:
        import psutil
        process = psutil.Process()
        return process.memory_info().rss / 1024 / 1024
    except ImportError:
        return 0.0


def set_random_seed(seed: Optional[int]) -> None:
    """Set random seed for reproducibility.
    
    Args:
        seed: Random seed
    """
    if seed is not None:
        np.random.seed(seed)


class EarlyStopping:
    """Early stopping utility."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = "min"):
        """Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait for improvement
            min_delta: Minimum change to qualify as improvement
            mode: 'min' for minimizing metric, 'max' for maximizing
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = np.inf if mode == "min" else -np.inf
        self.wait = 0
        self.stopped_epoch = 0
    
    def __call__(self, score: float, epoch: int) -> bool:
        """Check if training should stop.
        
        Args:
            score: Current metric score
            epoch: Current epoch
            
        Returns:
            True if training should stop
        """
        if self.mode == "min":
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta
        
        if improved:
            self.best_score = score
            self.wait = 0
        else:
            self.wait += 1
        
        if self.wait >= self.patience:
            self.stopped_epoch = epoch
            return True
        
        return False