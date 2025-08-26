"""Feature importance computation and utilities."""

import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

from .booster import Booster


def get_feature_importance(booster: Booster, importance_type: str = "gain",
                          max_num_features: Optional[int] = None) -> Dict[int, float]:
    """Get feature importance from booster.
    
    Args:
        booster: Trained booster
        importance_type: Type of importance ('gain', 'cover', 'frequency')
        max_num_features: Maximum number of features to return
        
    Returns:
        Dictionary mapping feature indices to importance scores
    """
    importance = booster.get_feature_importance(importance_type)
    
    if max_num_features is not None:
        # Sort by importance and take top features
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        importance = dict(sorted_features[:max_num_features])
    
    return importance


def normalize_importance(importance: Dict[int, float]) -> Dict[int, float]:
    """Normalize importance scores to sum to 1.
    
    Args:
        importance: Raw importance scores
        
    Returns:
        Normalized importance scores
    """
    total = sum(importance.values())
    if total == 0:
        return importance
    
    return {feature: score / total for feature, score in importance.items()}


def get_top_features(importance: Dict[int, float], n_features: int = 10) -> List[Tuple[int, float]]:
    """Get top N most important features.
    
    Args:
        importance: Feature importance scores
        n_features: Number of top features to return
        
    Returns:
        List of (feature_index, importance_score) tuples
    """
    sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    return sorted_features[:n_features]


def compute_permutation_importance(booster: Booster, X: np.ndarray, y: np.ndarray,
                                 metric_func: callable, n_repeats: int = 5,
                                 random_state: Optional[int] = None) -> Dict[int, float]:
    """Compute permutation importance.
    
    Args:
        booster: Trained booster
        X: Feature matrix
        y: True labels
        metric_func: Function to compute metric (lower is better)
        n_repeats: Number of permutation repeats
        random_state: Random seed
        
    Returns:
        Permutation importance scores
    """
    rng = np.random.RandomState(random_state)
    
    # Baseline score
    baseline_predictions = booster.predict(X)
    baseline_score = metric_func(y, baseline_predictions)
    
    importance = {}
    
    for feature_idx in range(X.shape[1]):
        scores = []
        
        for _ in range(n_repeats):
            # Create copy and permute feature
            X_permuted = X.copy()
            X_permuted[:, feature_idx] = rng.permutation(X_permuted[:, feature_idx])
            
            # Compute score with permuted feature
            permuted_predictions = booster.predict(X_permuted)
            permuted_score = metric_func(y, permuted_predictions)
            
            # Importance is increase in error
            scores.append(permuted_score - baseline_score)
        
        importance[feature_idx] = np.mean(scores)
    
    return importance


def compute_shap_values(booster: Booster, X: np.ndarray, background_X: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute SHAP values (simplified tree-based approximation).
    
    Note: This is a simplified implementation. For production use,
    consider using the official SHAP library.
    
    Args:
        booster: Trained booster
        X: Samples to explain
        background_X: Background dataset for baseline
        
    Returns:
        SHAP values, shape (n_samples, n_features)
    """
    if background_X is None:
        background_X = X
    
    # Compute baseline (average prediction on background)
    baseline = np.mean(booster.predict(background_X))
    
    # Initialize SHAP values
    shap_values = np.zeros((X.shape[0], X.shape[1]))
    
    # For each sample
    for i in range(X.shape[0]):
        sample = X[i:i+1]
        sample_pred = booster.predict(sample)[0]
        
        # For each feature
        for j in range(X.shape[1]):
            # Create dataset with feature j replaced by background values
            X_background = np.tile(sample, (background_X.shape[0], 1))
            X_background[:, j] = background_X[:, j]
            
            # Compute average prediction without feature j
            pred_without_j = np.mean(booster.predict(X_background))
            
            # SHAP value is difference
            shap_values[i, j] = sample_pred - pred_without_j
    
    return shap_values


class FeatureImportanceTracker:
    """Track feature importance across multiple models or iterations."""
    
    def __init__(self):
        self.importance_history: List[Dict[int, float]] = []
        self.importance_types: List[str] = []
    
    def add_importance(self, importance: Dict[int, float], importance_type: str = "gain") -> None:
        """Add importance scores from a model.
        
        Args:
            importance: Feature importance scores
            importance_type: Type of importance
        """
        self.importance_history.append(importance.copy())
        self.importance_types.append(importance_type)
    
    def get_average_importance(self, importance_type: Optional[str] = None) -> Dict[int, float]:
        """Get average importance across all tracked models.
        
        Args:
            importance_type: Filter by importance type (None for all)
            
        Returns:
            Average importance scores
        """
        if not self.importance_history:
            return {}
        
        # Filter by type if specified
        if importance_type is not None:
            indices = [i for i, t in enumerate(self.importance_types) if t == importance_type]
            if not indices:
                return {}
            history = [self.importance_history[i] for i in indices]
        else:
            history = self.importance_history
        
        # Compute average
        all_features = set()
        for importance in history:
            all_features.update(importance.keys())
        
        avg_importance = {}
        for feature in all_features:
            scores = [importance.get(feature, 0.0) for importance in history]
            avg_importance[feature] = np.mean(scores)
        
        return avg_importance
    
    def get_importance_stability(self) -> Dict[int, float]:
        """Get stability (inverse of variance) of importance scores.
        
        Returns:
            Stability scores (higher is more stable)
        """
        if len(self.importance_history) < 2:
            return {}
        
        all_features = set()
        for importance in self.importance_history:
            all_features.update(importance.keys())
        
        stability = {}
        for feature in all_features:
            scores = [importance.get(feature, 0.0) for importance in self.importance_history]
            variance = np.var(scores)
            stability[feature] = 1.0 / (1.0 + variance)  # Higher is more stable
        
        return stability