"""XGBoost booster with training loop and early stopping."""

import numpy as np
from typing import List, Optional, Dict, Any, Tuple, Union
import logging

from .objectives import Objective, get_objective
from .builder import TreeBuilder
from .tree import Tree
from .metrics import get_metric, Metric

logger = logging.getLogger(__name__)


class Booster:
    """XGBoost booster that manages the ensemble of trees."""
    
    def __init__(self, objective: str = "reg:squarederror", n_estimators: int = 100,
                 learning_rate: float = 0.1, max_depth: int = 6,
                 min_child_weight: float = 1.0, reg_lambda: float = 1.0,
                 reg_alpha: float = 0.0, gamma: float = 0.0,
                 subsample: float = 1.0, colsample_bytree: float = 1.0,
                 colsample_bylevel: float = 1.0, colsample_bynode: float = 1.0,
                 max_bins: Optional[int] = 256, n_jobs: int = 0,
                 random_state: Optional[int] = None, early_stopping_rounds: Optional[int] = None,
                 eval_metric: Optional[str] = None):
        """Initialize booster.
        
        Args:
            objective: Objective function name
            n_estimators: Number of boosting rounds
            learning_rate: Learning rate (eta)
            max_depth: Maximum tree depth
            min_child_weight: Minimum sum of hessians in a child
            reg_lambda: L2 regularization parameter
            reg_alpha: L1 regularization parameter
            gamma: Minimum split gain threshold
            subsample: Fraction of samples to use per tree
            colsample_bytree: Fraction of features to use per tree
            colsample_bylevel: Fraction of features to use per level
            colsample_bynode: Fraction of features to use per node
            max_bins: Maximum number of bins for histogram
            n_jobs: Number of parallel jobs
            random_state: Random seed
            early_stopping_rounds: Early stopping rounds
            eval_metric: Evaluation metric name
        """
        self.objective_name = objective
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.gamma = gamma
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.colsample_bylevel = colsample_bylevel
        self.colsample_bynode = colsample_bynode
        self.max_bins = max_bins
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.early_stopping_rounds = early_stopping_rounds
        self.eval_metric = eval_metric
        
        # Initialize components
        self.objective: Optional[Objective] = None
        self.metric: Optional[Metric] = None
        self.tree_builder: Optional[TreeBuilder] = None
        self.trees: List[Tree] = []
        self.base_score = 0.0
        self.num_classes = 2
        
        # Training state
        self.best_iteration = 0
        self.best_score = np.inf
        self.evals_result: Dict[str, Dict[str, List[float]]] = {}
        
        self.rng = np.random.RandomState(random_state)
    
    def fit(self, X: np.ndarray, y: np.ndarray,
           eval_set: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
           sample_weight: Optional[np.ndarray] = None,
           verbose: bool = True) -> None:
        """Fit the booster.
        
        Args:
            X: Training features, shape (n_samples, n_features)
            y: Training labels
            eval_set: List of (X_eval, y_eval) tuples for evaluation
            sample_weight: Sample weights
            verbose: Whether to print training progress
        """
        # Determine task type and number of classes
        self._setup_task(y)
        
        # Initialize objective and metric
        self.objective = get_objective(self.objective_name, self.num_classes)
        if self.eval_metric:
            self.metric = get_metric(self.eval_metric)
        
        # Initialize tree builder
        self.tree_builder = TreeBuilder(
            max_depth=self.max_depth,
            min_child_weight=self.min_child_weight,
            reg_lambda=self.reg_lambda,
            reg_alpha=self.reg_alpha,
            gamma=self.gamma,
            max_bins=self.max_bins,
            colsample_bytree=self.colsample_bytree,
            colsample_bylevel=self.colsample_bylevel,
            colsample_bynode=self.colsample_bynode,
            n_jobs=self.n_jobs,
            random_state=self.random_state
        )
        
        # Prepare labels for multi-class
        if self.objective_name == "multi:softprob":
            y_transformed = self._to_one_hot(y)
        else:
            y_transformed = y.copy()
        
        # Initialize predictions with base score
        if self.objective_name == "multi:softprob":
            predictions = np.full((X.shape[0], self.num_classes), self.base_score)
        else:
            predictions = np.full(X.shape[0], self.base_score)
        
        # Initialize evaluation tracking
        self.evals_result = {}
        if eval_set:
            for i, (X_eval, y_eval) in enumerate(eval_set):
                eval_name = f"eval_{i}"
                self.evals_result[eval_name] = {}
                if self.metric:
                    self.evals_result[eval_name][self.metric.name] = []
        
        # Training loop
        for iteration in range(self.n_estimators):
            # Compute gradients and hessians
            if self.objective_name == "multi:softprob":
                y_eval_transformed = self._to_one_hot(y)
                gradients, hessians = self.objective.gradient_hessian(y_eval_transformed, predictions)
                # Flatten for tree building
                gradients = gradients.flatten()
                hessians = hessians.flatten()
                # Expand sample indices for multi-class
                sample_indices = self._get_sample_indices_multiclass(X.shape[0])
                X_expanded = np.repeat(X, self.num_classes, axis=0)
            else:
                gradients, hessians = self.objective.gradient_hessian(y_transformed, predictions)
                sample_indices = self._get_sample_indices(X.shape[0])
                X_expanded = X
            
            # Build tree
            tree = self.tree_builder.fit_tree(X_expanded, gradients, hessians, sample_indices)
            self.trees.append(tree)
            
            # Update predictions
            if self.objective_name == "multi:softprob":
                tree_predictions = tree.predict(X_expanded).reshape(-1, self.num_classes)
                predictions += self.learning_rate * tree_predictions
            else:
                tree_predictions = tree.predict(X)
                predictions += self.learning_rate * tree_predictions
            
            # Evaluate on validation sets
            if eval_set and self.metric:
                for i, (X_eval, y_eval) in enumerate(eval_set):
                    eval_name = f"eval_{i}"
                    eval_predictions = self.predict(X_eval, num_iteration=iteration + 1)
                    eval_score = self.metric.evaluate(y_eval, eval_predictions)
                    self.evals_result[eval_name][self.metric.name].append(eval_score)
                    
                    # Check for early stopping
                    if i == 0:  # Use first eval set for early stopping
                        if self._should_stop_early(eval_score, iteration):
                            if verbose:
                                logger.info(f"Early stopping at iteration {iteration}")
                            break
            
            # Log progress
            if verbose and (iteration + 1) % 10 == 0:
                log_msg = f"Iteration {iteration + 1}/{self.n_estimators}"
                if eval_set and self.metric:
                    eval_score = self.evals_result["eval_0"][self.metric.name][-1]
                    log_msg += f", {self.metric.name}: {eval_score:.6f}"
                logger.info(log_msg)
    
    def predict(self, X: np.ndarray, num_iteration: Optional[int] = None) -> np.ndarray:
        """Make predictions.
        
        Args:
            X: Features, shape (n_samples, n_features)
            num_iteration: Number of trees to use (None for all)
            
        Returns:
            Predictions
        """
        if not self.trees:
            raise ValueError("Booster has not been fitted")
        
        n_trees = len(self.trees) if num_iteration is None else min(num_iteration, len(self.trees))
        
        if self.objective_name == "multi:softprob":
            predictions = np.full((X.shape[0], self.num_classes), self.base_score)
            X_expanded = np.repeat(X, self.num_classes, axis=0)
            
            for i in range(n_trees):
                tree_predictions = self.trees[i].predict(X_expanded).reshape(-1, self.num_classes)
                predictions += self.learning_rate * tree_predictions
        else:
            predictions = np.full(X.shape[0], self.base_score)
            
            for i in range(n_trees):
                tree_predictions = self.trees[i].predict(X)
                predictions += self.learning_rate * tree_predictions
        
        return predictions
    
    def predict_proba(self, X: np.ndarray, num_iteration: Optional[int] = None) -> np.ndarray:
        """Predict class probabilities.
        
        Args:
            X: Features
            num_iteration: Number of trees to use
            
        Returns:
            Class probabilities
        """
        raw_predictions = self.predict(X, num_iteration)
        
        if self.objective_name == "binary:logistic":
            # Convert to probabilities using sigmoid
            prob_positive = 1 / (1 + np.exp(-np.clip(raw_predictions, -250, 250)))
            return np.column_stack([1 - prob_positive, prob_positive])
        elif self.objective_name == "multi:softprob":
            # Convert to probabilities using softmax
            exp_pred = np.exp(raw_predictions - np.max(raw_predictions, axis=1, keepdims=True))
            return exp_pred / np.sum(exp_pred, axis=1, keepdims=True)
        else:
            raise ValueError(f"predict_proba not supported for objective {self.objective_name}")
    
    def get_feature_importance(self, importance_type: str = "gain") -> Dict[int, float]:
        """Get feature importance scores.
        
        Args:
            importance_type: Type of importance ('gain', 'cover', 'frequency')
            
        Returns:
            Feature importance dictionary
        """
        importance = {}
        
        for tree in self.trees:
            tree_importance = tree.get_feature_importance(importance_type)
            for feature_idx, score in tree_importance.items():
                importance[feature_idx] = importance.get(feature_idx, 0.0) + score
        
        return importance
    
    def _setup_task(self, y: np.ndarray) -> None:
        """Setup task-specific parameters."""
        if self.objective_name == "reg:squarederror":
            self.base_score = float(np.mean(y))
            self.num_classes = 1
        elif self.objective_name == "binary:logistic":
            pos_rate = np.mean(y)
            self.base_score = np.log(pos_rate / (1 - pos_rate)) if pos_rate > 0 and pos_rate < 1 else 0.0
            self.num_classes = 2
        elif self.objective_name == "multi:softprob":
            unique_classes = np.unique(y)
            self.num_classes = len(unique_classes)
            self.base_score = 0.0
        else:
            self.base_score = 0.0
    
    def _to_one_hot(self, y: np.ndarray) -> np.ndarray:
        """Convert labels to one-hot encoding."""
        n_samples = len(y)
        one_hot = np.zeros((n_samples, self.num_classes))
        one_hot[np.arange(n_samples), y.astype(int)] = 1
        return one_hot
    
    def _get_sample_indices(self, n_samples: int) -> np.ndarray:
        """Get sample indices with subsampling."""
        if self.subsample >= 1.0:
            return np.arange(n_samples)
        
        n_subsample = max(1, int(self.subsample * n_samples))
        return self.rng.choice(n_samples, n_subsample, replace=False)
    
    def _get_sample_indices_multiclass(self, n_samples: int) -> np.ndarray:
        """Get sample indices for multi-class (expanded)."""
        base_indices = self._get_sample_indices(n_samples)
        # Expand indices for each class
        expanded_indices = []
        for class_idx in range(self.num_classes):
            expanded_indices.extend(base_indices + class_idx * n_samples)
        return np.array(expanded_indices)
    
    def _should_stop_early(self, eval_score: float, iteration: int) -> bool:
        """Check if early stopping criteria are met."""
        if self.early_stopping_rounds is None:
            return False
        
        # For metrics where lower is better
        if eval_score < self.best_score:
            self.best_score = eval_score
            self.best_iteration = iteration
            return False
        
        # Check if we should stop
        return iteration - self.best_iteration >= self.early_stopping_rounds
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert booster to dictionary for serialization."""
        return {
            "objective": self.objective_name,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "reg_lambda": self.reg_lambda,
            "reg_alpha": self.reg_alpha,
            "gamma": self.gamma,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "colsample_bylevel": self.colsample_bylevel,
            "colsample_bynode": self.colsample_bynode,
            "max_bins": self.max_bins,
            "base_score": self.base_score,
            "num_classes": self.num_classes,
            "best_iteration": self.best_iteration,
            "best_score": self.best_score,
            "trees": [tree.to_dict() for tree in self.trees],
            "evals_result": self.evals_result,
        }