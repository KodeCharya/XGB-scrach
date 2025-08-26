"""XGBoost Regressor API compatible with scikit-learn."""

import numpy as np
from typing import Optional, List, Tuple, Union, Dict, Any
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array

from ..core.booster import Booster
from ..core.utils import validate_params
from ..core.serialization import save_model, load_model


class XGBRegressor(BaseEstimator, RegressorMixin):
    """XGBoost Regressor.
    
    A gradient boosting regressor that uses decision trees as base learners.
    Compatible with scikit-learn API.
    """
    
    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1,
                 max_depth: int = 6, min_child_weight: float = 1.0,
                 reg_lambda: float = 1.0, reg_alpha: float = 0.0,
                 gamma: float = 0.0, subsample: float = 1.0,
                 colsample_bytree: float = 1.0, colsample_bylevel: float = 1.0,
                 colsample_bynode: float = 1.0, max_bins: Optional[int] = 256,
                 objective: str = "reg:squarederror", n_jobs: int = 0,
                 random_state: Optional[int] = None, early_stopping_rounds: Optional[int] = None,
                 eval_metric: Optional[str] = None):
        """Initialize XGBoost Regressor.
        
        Args:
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
            objective: Objective function ('reg:squarederror')
            n_jobs: Number of parallel jobs
            random_state: Random seed
            early_stopping_rounds: Early stopping rounds
            eval_metric: Evaluation metric
        """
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
        self.objective = objective
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.early_stopping_rounds = early_stopping_rounds
        self.eval_metric = eval_metric
        
        # Fitted attributes
        self.booster_: Optional[Booster] = None
        self.feature_importances_: Optional[np.ndarray] = None
        self.best_iteration_: int = 0
        self.best_score_: float = np.inf
        self.evals_result_: Dict[str, Dict[str, List[float]]] = {}
    
    def fit(self, X: np.ndarray, y: np.ndarray,
           eval_set: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
           sample_weight: Optional[np.ndarray] = None,
           verbose: bool = False) -> 'XGBRegressor':
        """Fit the regressor.
        
        Args:
            X: Training features, shape (n_samples, n_features)
            y: Training targets
            eval_set: List of (X_eval, y_eval) tuples for evaluation
            sample_weight: Sample weights
            verbose: Whether to print training progress
            
        Returns:
            Self
        """
        # Validate parameters
        validate_params(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_child_weight=self.min_child_weight,
            reg_lambda=self.reg_lambda,
            reg_alpha=self.reg_alpha,
            gamma=self.gamma,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            colsample_bylevel=self.colsample_bylevel,
            colsample_bynode=self.colsample_bynode,
        )
        
        # Validate input
        X, y = check_X_y(X, y, accept_sparse=False, dtype=np.float32)
        
        # Validate objective
        if self.objective not in ["reg:squarederror"]:
            raise ValueError(f"Invalid objective for regression: {self.objective}")
        
        # Set default eval metric
        eval_metric = self.eval_metric
        if eval_metric is None:
            eval_metric = "rmse"
        
        # Create booster
        self.booster_ = Booster(
            objective=self.objective,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_child_weight=self.min_child_weight,
            reg_lambda=self.reg_lambda,
            reg_alpha=self.reg_alpha,
            gamma=self.gamma,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            colsample_bylevel=self.colsample_bylevel,
            colsample_bynode=self.colsample_bynode,
            max_bins=self.max_bins,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            early_stopping_rounds=self.early_stopping_rounds,
            eval_metric=eval_metric,
        )
        
        # Validate eval_set
        validated_eval_set = None
        if eval_set is not None:
            validated_eval_set = []
            for X_eval, y_eval in eval_set:
                X_eval = check_array(X_eval, accept_sparse=False, dtype=np.float32)
                y_eval = np.asarray(y_eval, dtype=np.float32)
                validated_eval_set.append((X_eval, y_eval))
        
        # Fit booster
        self.booster_.fit(X, y, eval_set=validated_eval_set,
                         sample_weight=sample_weight, verbose=verbose)
        
        # Store results
        self.best_iteration_ = self.booster_.best_iteration
        self.best_score_ = self.booster_.best_score
        self.evals_result_ = self.booster_.evals_result
        
        # Compute feature importances
        importance_dict = self.booster_.get_feature_importance("gain")
        self.feature_importances_ = np.zeros(X.shape[1])
        for feature_idx, importance in importance_dict.items():
            if feature_idx < len(self.feature_importances_):
                self.feature_importances_[feature_idx] = importance
        
        # Normalize feature importances
        if np.sum(self.feature_importances_) > 0:
            self.feature_importances_ /= np.sum(self.feature_importances_)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target values.
        
        Args:
            X: Features, shape (n_samples, n_features)
            
        Returns:
            Predicted target values
        """
        if self.booster_ is None:
            raise ValueError("Regressor has not been fitted")
        
        X = check_array(X, accept_sparse=False, dtype=np.float32)
        
        return self.booster_.predict(X)
    
    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """Get parameters for this estimator.
        
        Args:
            deep: Whether to return parameters of sub-estimators
            
        Returns:
            Parameter dictionary
        """
        return {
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
            "objective": self.objective,
            "n_jobs": self.n_jobs,
            "random_state": self.random_state,
            "early_stopping_rounds": self.early_stopping_rounds,
            "eval_metric": self.eval_metric,
        }
    
    def set_params(self, **params: Any) -> 'XGBRegressor':
        """Set parameters for this estimator.
        
        Args:
            **params: Parameter dictionary
            
        Returns:
            Self
        """
        for param, value in params.items():
            if hasattr(self, param):
                setattr(self, param, value)
            else:
                raise ValueError(f"Invalid parameter: {param}")
        return self
    
    def save_model(self, filepath: str) -> None:
        """Save model to file.
        
        Args:
            filepath: Output file path
        """
        if self.booster_ is None:
            raise ValueError("Regressor has not been fitted")
        
        save_model(self.booster_, filepath)
    
    def load_model(self, filepath: str) -> None:
        """Load model from file.
        
        Args:
            filepath: Input file path
        """
        self.booster_ = load_model(filepath)
    
    def get_booster(self) -> Booster:
        """Get the underlying booster.
        
        Returns:
            Booster instance
        """
        if self.booster_ is None:
            raise ValueError("Regressor has not been fitted")
        
        return self.booster_