"""XGBoost Classifier API compatible with scikit-learn."""

import numpy as np
from typing import Optional, List, Tuple, Union, Dict, Any
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array
from sklearn.utils.multiclass import check_classification_targets

from ..core.booster import Booster
from ..core.utils import encode_labels, compute_sample_weights, validate_params
from ..core.serialization import save_model, load_model


class XGBClassifier(BaseEstimator, ClassifierMixin):
    """XGBoost Classifier.
    
    A gradient boosting classifier that uses decision trees as base learners.
    Compatible with scikit-learn API.
    """
    
    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1,
                 max_depth: int = 6, min_child_weight: float = 1.0,
                 reg_lambda: float = 1.0, reg_alpha: float = 0.0,
                 gamma: float = 0.0, subsample: float = 1.0,
                 colsample_bytree: float = 1.0, colsample_bylevel: float = 1.0,
                 colsample_bynode: float = 1.0, max_bins: Optional[int] = 256,
                 objective: str = "binary:logistic", n_jobs: int = 0,
                 random_state: Optional[int] = None, early_stopping_rounds: Optional[int] = None,
                 eval_metric: Optional[str] = None, class_weight: Optional[Union[str, Dict]] = None):
        """Initialize XGBoost Classifier.
        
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
            objective: Objective function ('binary:logistic' or 'multi:softprob')
            n_jobs: Number of parallel jobs
            random_state: Random seed
            early_stopping_rounds: Early stopping rounds
            eval_metric: Evaluation metric
            class_weight: Class weights ('balanced' or dict)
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
        self.class_weight = class_weight
        
        # Fitted attributes
        self.booster_: Optional[Booster] = None
        self.classes_: Optional[np.ndarray] = None
        self.n_classes_: int = 0
        self.label_encoder_: Optional[Any] = None
        self.feature_importances_: Optional[np.ndarray] = None
        self.best_iteration_: int = 0
        self.best_score_: float = np.inf
        self.evals_result_: Dict[str, Dict[str, List[float]]] = {}
    
    def fit(self, X: np.ndarray, y: np.ndarray,
           eval_set: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
           sample_weight: Optional[np.ndarray] = None,
           verbose: bool = False) -> 'XGBClassifier':
        """Fit the classifier.
        
        Args:
            X: Training features, shape (n_samples, n_features)
            y: Training labels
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
        check_classification_targets(y)
        
        # Encode labels
        self.label_encoder_, y_encoded = encode_labels(y)
        self.classes_ = self.label_encoder_.classes_
        self.n_classes_ = len(self.classes_)
        
        # Determine objective
        if self.objective == "auto":
            objective = "binary:logistic" if self.n_classes_ == 2 else "multi:softprob"
        else:
            objective = self.objective
        
        # Validate objective
        if self.n_classes_ == 2 and objective not in ["binary:logistic"]:
            raise ValueError(f"Invalid objective for binary classification: {objective}")
        elif self.n_classes_ > 2 and objective not in ["multi:softprob"]:
            raise ValueError(f"Invalid objective for multi-class classification: {objective}")
        
        # Compute sample weights
        if sample_weight is None:
            sample_weight = compute_sample_weights(y_encoded, self.class_weight)
        
        # Set default eval metric
        eval_metric = self.eval_metric
        if eval_metric is None:
            eval_metric = "logloss" if objective == "binary:logistic" else "mlogloss"
        
        # Create booster
        self.booster_ = Booster(
            objective=objective,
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
        
        # Encode eval_set labels
        encoded_eval_set = None
        if eval_set is not None:
            encoded_eval_set = []
            for X_eval, y_eval in eval_set:
                X_eval = check_array(X_eval, accept_sparse=False, dtype=np.float32)
                y_eval_encoded = self.label_encoder_.transform(y_eval)
                encoded_eval_set.append((X_eval, y_eval_encoded))
        
        # Fit booster
        self.booster_.fit(X, y_encoded, eval_set=encoded_eval_set,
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
        """Predict class labels.
        
        Args:
            X: Features, shape (n_samples, n_features)
            
        Returns:
            Predicted class labels
        """
        if self.booster_ is None:
            raise ValueError("Classifier has not been fitted")
        
        X = check_array(X, accept_sparse=False, dtype=np.float32)
        
        # Get probabilities and convert to class predictions
        probabilities = self.predict_proba(X)
        predictions = np.argmax(probabilities, axis=1)
        
        # Decode labels
        return self.label_encoder_.inverse_transform(predictions)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities.
        
        Args:
            X: Features, shape (n_samples, n_features)
            
        Returns:
            Class probabilities, shape (n_samples, n_classes)
        """
        if self.booster_ is None:
            raise ValueError("Classifier has not been fitted")
        
        X = check_array(X, accept_sparse=False, dtype=np.float32)
        
        return self.booster_.predict_proba(X)
    
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Compute decision function values.
        
        Args:
            X: Features, shape (n_samples, n_features)
            
        Returns:
            Decision function values
        """
        if self.booster_ is None:
            raise ValueError("Classifier has not been fitted")
        
        X = check_array(X, accept_sparse=False, dtype=np.float32)
        
        raw_predictions = self.booster_.predict(X)
        
        if self.n_classes_ == 2:
            return raw_predictions
        else:
            # For multi-class, return raw predictions
            return raw_predictions
    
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
            "class_weight": self.class_weight,
        }
    
    def set_params(self, **params: Any) -> 'XGBClassifier':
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
            raise ValueError("Classifier has not been fitted")
        
        save_model(self.booster_, filepath)
    
    def load_model(self, filepath: str) -> None:
        """Load model from file.
        
        Args:
            filepath: Input file path
        """
        self.booster_ = load_model(filepath)
        
        # TODO: Restore other fitted attributes from model
        # This would require storing them in the serialization format
    
    def get_booster(self) -> Booster:
        """Get the underlying booster.
        
        Returns:
            Booster instance
        """
        if self.booster_ is None:
            raise ValueError("Classifier has not been fitted")
        
        return self.booster_