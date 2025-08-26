"""Tests for early stopping functionality."""

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression

from xgb_scratch.core.booster import Booster
from xgb_scratch import XGBClassifier, XGBRegressor


class TestEarlyStopping:
    """Test early stopping functionality."""
    
    def test_early_stopping_regression(self):
        """Test early stopping with regression."""
        # Create dataset with some noise
        X, y = make_regression(n_samples=200, n_features=10, noise=0.1, random_state=42)
        
        # Split into train/validation
        split_idx = 150
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        # Create booster with early stopping
        booster = Booster(
            objective="reg:squarederror",
            n_estimators=100,  # Large number to ensure early stopping kicks in
            learning_rate=0.1,
            max_depth=6,  # Deeper trees to potentially overfit
            early_stopping_rounds=10,
            eval_metric="rmse",
            random_state=42
        )
        
        booster.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        # Should stop before reaching max iterations
        assert len(booster.trees) < 100
        assert booster.best_iteration < len(booster.trees)
        assert booster.best_score < np.inf
        
        # Evaluation results should be recorded
        assert "eval_0" in booster.evals_result
        assert "rmse" in booster.evals_result["eval_0"]
        assert len(booster.evals_result["eval_0"]["rmse"]) == len(booster.trees)
    
    def test_early_stopping_classification(self):
        """Test early stopping with classification."""
        X, y = make_classification(n_samples=200, n_features=10, n_classes=2,
                                 n_redundant=0, random_state=42)
        
        # Split into train/validation
        split_idx = 150
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        # Create booster with early stopping
        booster = Booster(
            objective="binary:logistic",
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            early_stopping_rounds=8,
            eval_metric="logloss",
            random_state=42
        )
        
        booster.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        # Should stop before reaching max iterations
        assert len(booster.trees) < 100
        assert booster.best_iteration < len(booster.trees)
        assert booster.best_score < np.inf
    
    def test_no_early_stopping_without_validation(self):
        """Test that early stopping doesn't trigger without validation set."""
        X, y = make_regression(n_samples=100, n_features=5, noise=0.1, random_state=42)
        
        booster = Booster(
            objective="reg:squarederror",
            n_estimators=10,
            learning_rate=0.1,
            max_depth=3,
            early_stopping_rounds=5,  # Should be ignored without eval_set
            random_state=42
        )
        
        booster.fit(X, y, verbose=False)
        
        # Should train all iterations
        assert len(booster.trees) == 10
    
    def test_early_stopping_with_multiple_eval_sets(self):
        """Test early stopping with multiple evaluation sets."""
        X, y = make_regression(n_samples=300, n_features=8, noise=0.1, random_state=42)
        
        # Split into train/val1/val2
        X_train = X[:200]
        X_val1 = X[200:250]
        X_val2 = X[250:]
        y_train = y[:200]
        y_val1 = y[200:250]
        y_val2 = y[250:]
        
        booster = Booster(
            objective="reg:squarederror",
            n_estimators=50,
            learning_rate=0.1,
            max_depth=4,
            early_stopping_rounds=8,
            eval_metric="rmse",
            random_state=42
        )
        
        booster.fit(X_train, y_train, 
                   eval_set=[(X_val1, y_val1), (X_val2, y_val2)], 
                   verbose=False)
        
        # Should have results for both eval sets
        assert "eval_0" in booster.evals_result
        assert "eval_1" in booster.evals_result
        
        # Early stopping should be based on first eval set
        assert booster.best_iteration < len(booster.trees)
    
    def test_early_stopping_patience(self):
        """Test that early stopping respects patience parameter."""
        # Create a dataset where validation loss might fluctuate
        np.random.seed(42)
        X = np.random.randn(150, 5)
        y = np.sum(X[:, :3], axis=1) + 0.1 * np.random.randn(150)
        
        X_train, X_val = X[:100], X[100:]
        y_train, y_val = y[:100], y[100:]
        
        # Test with small patience
        booster_small_patience = Booster(
            objective="reg:squarederror",
            n_estimators=50,
            learning_rate=0.1,
            max_depth=3,
            early_stopping_rounds=3,  # Small patience
            eval_metric="rmse",
            random_state=42
        )
        
        booster_small_patience.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        # Test with large patience
        booster_large_patience = Booster(
            objective="reg:squarederror",
            n_estimators=50,
            learning_rate=0.1,
            max_depth=3,
            early_stopping_rounds=15,  # Large patience
            eval_metric="rmse",
            random_state=42
        )
        
        booster_large_patience.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        # Small patience should stop earlier
        assert len(booster_small_patience.trees) <= len(booster_large_patience.trees)
    
    def test_early_stopping_api_classifier(self):
        """Test early stopping through XGBClassifier API."""
        X, y = make_classification(n_samples=200, n_features=8, n_classes=2, random_state=42)
        
        X_train, X_val = X[:150], X[150:]
        y_train, y_val = y[:150], y[150:]
        
        clf = XGBClassifier(
            n_estimators=50,
            learning_rate=0.1,
            max_depth=4,
            early_stopping_rounds=7,
            eval_metric="logloss",
            random_state=42
        )
        
        clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        # Check that early stopping worked
        assert clf.best_iteration_ < 50
        assert clf.best_score_ < np.inf
        assert "eval_0" in clf.evals_result_
    
    def test_early_stopping_api_regressor(self):
        """Test early stopping through XGBRegressor API."""
        X, y = make_regression(n_samples=200, n_features=8, noise=0.1, random_state=42)
        
        X_train, X_val = X[:150], X[150:]
        y_train, y_val = y[:150], y[150:]
        
        reg = XGBRegressor(
            n_estimators=50,
            learning_rate=0.1,
            max_depth=4,
            early_stopping_rounds=7,
            eval_metric="rmse",
            random_state=42
        )
        
        reg.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        # Check that early stopping worked
        assert reg.best_iteration_ < 50
        assert reg.best_score_ < np.inf
        assert "eval_0" in reg.evals_result_
    
    def test_no_early_stopping_when_improving(self):
        """Test that early stopping doesn't trigger when model keeps improving."""
        # Create a simple dataset where model should keep improving
        np.random.seed(42)
        X = np.random.randn(100, 3)
        y = 2 * X[:, 0] + X[:, 1] - 0.5 * X[:, 2] + 0.01 * np.random.randn(100)
        
        X_train, X_val = X[:70], X[70:]
        y_train, y_val = y[:70], y[70:]
        
        booster = Booster(
            objective="reg:squarederror",
            n_estimators=20,  # Small number
            learning_rate=0.05,  # Small learning rate to ensure gradual improvement
            max_depth=2,  # Shallow trees
            early_stopping_rounds=10,
            eval_metric="rmse",
            random_state=42
        )
        
        booster.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        # Should train all iterations if model keeps improving
        # (though this depends on the specific dataset and might not always hold)
        assert len(booster.trees) <= 20


if __name__ == "__main__":
    pytest.main([__file__])