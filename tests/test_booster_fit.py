"""Tests for booster fitting and training."""

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression

from xgb_scratch.core.booster import Booster


class TestBoosterRegression:
    """Test booster for regression tasks."""
    
    def test_simple_regression_fit(self):
        """Test simple regression fitting."""
        # Create simple regression dataset
        X, y = make_regression(n_samples=100, n_features=5, noise=0.1, random_state=42)
        
        booster = Booster(
            objective="reg:squarederror",
            n_estimators=10,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        )
        
        booster.fit(X, y, verbose=False)
        
        # Check that booster was fitted
        assert len(booster.trees) == 10
        assert booster.objective is not None
        
        # Make predictions
        predictions = booster.predict(X)
        assert len(predictions) == len(y)
        assert all(np.isfinite(pred) for pred in predictions)
        
        # Check that predictions are reasonable (MSE should be low)
        mse = np.mean((y - predictions) ** 2)
        assert mse < 100  # Should be much better than random
    
    def test_regression_with_validation(self):
        """Test regression with validation set."""
        X, y = make_regression(n_samples=100, n_features=5, noise=0.1, random_state=42)
        
        # Split into train/validation
        split_idx = 80
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        booster = Booster(
            objective="reg:squarederror",
            n_estimators=20,
            learning_rate=0.1,
            max_depth=3,
            eval_metric="rmse",
            random_state=42
        )
        
        booster.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        # Check evaluation results
        assert "eval_0" in booster.evals_result
        assert "rmse" in booster.evals_result["eval_0"]
        assert len(booster.evals_result["eval_0"]["rmse"]) == 20
    
    def test_regression_early_stopping(self):
        """Test regression with early stopping."""
        X, y = make_regression(n_samples=100, n_features=5, noise=0.1, random_state=42)
        
        # Split into train/validation
        split_idx = 80
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        booster = Booster(
            objective="reg:squarederror",
            n_estimators=100,  # Large number
            learning_rate=0.1,
            max_depth=3,
            early_stopping_rounds=5,
            eval_metric="rmse",
            random_state=42
        )
        
        booster.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        # Should stop early
        assert len(booster.trees) < 100
        assert booster.best_iteration < 100


class TestBoosterBinaryClassification:
    """Test booster for binary classification."""
    
    def test_simple_binary_fit(self):
        """Test simple binary classification fitting."""
        X, y = make_classification(n_samples=100, n_features=5, n_classes=2, 
                                 n_redundant=0, random_state=42)
        
        booster = Booster(
            objective="binary:logistic",
            n_estimators=10,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        )
        
        booster.fit(X, y, verbose=False)
        
        # Check that booster was fitted
        assert len(booster.trees) == 10
        assert booster.objective is not None
        
        # Make predictions
        predictions = booster.predict(X)
        probabilities = booster.predict_proba(X)
        
        assert len(predictions) == len(y)
        assert probabilities.shape == (len(y), 2)
        assert all(np.isfinite(pred) for pred in predictions)
        assert np.all((probabilities >= 0) & (probabilities <= 1))
        assert np.allclose(np.sum(probabilities, axis=1), 1.0)
    
    def test_binary_with_validation(self):
        """Test binary classification with validation."""
        X, y = make_classification(n_samples=100, n_features=5, n_classes=2,
                                 n_redundant=0, random_state=42)
        
        # Split into train/validation
        split_idx = 80
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        booster = Booster(
            objective="binary:logistic",
            n_estimators=15,
            learning_rate=0.1,
            max_depth=3,
            eval_metric="logloss",
            random_state=42
        )
        
        booster.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        # Check evaluation results
        assert "eval_0" in booster.evals_result
        assert "logloss" in booster.evals_result["eval_0"]
        assert len(booster.evals_result["eval_0"]["logloss"]) == 15


class TestBoosterMultiClass:
    """Test booster for multi-class classification."""
    
    def test_simple_multiclass_fit(self):
        """Test simple multi-class classification fitting."""
        X, y = make_classification(n_samples=150, n_features=5, n_classes=3,
                                 n_redundant=0, n_clusters_per_class=1, random_state=42)
        
        booster = Booster(
            objective="multi:softprob",
            n_estimators=10,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        )
        
        booster.fit(X, y, verbose=False)
        
        # Check that booster was fitted
        assert len(booster.trees) == 10
        assert booster.num_classes == 3
        
        # Make predictions
        predictions = booster.predict(X)
        probabilities = booster.predict_proba(X)
        
        assert predictions.shape == (len(y), 3)  # Raw predictions for each class
        assert probabilities.shape == (len(y), 3)
        assert np.all((probabilities >= 0) & (probabilities <= 1))
        assert np.allclose(np.sum(probabilities, axis=1), 1.0)


class TestBoosterParameters:
    """Test booster parameter handling."""
    
    def test_regularization_parameters(self):
        """Test regularization parameters."""
        X, y = make_regression(n_samples=50, n_features=3, noise=0.1, random_state=42)
        
        # Test with high regularization
        booster_reg = Booster(
            objective="reg:squarederror",
            n_estimators=5,
            learning_rate=0.1,
            max_depth=3,
            reg_lambda=10.0,
            reg_alpha=1.0,
            gamma=1.0,
            random_state=42
        )
        
        booster_reg.fit(X, y, verbose=False)
        predictions_reg = booster_reg.predict(X)
        
        # Test without regularization
        booster_no_reg = Booster(
            objective="reg:squarederror",
            n_estimators=5,
            learning_rate=0.1,
            max_depth=3,
            reg_lambda=0.0,
            reg_alpha=0.0,
            gamma=0.0,
            random_state=42
        )
        
        booster_no_reg.fit(X, y, verbose=False)
        predictions_no_reg = booster_no_reg.predict(X)
        
        # Regularized model should have different predictions
        assert not np.allclose(predictions_reg, predictions_no_reg)
    
    def test_subsampling_parameters(self):
        """Test subsampling parameters."""
        X, y = make_regression(n_samples=100, n_features=5, noise=0.1, random_state=42)
        
        booster = Booster(
            objective="reg:squarederror",
            n_estimators=5,
            learning_rate=0.1,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        
        booster.fit(X, y, verbose=False)
        
        # Should still produce valid predictions
        predictions = booster.predict(X)
        assert len(predictions) == len(y)
        assert all(np.isfinite(pred) for pred in predictions)
    
    def test_learning_rate_effect(self):
        """Test learning rate effect."""
        X, y = make_regression(n_samples=50, n_features=3, noise=0.1, random_state=42)
        
        # High learning rate
        booster_high_lr = Booster(
            objective="reg:squarederror",
            n_estimators=5,
            learning_rate=1.0,
            max_depth=3,
            random_state=42
        )
        
        booster_high_lr.fit(X, y, verbose=False)
        predictions_high = booster_high_lr.predict(X)
        
        # Low learning rate
        booster_low_lr = Booster(
            objective="reg:squarederror",
            n_estimators=5,
            learning_rate=0.01,
            max_depth=3,
            random_state=42
        )
        
        booster_low_lr.fit(X, y, verbose=False)
        predictions_low = booster_low_lr.predict(X)
        
        # Different learning rates should produce different results
        assert not np.allclose(predictions_high, predictions_low)


class TestBoosterSerialization:
    """Test booster serialization."""
    
    def test_booster_to_dict(self):
        """Test booster serialization to dictionary."""
        X, y = make_regression(n_samples=50, n_features=3, noise=0.1, random_state=42)
        
        booster = Booster(
            objective="reg:squarederror",
            n_estimators=3,
            learning_rate=0.1,
            max_depth=2,
            random_state=42
        )
        
        booster.fit(X, y, verbose=False)
        
        booster_dict = booster.to_dict()
        
        # Check that all important attributes are serialized
        assert "objective" in booster_dict
        assert "n_estimators" in booster_dict
        assert "learning_rate" in booster_dict
        assert "trees" in booster_dict
        assert "base_score" in booster_dict
        
        assert booster_dict["objective"] == "reg:squarederror"
        assert booster_dict["n_estimators"] == 3
        assert len(booster_dict["trees"]) == 3


if __name__ == "__main__":
    pytest.main([__file__])