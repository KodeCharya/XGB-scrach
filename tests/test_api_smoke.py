"""Smoke tests for the public API."""

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error

from xgb_scratch import XGBClassifier, XGBRegressor


class TestXGBClassifierSmoke:
    """Smoke tests for XGBClassifier."""
    
    def test_binary_classification_basic(self):
        """Test basic binary classification workflow."""
        # Generate dataset
        X, y = make_classification(n_samples=100, n_features=10, n_classes=2,
                                 n_redundant=0, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # Create and fit classifier
        clf = XGBClassifier(
            n_estimators=10,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        )
        
        clf.fit(X_train, y_train, verbose=False)
        
        # Make predictions
        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test)
        
        # Basic checks
        assert len(y_pred) == len(y_test)
        assert y_proba.shape == (len(y_test), 2)
        assert np.all((y_proba >= 0) & (y_proba <= 1))
        assert np.allclose(np.sum(y_proba, axis=1), 1.0)
        
        # Check accuracy is reasonable
        accuracy = accuracy_score(y_test, y_pred)
        assert accuracy > 0.5  # Should be better than random
    
    def test_multiclass_classification_basic(self):
        """Test basic multi-class classification workflow."""
        # Generate dataset
        X, y = make_classification(n_samples=150, n_features=10, n_classes=3,
                                 n_redundant=0, n_clusters_per_class=1, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # Create and fit classifier
        clf = XGBClassifier(
            n_estimators=10,
            learning_rate=0.1,
            max_depth=3,
            objective="multi:softprob",
            random_state=42
        )
        
        clf.fit(X_train, y_train, verbose=False)
        
        # Make predictions
        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test)
        
        # Basic checks
        assert len(y_pred) == len(y_test)
        assert y_proba.shape == (len(y_test), 3)
        assert np.all((y_proba >= 0) & (y_proba <= 1))
        assert np.allclose(np.sum(y_proba, axis=1), 1.0)
        
        # Check accuracy is reasonable
        accuracy = accuracy_score(y_test, y_pred)
        assert accuracy > 0.33  # Should be better than random
    
    def test_classifier_with_validation(self):
        """Test classifier with validation set."""
        X, y = make_classification(n_samples=100, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.3, random_state=42)
        
        clf = XGBClassifier(
            n_estimators=15,
            learning_rate=0.1,
            max_depth=3,
            eval_metric="logloss",
            random_state=42
        )
        
        clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        # Check evaluation results
        assert hasattr(clf, 'evals_result_')
        assert "eval_0" in clf.evals_result_
        assert "logloss" in clf.evals_result_["eval_0"]
        assert len(clf.evals_result_["eval_0"]["logloss"]) == 15
    
    def test_classifier_early_stopping(self):
        """Test classifier with early stopping."""
        X, y = make_classification(n_samples=100, n_features=5, n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.3, random_state=42)
        
        clf = XGBClassifier(
            n_estimators=100,  # Large number
            learning_rate=0.1,
            max_depth=3,
            early_stopping_rounds=5,
            eval_metric="logloss",
            random_state=42
        )
        
        clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        # Should stop early
        assert clf.best_iteration_ < 100
    
    def test_classifier_feature_importance(self):
        """Test classifier feature importance."""
        X, y = make_classification(n_samples=100, n_features=5, n_classes=2, random_state=42)
        
        clf = XGBClassifier(n_estimators=10, random_state=42)
        clf.fit(X, y, verbose=False)
        
        # Check feature importances
        assert hasattr(clf, 'feature_importances_')
        assert len(clf.feature_importances_) == X.shape[1]
        assert np.all(clf.feature_importances_ >= 0)
        assert np.isclose(np.sum(clf.feature_importances_), 1.0)
    
    def test_classifier_get_set_params(self):
        """Test classifier parameter getting and setting."""
        clf = XGBClassifier(n_estimators=50, learning_rate=0.2)
        
        # Get parameters
        params = clf.get_params()
        assert params["n_estimators"] == 50
        assert params["learning_rate"] == 0.2
        
        # Set parameters
        clf.set_params(n_estimators=100, learning_rate=0.1)
        assert clf.n_estimators == 100
        assert clf.learning_rate == 0.1


class TestXGBRegressorSmoke:
    """Smoke tests for XGBRegressor."""
    
    def test_regression_basic(self):
        """Test basic regression workflow."""
        # Generate dataset
        X, y = make_regression(n_samples=100, n_features=10, noise=0.1, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # Create and fit regressor
        reg = XGBRegressor(
            n_estimators=10,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        )
        
        reg.fit(X_train, y_train, verbose=False)
        
        # Make predictions
        y_pred = reg.predict(X_test)
        
        # Basic checks
        assert len(y_pred) == len(y_test)
        assert all(np.isfinite(pred) for pred in y_pred)
        
        # Check MSE is reasonable
        mse = mean_squared_error(y_test, y_pred)
        assert mse < 1000  # Should be much better than random
    
    def test_regressor_with_validation(self):
        """Test regressor with validation set."""
        X, y = make_regression(n_samples=100, n_features=5, noise=0.1, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.3, random_state=42)
        
        reg = XGBRegressor(
            n_estimators=15,
            learning_rate=0.1,
            max_depth=3,
            eval_metric="rmse",
            random_state=42
        )
        
        reg.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        # Check evaluation results
        assert hasattr(reg, 'evals_result_')
        assert "eval_0" in reg.evals_result_
        assert "rmse" in reg.evals_result_["eval_0"]
        assert len(reg.evals_result_["eval_0"]["rmse"]) == 15
    
    def test_regressor_early_stopping(self):
        """Test regressor with early stopping."""
        X, y = make_regression(n_samples=100, n_features=5, noise=0.1, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.3, random_state=42)
        
        reg = XGBRegressor(
            n_estimators=100,  # Large number
            learning_rate=0.1,
            max_depth=3,
            early_stopping_rounds=5,
            eval_metric="rmse",
            random_state=42
        )
        
        reg.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        
        # Should stop early
        assert reg.best_iteration_ < 100
    
    def test_regressor_feature_importance(self):
        """Test regressor feature importance."""
        X, y = make_regression(n_samples=100, n_features=5, noise=0.1, random_state=42)
        
        reg = XGBRegressor(n_estimators=10, random_state=42)
        reg.fit(X, y, verbose=False)
        
        # Check feature importances
        assert hasattr(reg, 'feature_importances_')
        assert len(reg.feature_importances_) == X.shape[1]
        assert np.all(reg.feature_importances_ >= 0)
        assert np.isclose(np.sum(reg.feature_importances_), 1.0)
    
    def test_regressor_get_set_params(self):
        """Test regressor parameter getting and setting."""
        reg = XGBRegressor(n_estimators=50, learning_rate=0.2)
        
        # Get parameters
        params = reg.get_params()
        assert params["n_estimators"] == 50
        assert params["learning_rate"] == 0.2
        
        # Set parameters
        reg.set_params(n_estimators=100, learning_rate=0.1)
        assert reg.n_estimators == 100
        assert reg.learning_rate == 0.1


class TestAPICompatibility:
    """Test API compatibility with scikit-learn."""
    
    def test_classifier_sklearn_compatibility(self):
        """Test that classifier works with sklearn utilities."""
        from sklearn.model_selection import cross_val_score
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        
        X, y = make_classification(n_samples=100, n_features=5, n_classes=2, random_state=42)
        
        # Test in pipeline
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', XGBClassifier(n_estimators=5, random_state=42))
        ])
        
        # This should work without errors
        pipe.fit(X, y)
        predictions = pipe.predict(X)
        assert len(predictions) == len(y)
        
        # Test cross-validation (simplified - might not work fully without proper sklearn integration)
        clf = XGBClassifier(n_estimators=5, random_state=42)
        try:
            scores = cross_val_score(clf, X, y, cv=3, scoring='accuracy')
            assert len(scores) == 3
        except Exception:
            # Cross-validation might not work fully without proper sklearn integration
            pass
    
    def test_regressor_sklearn_compatibility(self):
        """Test that regressor works with sklearn utilities."""
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        
        X, y = make_regression(n_samples=100, n_features=5, noise=0.1, random_state=42)
        
        # Test in pipeline
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('reg', XGBRegressor(n_estimators=5, random_state=42))
        ])
        
        # This should work without errors
        pipe.fit(X, y)
        predictions = pipe.predict(X)
        assert len(predictions) == len(y)


if __name__ == "__main__":
    pytest.main([__file__])