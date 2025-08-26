"""Tests for objective functions."""

import numpy as np
import pytest
from hypothesis import given, strategies as st

from xgb_scratch.core.objectives import (
    SquaredErrorObjective, LogisticObjective, SoftmaxObjective, get_objective
)


class TestSquaredErrorObjective:
    """Test squared error objective."""
    
    def test_gradient_hessian_simple(self):
        """Test gradient and hessian computation."""
        obj = SquaredErrorObjective()
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.5, 1.8, 3.2])
        
        grad, hess = obj.gradient_hessian(y_true, y_pred)
        
        expected_grad = y_pred - y_true  # [0.5, -0.2, 0.2]
        expected_hess = np.ones_like(y_true)
        
        np.testing.assert_array_almost_equal(grad, expected_grad)
        np.testing.assert_array_almost_equal(hess, expected_hess)
    
    def test_loss_computation(self):
        """Test loss computation."""
        obj = SquaredErrorObjective()
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.5, 1.8, 3.2])
        
        loss = obj.loss(y_true, y_pred)
        expected_loss = np.mean((y_true - y_pred) ** 2)
        
        assert abs(loss - expected_loss) < 1e-10
    
    @given(
        y_true=st.lists(st.floats(-10, 10), min_size=1, max_size=100),
        y_pred=st.lists(st.floats(-10, 10), min_size=1, max_size=100)
    )
    def test_gradient_hessian_properties(self, y_true, y_pred):
        """Test gradient and hessian properties with hypothesis."""
        if len(y_true) != len(y_pred):
            y_pred = y_pred[:len(y_true)]
        
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        obj = SquaredErrorObjective()
        grad, hess = obj.gradient_hessian(y_true, y_pred)
        
        # Gradient should have same shape as input
        assert grad.shape == y_true.shape
        assert hess.shape == y_true.shape
        
        # Hessian should be all ones
        np.testing.assert_array_equal(hess, np.ones_like(y_true))


class TestLogisticObjective:
    """Test logistic objective."""
    
    def test_gradient_hessian_simple(self):
        """Test gradient and hessian computation."""
        obj = LogisticObjective()
        y_true = np.array([0.0, 1.0, 1.0])
        y_pred = np.array([0.0, 1.0, -1.0])
        
        grad, hess = obj.gradient_hessian(y_true, y_pred)
        
        # Check shapes
        assert grad.shape == y_true.shape
        assert hess.shape == y_true.shape
        
        # Check that hessian is positive
        assert np.all(hess > 0)
    
    def test_sigmoid_stability(self):
        """Test numerical stability of sigmoid."""
        obj = LogisticObjective()
        
        # Test extreme values
        y_true = np.array([0.0, 1.0])
        y_pred_extreme = np.array([1000.0, -1000.0])
        
        grad, hess = obj.gradient_hessian(y_true, y_pred_extreme)
        
        # Should not contain NaN or inf
        assert np.all(np.isfinite(grad))
        assert np.all(np.isfinite(hess))
        assert np.all(hess > 0)
    
    def test_loss_computation(self):
        """Test loss computation."""
        obj = LogisticObjective()
        y_true = np.array([0.0, 1.0, 1.0, 0.0])
        y_pred = np.array([0.0, 1.0, -1.0, 2.0])
        
        loss = obj.loss(y_true, y_pred)
        
        # Loss should be positive
        assert loss >= 0
        assert np.isfinite(loss)
    
    def test_gradient_finite_difference(self):
        """Test gradient against finite difference approximation."""
        obj = LogisticObjective()
        y_true = np.array([0.0, 1.0])
        y_pred = np.array([0.5, -0.3])
        
        # Compute analytical gradient
        grad, _ = obj.gradient_hessian(y_true, y_pred)
        
        # Compute finite difference gradient
        eps = 1e-6
        grad_fd = np.zeros_like(grad)
        
        for i in range(len(y_pred)):
            y_pred_plus = y_pred.copy()
            y_pred_minus = y_pred.copy()
            y_pred_plus[i] += eps
            y_pred_minus[i] -= eps
            
            loss_plus = obj.loss(y_true, y_pred_plus)
            loss_minus = obj.loss(y_true, y_pred_minus)
            
            grad_fd[i] = (loss_plus - loss_minus) / (2 * eps)
        
        # Check agreement (within tolerance due to finite difference approximation)
        np.testing.assert_array_almost_equal(grad, grad_fd, decimal=4)


class TestSoftmaxObjective:
    """Test softmax objective."""
    
    def test_gradient_hessian_simple(self):
        """Test gradient and hessian computation."""
        obj = SoftmaxObjective(num_classes=3)
        
        # One-hot encoded labels
        y_true = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        y_pred = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        
        grad, hess = obj.gradient_hessian(y_true, y_pred)
        
        # Check shapes
        assert grad.shape == y_true.shape
        assert hess.shape == y_true.shape
        
        # Check that hessian is positive
        assert np.all(hess > 0)
    
    def test_softmax_stability(self):
        """Test numerical stability of softmax."""
        obj = SoftmaxObjective(num_classes=3)
        
        # Test extreme values
        y_true = np.array([[1, 0, 0]])
        y_pred_extreme = np.array([[1000.0, 0.0, -1000.0]])
        
        grad, hess = obj.gradient_hessian(y_true, y_pred_extreme)
        
        # Should not contain NaN or inf
        assert np.all(np.isfinite(grad))
        assert np.all(np.isfinite(hess))
        assert np.all(hess > 0)
    
    def test_loss_computation(self):
        """Test loss computation."""
        obj = SoftmaxObjective(num_classes=3)
        
        y_true = np.array([[1, 0, 0], [0, 1, 0]])
        y_pred = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        
        loss = obj.loss(y_true, y_pred)
        
        # Loss should be positive
        assert loss >= 0
        assert np.isfinite(loss)


class TestObjectiveFactory:
    """Test objective factory function."""
    
    def test_get_objective_regression(self):
        """Test getting regression objective."""
        obj = get_objective("reg:squarederror")
        assert isinstance(obj, SquaredErrorObjective)
    
    def test_get_objective_binary(self):
        """Test getting binary classification objective."""
        obj = get_objective("binary:logistic")
        assert isinstance(obj, LogisticObjective)
    
    def test_get_objective_multiclass(self):
        """Test getting multi-class objective."""
        obj = get_objective("multi:softprob", num_classes=5)
        assert isinstance(obj, SoftmaxObjective)
        assert obj.num_classes == 5
    
    def test_get_objective_invalid(self):
        """Test getting invalid objective."""
        with pytest.raises(ValueError, match="Unknown objective"):
            get_objective("invalid:objective")


if __name__ == "__main__":
    pytest.main([__file__])