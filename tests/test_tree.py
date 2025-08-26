"""Tests for tree structures and operations."""

import numpy as np
import pytest
from hypothesis import given, strategies as st

from xgb_scratch.core.tree import Tree, Node, Split


class TestSplit:
    """Test split structure."""
    
    def test_split_creation(self):
        """Test split creation."""
        split = Split(
            feature_idx=0,
            threshold=1.5,
            gain=0.1,
            missing_direction=0
        )
        
        assert split.feature_idx == 0
        assert split.threshold == 1.5
        assert split.gain == 0.1
        assert split.missing_direction == 0
    
    def test_split_validation(self):
        """Test split validation."""
        # Invalid feature index
        with pytest.raises(ValueError):
            Split(feature_idx=-1, threshold=1.5, gain=0.1, missing_direction=0)
        
        # Invalid missing direction
        with pytest.raises(ValueError):
            Split(feature_idx=0, threshold=1.5, gain=0.1, missing_direction=2)


class TestNode:
    """Test tree node operations."""
    
    def test_leaf_node_creation(self):
        """Test leaf node creation."""
        gradients = np.array([0.1, 0.2, 0.3])
        hessians = np.array([1.0, 1.0, 1.0])
        sample_indices = np.array([0, 1, 2])
        
        node = Node(
            node_id=0,
            depth=0,
            sample_indices=sample_indices,
            gradients=gradients,
            hessians=hessians,
            leaf_value=0.5
        )
        
        assert node.is_leaf()
        assert node.leaf_value == 0.5
        assert len(node.sample_indices) == 3
    
    def test_internal_node_creation(self):
        """Test internal node creation."""
        gradients = np.array([0.1, 0.2])
        hessians = np.array([1.0, 1.0])
        sample_indices = np.array([0, 1])
        
        split = Split(feature_idx=0, threshold=1.5, gain=0.1, missing_direction=0)
        
        node = Node(
            node_id=0,
            depth=0,
            sample_indices=sample_indices,
            gradients=gradients,
            hessians=hessians,
            split=split
        )
        
        assert not node.is_leaf()
        assert node.split == split
    
    def test_leaf_weight_computation(self):
        """Test leaf weight computation."""
        gradients = np.array([0.1, 0.2, 0.3])
        hessians = np.array([1.0, 1.0, 1.0])
        sample_indices = np.array([0, 1, 2])
        
        node = Node(
            node_id=0,
            depth=0,
            sample_indices=sample_indices,
            gradients=gradients,
            hessians=hessians
        )
        
        # Test without regularization
        weight = node.get_leaf_weight(reg_lambda=0.0, reg_alpha=0.0)
        expected_weight = -np.sum(gradients) / np.sum(hessians)
        assert abs(weight - expected_weight) < 1e-10
        
        # Test with L2 regularization
        weight_l2 = node.get_leaf_weight(reg_lambda=1.0, reg_alpha=0.0)
        expected_weight_l2 = -np.sum(gradients) / (np.sum(hessians) + 1.0)
        assert abs(weight_l2 - expected_weight_l2) < 1e-10
    
    def test_leaf_weight_l1_regularization(self):
        """Test leaf weight computation with L1 regularization."""
        # Test case where L1 regularization zeros out the weight
        gradients = np.array([0.1])  # Small gradient
        hessians = np.array([1.0])
        sample_indices = np.array([0])
        
        node = Node(
            node_id=0,
            depth=0,
            sample_indices=sample_indices,
            gradients=gradients,
            hessians=hessians
        )
        
        # L1 regularization larger than gradient sum
        weight = node.get_leaf_weight(reg_lambda=0.0, reg_alpha=0.2)
        assert weight == 0.0
        
        # L1 regularization smaller than gradient sum
        gradients_large = np.array([1.0])
        node.gradients = gradients_large
        weight = node.get_leaf_weight(reg_lambda=0.0, reg_alpha=0.2)
        expected_weight = -(1.0 - 0.2) / 1.0
        assert abs(weight - expected_weight) < 1e-10
    
    def test_split_gain_computation(self):
        """Test split gain computation."""
        gradients = np.array([0.1, 0.2, 0.3, 0.4])
        hessians = np.array([1.0, 1.0, 1.0, 1.0])
        sample_indices = np.array([0, 1, 2, 3])
        
        node = Node(
            node_id=0,
            depth=0,
            sample_indices=sample_indices,
            gradients=gradients,
            hessians=hessians
        )
        
        # Split: left=[0,1], right=[2,3]
        left_gradients = gradients[:2]
        left_hessians = hessians[:2]
        right_gradients = gradients[2:]
        right_hessians = hessians[2:]
        
        gain = node.get_split_gain(
            left_gradients, left_hessians, right_gradients, right_hessians,
            reg_lambda=1.0, gamma=0.0
        )
        
        # Gain should be positive for a good split
        assert isinstance(gain, float)
    
    def test_node_serialization(self):
        """Test node serialization to dictionary."""
        gradients = np.array([0.1, 0.2])
        hessians = np.array([1.0, 1.0])
        sample_indices = np.array([0, 1])
        
        # Test leaf node
        leaf_node = Node(
            node_id=0,
            depth=0,
            sample_indices=sample_indices,
            gradients=gradients,
            hessians=hessians,
            leaf_value=0.5
        )
        
        leaf_dict = leaf_node.to_dict()
        assert "leaf_value" in leaf_dict
        assert leaf_dict["leaf_value"] == 0.5
        assert "split" not in leaf_dict
        
        # Test internal node
        split = Split(feature_idx=0, threshold=1.5, gain=0.1, missing_direction=0)
        internal_node = Node(
            node_id=1,
            depth=1,
            sample_indices=sample_indices,
            gradients=gradients,
            hessians=hessians,
            split=split
        )
        
        internal_dict = internal_node.to_dict()
        assert "split" in internal_dict
        assert "leaf_value" not in internal_dict
        assert internal_dict["split"]["feature_idx"] == 0


class TestTree:
    """Test tree operations."""
    
    def test_tree_creation(self):
        """Test tree creation."""
        tree = Tree(
            max_depth=3,
            min_child_weight=1.0,
            reg_lambda=1.0,
            reg_alpha=0.0,
            gamma=0.0
        )
        
        assert tree.max_depth == 3
        assert tree.min_child_weight == 1.0
        assert tree.reg_lambda == 1.0
        assert tree.reg_alpha == 0.0
        assert tree.gamma == 0.0
        assert tree.root is None
    
    def test_simple_tree_fitting(self):
        """Test simple tree fitting."""
        tree = Tree(max_depth=2, min_child_weight=1.0)
        
        # Simple dataset
        X = np.array([[1.0], [2.0], [3.0], [4.0]])
        gradients = np.array([0.1, 0.2, -0.1, -0.2])
        hessians = np.array([1.0, 1.0, 1.0, 1.0])
        
        tree.fit(X, gradients, hessians)
        
        assert tree.root is not None
        assert tree.root.depth == 0
    
    def test_tree_prediction(self):
        """Test tree prediction."""
        tree = Tree(max_depth=1, min_child_weight=1.0)
        
        # Simple dataset that should create a split
        X = np.array([[1.0], [2.0], [3.0], [4.0]])
        gradients = np.array([1.0, 1.0, -1.0, -1.0])  # Clear split at 2.5
        hessians = np.array([1.0, 1.0, 1.0, 1.0])
        
        tree.fit(X, gradients, hessians)
        
        # Make predictions
        predictions = tree.predict(X)
        
        assert len(predictions) == len(X)
        assert all(isinstance(pred, (int, float)) for pred in predictions)
    
    def test_tree_with_missing_values(self):
        """Test tree handling of missing values."""
        tree = Tree(max_depth=2, min_child_weight=1.0)
        
        # Dataset with missing values
        X = np.array([[1.0], [np.nan], [3.0], [4.0]])
        gradients = np.array([0.1, 0.2, -0.1, -0.2])
        hessians = np.array([1.0, 1.0, 1.0, 1.0])
        
        tree.fit(X, gradients, hessians)
        
        # Predict with missing values
        X_test = np.array([[1.5], [np.nan], [3.5]])
        predictions = tree.predict(X_test)
        
        assert len(predictions) == len(X_test)
        assert all(np.isfinite(pred) for pred in predictions)
    
    def test_feature_importance(self):
        """Test feature importance computation."""
        tree = Tree(max_depth=2, min_child_weight=1.0)
        
        # Multi-feature dataset
        X = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 1.0], [4.0, 2.0]])
        gradients = np.array([0.1, 0.2, -0.1, -0.2])
        hessians = np.array([1.0, 1.0, 1.0, 1.0])
        
        tree.fit(X, gradients, hessians)
        
        # Get feature importance
        importance = tree.get_feature_importance("gain")
        
        assert isinstance(importance, dict)
        # Should have importance scores for features that were used
        for feature_idx, score in importance.items():
            assert isinstance(feature_idx, int)
            assert isinstance(score, (int, float))
            assert score >= 0
    
    def test_tree_serialization(self):
        """Test tree serialization."""
        tree = Tree(max_depth=1, min_child_weight=1.0, reg_lambda=1.0)
        
        X = np.array([[1.0], [2.0]])
        gradients = np.array([0.1, -0.1])
        hessians = np.array([1.0, 1.0])
        
        tree.fit(X, gradients, hessians)
        
        tree_dict = tree.to_dict()
        
        assert "max_depth" in tree_dict
        assert "reg_lambda" in tree_dict
        assert "root" in tree_dict
        assert tree_dict["max_depth"] == 1
        assert tree_dict["reg_lambda"] == 1.0


if __name__ == "__main__":
    pytest.main([__file__])