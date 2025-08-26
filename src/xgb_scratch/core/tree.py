"""Tree structures and operations for XGBoost."""

import numpy as np
from typing import Optional, Dict, Any, List, Union
from dataclasses import dataclass


@dataclass
class Split:
    """Represents a split condition in a tree node."""
    feature_idx: int
    threshold: float
    gain: float
    missing_direction: int  # 0 for left, 1 for right
    
    def __post_init__(self) -> None:
        """Validate split parameters."""
        if self.feature_idx < 0:
            raise ValueError("Feature index must be non-negative")
        if self.missing_direction not in [0, 1]:
            raise ValueError("Missing direction must be 0 (left) or 1 (right)")


@dataclass
class Node:
    """Tree node with split or leaf information."""
    node_id: int
    depth: int
    sample_indices: np.ndarray
    gradients: np.ndarray
    hessians: np.ndarray
    
    # Split information (None for leaf nodes)
    split: Optional[Split] = None
    
    # Child nodes (None for leaf nodes)
    left_child: Optional['Node'] = None
    right_child: Optional['Node'] = None
    
    # Leaf value (None for internal nodes)
    leaf_value: Optional[float] = None
    
    def is_leaf(self) -> bool:
        """Check if this is a leaf node."""
        return self.split is None
    
    def get_leaf_weight(self, reg_lambda: float, reg_alpha: float) -> float:
        """Compute optimal leaf weight with regularization.
        
        Args:
            reg_lambda: L2 regularization parameter
            reg_alpha: L1 regularization parameter
            
        Returns:
            Optimal leaf weight
        """
        G = np.sum(self.gradients)
        H = np.sum(self.hessians)
        
        # Apply L1 regularization (soft thresholding)
        if reg_alpha > 0:
            if G > reg_alpha:
                G_reg = G - reg_alpha
            elif G < -reg_alpha:
                G_reg = G + reg_alpha
            else:
                G_reg = 0.0
        else:
            G_reg = G
        
        # Compute weight with L2 regularization
        weight = -G_reg / (H + reg_lambda)
        return weight
    
    def get_split_gain(self, left_gradients: np.ndarray, left_hessians: np.ndarray,
                      right_gradients: np.ndarray, right_hessians: np.ndarray,
                      reg_lambda: float, gamma: float) -> float:
        """Compute gain from a potential split.
        
        Args:
            left_gradients: Gradients for left child
            left_hessians: Hessians for left child
            right_gradients: Gradients for right child
            right_hessians: Hessians for right child
            reg_lambda: L2 regularization parameter
            gamma: Minimum split gain threshold
            
        Returns:
            Split gain
        """
        GL = np.sum(left_gradients)
        HL = np.sum(left_hessians)
        GR = np.sum(right_gradients)
        HR = np.sum(right_hessians)
        G = GL + GR
        H = HL + HR
        
        # Compute gain using the XGBoost formula
        gain = 0.5 * (
            (GL * GL) / (HL + reg_lambda) +
            (GR * GR) / (HR + reg_lambda) -
            (G * G) / (H + reg_lambda)
        ) - gamma
        
        return gain
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert node to dictionary for serialization."""
        result = {
            "node_id": self.node_id,
            "depth": self.depth,
            "sample_count": len(self.sample_indices),
        }
        
        if self.is_leaf():
            result["leaf_value"] = self.leaf_value
        else:
            result["split"] = {
                "feature_idx": self.split.feature_idx,
                "threshold": self.split.threshold,
                "gain": self.split.gain,
                "missing_direction": self.split.missing_direction,
            }
            if self.left_child:
                result["left_child"] = self.left_child.to_dict()
            if self.right_child:
                result["right_child"] = self.right_child.to_dict()
        
        return result


class Tree:
    """Decision tree for XGBoost."""
    
    def __init__(self, max_depth: int = 6, min_child_weight: float = 1.0,
                 reg_lambda: float = 1.0, reg_alpha: float = 0.0,
                 gamma: float = 0.0):
        """Initialize tree parameters.
        
        Args:
            max_depth: Maximum tree depth
            min_child_weight: Minimum sum of hessians in a child
            reg_lambda: L2 regularization parameter
            reg_alpha: L1 regularization parameter
            gamma: Minimum split gain threshold
        """
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.gamma = gamma
        self.root: Optional[Node] = None
        self._node_counter = 0
    
    def fit(self, X: np.ndarray, gradients: np.ndarray, hessians: np.ndarray,
            feature_indices: Optional[np.ndarray] = None) -> None:
        """Build the tree using gradients and hessians.
        
        Args:
            X: Feature matrix, shape (n_samples, n_features)
            gradients: Gradient values, shape (n_samples,)
            hessians: Hessian values, shape (n_samples,)
            feature_indices: Indices of features to consider for splitting
        """
        if feature_indices is None:
            feature_indices = np.arange(X.shape[1])
        
        sample_indices = np.arange(X.shape[0])
        self.root = self._build_tree(
            X, gradients, hessians, sample_indices, feature_indices, depth=0
        )
    
    def _build_tree(self, X: np.ndarray, gradients: np.ndarray, hessians: np.ndarray,
                   sample_indices: np.ndarray, feature_indices: np.ndarray,
                   depth: int) -> Node:
        """Recursively build tree nodes.
        
        Args:
            X: Feature matrix
            gradients: Gradient values
            hessians: Hessian values
            sample_indices: Indices of samples in this node
            feature_indices: Indices of features to consider
            depth: Current depth
            
        Returns:
            Tree node
        """
        node_gradients = gradients[sample_indices]
        node_hessians = hessians[sample_indices]
        
        node = Node(
            node_id=self._node_counter,
            depth=depth,
            sample_indices=sample_indices,
            gradients=node_gradients,
            hessians=node_hessians
        )
        self._node_counter += 1
        
        # Check stopping criteria
        if (depth >= self.max_depth or
            len(sample_indices) == 0 or
            np.sum(node_hessians) < self.min_child_weight):
            # Create leaf node
            node.leaf_value = node.get_leaf_weight(self.reg_lambda, self.reg_alpha)
            return node
        
        # Find best split
        best_split = self._find_best_split(
            X, node_gradients, node_hessians, sample_indices, feature_indices
        )
        
        if best_split is None or best_split.gain <= 0:
            # Create leaf node if no good split found
            node.leaf_value = node.get_leaf_weight(self.reg_lambda, self.reg_alpha)
            return node
        
        # Create internal node with split
        node.split = best_split
        
        # Split samples
        left_mask, right_mask = self._split_samples(
            X, sample_indices, best_split.feature_idx, best_split.threshold
        )
        
        left_indices = sample_indices[left_mask]
        right_indices = sample_indices[right_mask]
        
        # Recursively build children
        if len(left_indices) > 0:
            node.left_child = self._build_tree(
                X, gradients, hessians, left_indices, feature_indices, depth + 1
            )
        
        if len(right_indices) > 0:
            node.right_child = self._build_tree(
                X, gradients, hessians, right_indices, feature_indices, depth + 1
            )
        
        return node
    
    def _find_best_split(self, X: np.ndarray, gradients: np.ndarray, hessians: np.ndarray,
                        sample_indices: np.ndarray, feature_indices: np.ndarray) -> Optional[Split]:
        """Find the best split for the current node.
        
        Args:
            X: Feature matrix
            gradients: Node gradients
            hessians: Node hessians
            sample_indices: Sample indices in this node
            feature_indices: Feature indices to consider
            
        Returns:
            Best split or None if no good split found
        """
        best_split = None
        best_gain = -np.inf
        
        for feature_idx in feature_indices:
            feature_values = X[sample_indices, feature_idx]
            
            # Get unique values for potential splits
            unique_values = np.unique(feature_values)
            if len(unique_values) <= 1:
                continue
            
            # Try splits between consecutive unique values
            for i in range(len(unique_values) - 1):
                threshold = (unique_values[i] + unique_values[i + 1]) / 2
                
                # Split samples
                left_mask = feature_values <= threshold
                right_mask = ~left_mask
                
                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue
                
                left_gradients = gradients[left_mask]
                left_hessians = hessians[left_mask]
                right_gradients = gradients[right_mask]
                right_hessians = hessians[right_mask]
                
                # Check minimum child weight constraint
                if (np.sum(left_hessians) < self.min_child_weight or
                    np.sum(right_hessians) < self.min_child_weight):
                    continue
                
                # Compute gain
                gain = self._compute_split_gain(
                    left_gradients, left_hessians, right_gradients, right_hessians
                )
                
                if gain > best_gain:
                    best_gain = gain
                    best_split = Split(
                        feature_idx=feature_idx,
                        threshold=threshold,
                        gain=gain,
                        missing_direction=0  # Default to left for missing values
                    )
        
        return best_split
    
    def _compute_split_gain(self, left_gradients: np.ndarray, left_hessians: np.ndarray,
                           right_gradients: np.ndarray, right_hessians: np.ndarray) -> float:
        """Compute gain from a split."""
        GL = np.sum(left_gradients)
        HL = np.sum(left_hessians)
        GR = np.sum(right_gradients)
        HR = np.sum(right_hessians)
        G = GL + GR
        H = HL + HR
        
        gain = 0.5 * (
            (GL * GL) / (HL + self.reg_lambda) +
            (GR * GR) / (HR + self.reg_lambda) -
            (G * G) / (H + self.reg_lambda)
        ) - self.gamma
        
        return gain
    
    def _split_samples(self, X: np.ndarray, sample_indices: np.ndarray,
                      feature_idx: int, threshold: float) -> tuple[np.ndarray, np.ndarray]:
        """Split samples based on feature threshold.
        
        Args:
            X: Feature matrix
            sample_indices: Sample indices to split
            feature_idx: Feature index for split
            threshold: Split threshold
            
        Returns:
            Tuple of (left_mask, right_mask)
        """
        feature_values = X[sample_indices, feature_idx]
        left_mask = feature_values <= threshold
        right_mask = ~left_mask
        return left_mask, right_mask
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using the tree.
        
        Args:
            X: Feature matrix, shape (n_samples, n_features)
            
        Returns:
            Predictions, shape (n_samples,)
        """
        if self.root is None:
            raise ValueError("Tree has not been fitted")
        
        predictions = np.zeros(X.shape[0])
        for i in range(X.shape[0]):
            predictions[i] = self._predict_single(X[i])
        
        return predictions
    
    def _predict_single(self, x: np.ndarray) -> float:
        """Predict for a single sample.
        
        Args:
            x: Single sample features
            
        Returns:
            Prediction value
        """
        node = self.root
        
        while node and not node.is_leaf():
            if node.split is None:
                break
            
            feature_value = x[node.split.feature_idx]
            
            # Handle missing values
            if np.isnan(feature_value):
                if node.split.missing_direction == 0:
                    node = node.left_child
                else:
                    node = node.right_child
            else:
                if feature_value <= node.split.threshold:
                    node = node.left_child
                else:
                    node = node.right_child
        
        return node.leaf_value if node and node.leaf_value is not None else 0.0
    
    def get_feature_importance(self, importance_type: str = "gain") -> Dict[int, float]:
        """Get feature importance scores.
        
        Args:
            importance_type: Type of importance ('gain', 'cover', 'frequency')
            
        Returns:
            Dictionary mapping feature indices to importance scores
        """
        if self.root is None:
            return {}
        
        importance = {}
        self._compute_importance(self.root, importance, importance_type)
        return importance
    
    def _compute_importance(self, node: Node, importance: Dict[int, float],
                          importance_type: str) -> None:
        """Recursively compute feature importance."""
        if node.is_leaf() or node.split is None:
            return
        
        feature_idx = node.split.feature_idx
        
        if importance_type == "gain":
            importance[feature_idx] = importance.get(feature_idx, 0.0) + node.split.gain
        elif importance_type == "cover":
            importance[feature_idx] = importance.get(feature_idx, 0.0) + len(node.sample_indices)
        elif importance_type == "frequency":
            importance[feature_idx] = importance.get(feature_idx, 0.0) + 1
        
        if node.left_child:
            self._compute_importance(node.left_child, importance, importance_type)
        if node.right_child:
            self._compute_importance(node.right_child, importance, importance_type)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert tree to dictionary for serialization."""
        return {
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "reg_lambda": self.reg_lambda,
            "reg_alpha": self.reg_alpha,
            "gamma": self.gamma,
            "root": self.root.to_dict() if self.root else None,
        }