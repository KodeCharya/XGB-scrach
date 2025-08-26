"""Tree builder with histogram-based split finding."""

import numpy as np
from typing import Optional, Tuple, List
from concurrent.futures import ThreadPoolExecutor
import joblib

from .tree import Tree, Split, Node
from .hist import HistogramBuilder, HistogramBin, compute_prefix_sums


class TreeBuilder:
    """Builds trees using histogram-based split finding."""
    
    def __init__(self, max_depth: int = 6, min_child_weight: float = 1.0,
                 reg_lambda: float = 1.0, reg_alpha: float = 0.0,
                 gamma: float = 0.0, max_bins: Optional[int] = 256,
                 colsample_bytree: float = 1.0, colsample_bylevel: float = 1.0,
                 colsample_bynode: float = 1.0, n_jobs: int = 0,
                 random_state: Optional[int] = None):
        """Initialize tree builder.
        
        Args:
            max_depth: Maximum tree depth
            min_child_weight: Minimum sum of hessians in a child
            reg_lambda: L2 regularization parameter
            reg_alpha: L1 regularization parameter
            gamma: Minimum split gain threshold
            max_bins: Maximum number of bins for histogram
            colsample_bytree: Fraction of features to use per tree
            colsample_bylevel: Fraction of features to use per level
            colsample_bynode: Fraction of features to use per node
            n_jobs: Number of parallel jobs (0 for single-threaded)
            random_state: Random seed for reproducibility
        """
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.gamma = gamma
        self.max_bins = max_bins
        self.colsample_bytree = colsample_bytree
        self.colsample_bylevel = colsample_bylevel
        self.colsample_bynode = colsample_bynode
        self.n_jobs = n_jobs
        self.random_state = random_state
        
        self.histogram_builder: Optional[HistogramBuilder] = None
        self.rng = np.random.RandomState(random_state)
    
    def fit_tree(self, X: np.ndarray, gradients: np.ndarray, hessians: np.ndarray,
                sample_indices: Optional[np.ndarray] = None) -> Tree:
        """Build a single tree.
        
        Args:
            X: Feature matrix, shape (n_samples, n_features)
            gradients: Gradient values, shape (n_samples,)
            hessians: Hessian values, shape (n_samples,)
            sample_indices: Optional sample indices to use
            
        Returns:
            Fitted tree
        """
        if sample_indices is None:
            sample_indices = np.arange(X.shape[0])
        
        # Initialize histogram builder if needed
        if self.histogram_builder is None:
            self.histogram_builder = HistogramBuilder(self.max_bins)
            self.histogram_builder.fit(X[sample_indices])
        
        # Sample features for this tree
        n_features = X.shape[1]
        n_features_tree = max(1, int(self.colsample_bytree * n_features))
        tree_features = self.rng.choice(n_features, n_features_tree, replace=False)
        
        # Build tree
        tree = Tree(
            max_depth=self.max_depth,
            min_child_weight=self.min_child_weight,
            reg_lambda=self.reg_lambda,
            reg_alpha=self.reg_alpha,
            gamma=self.gamma
        )
        
        tree.root = self._build_node(
            X, gradients, hessians, sample_indices, tree_features, depth=0
        )
        
        return tree
    
    def _build_node(self, X: np.ndarray, gradients: np.ndarray, hessians: np.ndarray,
                   sample_indices: np.ndarray, available_features: np.ndarray,
                   depth: int) -> Node:
        """Build a single tree node.
        
        Args:
            X: Feature matrix
            gradients: Gradient values
            hessians: Hessian values
            sample_indices: Sample indices for this node
            available_features: Available features for splitting
            depth: Current depth
            
        Returns:
            Tree node
        """
        node_gradients = gradients[sample_indices]
        node_hessians = hessians[sample_indices]
        
        node = Node(
            node_id=0,  # Will be set properly in tree
            depth=depth,
            sample_indices=sample_indices,
            gradients=node_gradients,
            hessians=node_hessians
        )
        
        # Check stopping criteria
        if (depth >= self.max_depth or
            len(sample_indices) == 0 or
            np.sum(node_hessians) < self.min_child_weight):
            node.leaf_value = node.get_leaf_weight(self.reg_lambda, self.reg_alpha)
            return node
        
        # Sample features for this level/node
        level_features = self._sample_features_level(available_features, depth)
        node_features = self._sample_features_node(level_features)
        
        if len(node_features) == 0:
            node.leaf_value = node.get_leaf_weight(self.reg_lambda, self.reg_alpha)
            return node
        
        # Find best split
        best_split = self._find_best_split_histogram(
            X, node_gradients, node_hessians, sample_indices, node_features
        )
        
        if best_split is None or best_split.gain <= 0:
            node.leaf_value = node.get_leaf_weight(self.reg_lambda, self.reg_alpha)
            return node
        
        # Create split
        node.split = best_split
        
        # Split samples
        left_indices, right_indices = self._split_samples(
            X, sample_indices, best_split.feature_idx, best_split.threshold
        )
        
        # Build children recursively
        if len(left_indices) > 0:
            node.left_child = self._build_node(
                X, gradients, hessians, left_indices, available_features, depth + 1
            )
        
        if len(right_indices) > 0:
            node.right_child = self._build_node(
                X, gradients, hessians, right_indices, available_features, depth + 1
            )
        
        return node
    
    def _sample_features_level(self, available_features: np.ndarray, depth: int) -> np.ndarray:
        """Sample features for the current level."""
        n_features_level = max(1, int(self.colsample_bylevel * len(available_features)))
        if n_features_level >= len(available_features):
            return available_features
        return self.rng.choice(available_features, n_features_level, replace=False)
    
    def _sample_features_node(self, level_features: np.ndarray) -> np.ndarray:
        """Sample features for the current node."""
        n_features_node = max(1, int(self.colsample_bynode * len(level_features)))
        if n_features_node >= len(level_features):
            return level_features
        return self.rng.choice(level_features, n_features_node, replace=False)
    
    def _find_best_split_histogram(self, X: np.ndarray, gradients: np.ndarray, hessians: np.ndarray,
                                  sample_indices: np.ndarray, feature_indices: np.ndarray) -> Optional[Split]:
        """Find best split using histogram method.
        
        Args:
            X: Feature matrix
            gradients: Node gradients
            hessians: Node hessians
            sample_indices: Sample indices
            feature_indices: Feature indices to consider
            
        Returns:
            Best split or None
        """
        if self.histogram_builder is None:
            return None
        
        # Build histograms for all features
        histograms = self.histogram_builder.build_histograms(
            X, gradients, hessians, sample_indices, feature_indices
        )
        
        if self.n_jobs == 0:
            # Single-threaded processing
            best_split = None
            best_gain = -np.inf
            
            for i, feature_idx in enumerate(feature_indices):
                if i >= len(histograms):
                    continue
                
                split = self._find_best_split_feature(histograms[i], feature_idx)
                if split and split.gain > best_gain:
                    best_gain = split.gain
                    best_split = split
            
            return best_split
        else:
            # Multi-threaded processing
            return self._find_best_split_parallel(histograms, feature_indices)
    
    def _find_best_split_feature(self, histogram: List[HistogramBin], feature_idx: int) -> Optional[Split]:
        """Find best split for a single feature using its histogram.
        
        Args:
            histogram: Feature histogram
            feature_idx: Feature index
            
        Returns:
            Best split for this feature or None
        """
        if len(histogram) <= 1:
            return None
        
        # Compute prefix sums for efficient split evaluation
        grad_prefix, hess_prefix = compute_prefix_sums(histogram)
        
        total_grad = grad_prefix[-1]
        total_hess = hess_prefix[-1]
        
        best_split = None
        best_gain = -np.inf
        
        # Try each possible split point
        for split_idx in range(len(histogram) - 1):
            left_grad = grad_prefix[split_idx]
            left_hess = hess_prefix[split_idx]
            right_grad = total_grad - left_grad
            right_hess = total_hess - left_hess
            
            # Check minimum child weight constraint
            if left_hess < self.min_child_weight or right_hess < self.min_child_weight:
                continue
            
            # Compute gain
            gain = self._compute_split_gain(left_grad, left_hess, right_grad, right_hess)
            
            if gain > best_gain:
                best_gain = gain
                
                # Get threshold from binner (approximate)
                if self.histogram_builder and feature_idx < len(self.histogram_builder.binners):
                    binner = self.histogram_builder.binners[feature_idx]
                    if split_idx < len(binner.bin_edges):
                        threshold = binner.bin_edges[split_idx]
                    else:
                        threshold = 0.0  # Fallback
                else:
                    threshold = 0.0
                
                best_split = Split(
                    feature_idx=feature_idx,
                    threshold=threshold,
                    gain=gain,
                    missing_direction=0  # Default to left
                )
        
        return best_split
    
    def _find_best_split_parallel(self, histograms: List[List[HistogramBin]],
                                 feature_indices: np.ndarray) -> Optional[Split]:
        """Find best split using parallel processing."""
        def process_feature(args: Tuple[List[HistogramBin], int]) -> Optional[Split]:
            histogram, feature_idx = args
            return self._find_best_split_feature(histogram, feature_idx)
        
        # Prepare arguments
        args = [(histograms[i], feature_indices[i]) for i in range(min(len(histograms), len(feature_indices)))]
        
        # Process in parallel
        with ThreadPoolExecutor(max_workers=self.n_jobs if self.n_jobs > 0 else None) as executor:
            splits = list(executor.map(process_feature, args))
        
        # Find best split
        best_split = None
        best_gain = -np.inf
        
        for split in splits:
            if split and split.gain > best_gain:
                best_gain = split.gain
                best_split = split
        
        return best_split
    
    def _compute_split_gain(self, left_grad: float, left_hess: float,
                           right_grad: float, right_hess: float) -> float:
        """Compute gain from a split."""
        total_grad = left_grad + right_grad
        total_hess = left_hess + right_hess
        
        gain = 0.5 * (
            (left_grad * left_grad) / (left_hess + self.reg_lambda) +
            (right_grad * right_grad) / (right_hess + self.reg_lambda) -
            (total_grad * total_grad) / (total_hess + self.reg_lambda)
        ) - self.gamma
        
        return gain
    
    def _split_samples(self, X: np.ndarray, sample_indices: np.ndarray,
                      feature_idx: int, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
        """Split samples based on feature threshold."""
        feature_values = X[sample_indices, feature_idx]
        
        # Handle missing values
        missing_mask = np.isnan(feature_values)
        left_mask = (feature_values <= threshold) | missing_mask  # Missing go left by default
        right_mask = ~left_mask
        
        left_indices = sample_indices[left_mask]
        right_indices = sample_indices[right_mask]
        
        return left_indices, right_indices