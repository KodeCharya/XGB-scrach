"""Histogram-based split finding for XGBoost."""

import numpy as np
from typing import Optional, Tuple, List
from dataclasses import dataclass

try:
    import numba
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False


@dataclass
class HistogramBin:
    """Single histogram bin with gradient and hessian statistics."""
    gradient_sum: float
    hessian_sum: float
    count: int
    
    def __add__(self, other: 'HistogramBin') -> 'HistogramBin':
        """Add two histogram bins."""
        return HistogramBin(
            gradient_sum=self.gradient_sum + other.gradient_sum,
            hessian_sum=self.hessian_sum + other.hessian_sum,
            count=self.count + other.count
        )


class FeatureBinner:
    """Creates bins for a single feature using weighted quantiles."""
    
    def __init__(self, max_bins: Optional[int] = 256):
        """Initialize feature binner.
        
        Args:
            max_bins: Maximum number of bins. If None, use exact splits.
        """
        self.max_bins = max_bins
        self.bin_edges: Optional[np.ndarray] = None
        self.is_fitted = False
    
    def fit(self, feature_values: np.ndarray, sample_weights: Optional[np.ndarray] = None) -> None:
        """Fit the binner to feature values.
        
        Args:
            feature_values: Feature values to bin
            sample_weights: Optional sample weights for weighted quantiles
        """
        if sample_weights is None:
            sample_weights = np.ones(len(feature_values))
        
        # Remove missing values for binning
        valid_mask = ~np.isnan(feature_values)
        valid_values = feature_values[valid_mask]
        valid_weights = sample_weights[valid_mask]
        
        if len(valid_values) == 0:
            self.bin_edges = np.array([])
            self.is_fitted = True
            return
        
        if self.max_bins is None:
            # Exact splits: use all unique values
            unique_values = np.unique(valid_values)
            if len(unique_values) <= 1:
                self.bin_edges = np.array([])
            else:
                # Create bin edges between consecutive unique values
                self.bin_edges = (unique_values[:-1] + unique_values[1:]) / 2
        else:
            # Histogram-based: use weighted quantiles
            self.bin_edges = self._compute_weighted_quantiles(
                valid_values, valid_weights, self.max_bins
            )
        
        self.is_fitted = True
    
    def _compute_weighted_quantiles(self, values: np.ndarray, weights: np.ndarray,
                                  max_bins: int) -> np.ndarray:
        """Compute weighted quantiles for binning.
        
        Args:
            values: Feature values
            weights: Sample weights
            max_bins: Maximum number of bins
            
        Returns:
            Bin edges
        """
        if len(values) <= 1:
            return np.array([])
        
        # Sort values and weights
        sorted_indices = np.argsort(values)
        sorted_values = values[sorted_indices]
        sorted_weights = weights[sorted_indices]
        
        # Compute cumulative weights
        cumulative_weights = np.cumsum(sorted_weights)
        total_weight = cumulative_weights[-1]
        
        if total_weight == 0:
            return np.array([])
        
        # Determine number of bins (at most max_bins, at most unique values - 1)
        unique_values = np.unique(sorted_values)
        num_bins = min(max_bins, len(unique_values) - 1)
        
        if num_bins <= 0:
            return np.array([])
        
        # Compute quantile positions
        quantile_positions = np.linspace(0, total_weight, num_bins + 1)[1:-1]
        
        # Find bin edges at quantile positions
        bin_edges = []
        for pos in quantile_positions:
            # Find the index where cumulative weight exceeds pos
            idx = np.searchsorted(cumulative_weights, pos, side='right')
            if idx < len(sorted_values) - 1:
                # Use midpoint between consecutive unique values
                left_val = sorted_values[idx]
                right_val = sorted_values[idx + 1]
                if left_val != right_val:
                    bin_edges.append((left_val + right_val) / 2)
        
        return np.array(bin_edges)
    
    def transform(self, feature_values: np.ndarray) -> np.ndarray:
        """Transform feature values to bin indices.
        
        Args:
            feature_values: Feature values to transform
            
        Returns:
            Bin indices (0 to num_bins, with num_bins for missing values)
        """
        if not self.is_fitted:
            raise ValueError("Binner has not been fitted")
        
        if len(self.bin_edges) == 0:
            # All values go to bin 0, missing values to bin 1
            bin_indices = np.zeros(len(feature_values), dtype=np.int32)
            bin_indices[np.isnan(feature_values)] = 1
            return bin_indices
        
        # Use searchsorted to find bin indices
        bin_indices = np.searchsorted(self.bin_edges, feature_values, side='right')
        
        # Handle missing values (assign to last bin + 1)
        missing_mask = np.isnan(feature_values)
        bin_indices[missing_mask] = len(self.bin_edges) + 1
        
        return bin_indices.astype(np.int32)
    
    @property
    def num_bins(self) -> int:
        """Get number of bins (including missing value bin)."""
        if not self.is_fitted:
            return 0
        return len(self.bin_edges) + 2  # +1 for values <= first edge, +1 for missing


class HistogramBuilder:
    """Builds histograms for split finding."""
    
    def __init__(self, max_bins: Optional[int] = 256, use_numba: bool = True):
        """Initialize histogram builder.
        
        Args:
            max_bins: Maximum number of bins per feature
            use_numba: Whether to use numba for acceleration
        """
        self.max_bins = max_bins
        self.use_numba = use_numba and HAS_NUMBA
        self.binners: List[FeatureBinner] = []
        self.is_fitted = False
    
    def fit(self, X: np.ndarray, sample_weights: Optional[np.ndarray] = None) -> None:
        """Fit binners for all features.
        
        Args:
            X: Feature matrix, shape (n_samples, n_features)
            sample_weights: Optional sample weights
        """
        n_features = X.shape[1]
        self.binners = []
        
        for feature_idx in range(n_features):
            binner = FeatureBinner(self.max_bins)
            binner.fit(X[:, feature_idx], sample_weights)
            self.binners.append(binner)
        
        self.is_fitted = True
    
    def build_histograms(self, X: np.ndarray, gradients: np.ndarray, hessians: np.ndarray,
                        sample_indices: np.ndarray, feature_indices: np.ndarray) -> List[List[HistogramBin]]:
        """Build histograms for specified features and samples.
        
        Args:
            X: Feature matrix
            gradients: Gradient values
            hessians: Hessian values
            sample_indices: Indices of samples to include
            feature_indices: Indices of features to build histograms for
            
        Returns:
            List of histograms, one per feature
        """
        if not self.is_fitted:
            raise ValueError("HistogramBuilder has not been fitted")
        
        histograms = []
        
        for feature_idx in feature_indices:
            if feature_idx >= len(self.binners):
                continue
            
            binner = self.binners[feature_idx]
            feature_values = X[sample_indices, feature_idx]
            bin_indices = binner.transform(feature_values)
            
            # Build histogram for this feature
            histogram = self._build_feature_histogram(
                bin_indices, gradients[sample_indices], hessians[sample_indices], binner.num_bins
            )
            histograms.append(histogram)
        
        return histograms
    
    def _build_feature_histogram(self, bin_indices: np.ndarray, gradients: np.ndarray,
                                hessians: np.ndarray, num_bins: int) -> List[HistogramBin]:
        """Build histogram for a single feature.
        
        Args:
            bin_indices: Bin indices for each sample
            gradients: Gradient values
            hessians: Hessian values
            num_bins: Number of bins
            
        Returns:
            Histogram as list of bins
        """
        if self.use_numba:
            return self._build_histogram_numba(bin_indices, gradients, hessians, num_bins)
        else:
            return self._build_histogram_numpy(bin_indices, gradients, hessians, num_bins)
    
    def _build_histogram_numpy(self, bin_indices: np.ndarray, gradients: np.ndarray,
                              hessians: np.ndarray, num_bins: int) -> List[HistogramBin]:
        """Build histogram using numpy operations."""
        histogram = [HistogramBin(0.0, 0.0, 0) for _ in range(num_bins)]
        
        for bin_idx in range(num_bins):
            mask = bin_indices == bin_idx
            if np.any(mask):
                histogram[bin_idx] = HistogramBin(
                    gradient_sum=float(np.sum(gradients[mask])),
                    hessian_sum=float(np.sum(hessians[mask])),
                    count=int(np.sum(mask))
                )
        
        return histogram
    
    def _build_histogram_numba(self, bin_indices: np.ndarray, gradients: np.ndarray,
                              hessians: np.ndarray, num_bins: int) -> List[HistogramBin]:
        """Build histogram using numba for acceleration."""
        if not HAS_NUMBA:
            return self._build_histogram_numpy(bin_indices, gradients, hessians, num_bins)
        
        # Use numba-compiled function
        grad_sums, hess_sums, counts = _build_histogram_numba_impl(
            bin_indices, gradients, hessians, num_bins
        )
        
        histogram = []
        for i in range(num_bins):
            histogram.append(HistogramBin(
                gradient_sum=grad_sums[i],
                hessian_sum=hess_sums[i],
                count=counts[i]
            ))
        
        return histogram


if HAS_NUMBA:
    @numba.jit(nopython=True, cache=True)
    def _build_histogram_numba_impl(bin_indices: np.ndarray, gradients: np.ndarray,
                                   hessians: np.ndarray, num_bins: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Numba-compiled histogram building function."""
        grad_sums = np.zeros(num_bins, dtype=np.float64)
        hess_sums = np.zeros(num_bins, dtype=np.float64)
        counts = np.zeros(num_bins, dtype=np.int32)
        
        for i in range(len(bin_indices)):
            bin_idx = bin_indices[i]
            if 0 <= bin_idx < num_bins:
                grad_sums[bin_idx] += gradients[i]
                hess_sums[bin_idx] += hessians[i]
                counts[bin_idx] += 1
        
        return grad_sums, hess_sums, counts
else:
    def _build_histogram_numba_impl(bin_indices: np.ndarray, gradients: np.ndarray,
                                   hessians: np.ndarray, num_bins: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fallback implementation when numba is not available."""
        raise NotImplementedError("Numba is not available")


def compute_prefix_sums(histogram: List[HistogramBin]) -> Tuple[List[float], List[float]]:
    """Compute prefix sums of gradients and hessians for efficient split evaluation.
    
    Args:
        histogram: Histogram bins
        
    Returns:
        Tuple of (gradient_prefix_sums, hessian_prefix_sums)
    """
    grad_prefix = []
    hess_prefix = []
    
    grad_sum = 0.0
    hess_sum = 0.0
    
    for bin in histogram:
        grad_sum += bin.gradient_sum
        hess_sum += bin.hessian_sum
        grad_prefix.append(grad_sum)
        hess_prefix.append(hess_sum)
    
    return grad_prefix, hess_prefix