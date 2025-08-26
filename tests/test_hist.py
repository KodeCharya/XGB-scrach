"""Tests for histogram-based split finding."""

import numpy as np
import pytest
from hypothesis import given, strategies as st

from xgb_scratch.core.hist import (
    FeatureBinner, HistogramBuilder, HistogramBin, compute_prefix_sums
)


class TestHistogramBin:
    """Test histogram bin operations."""
    
    def test_bin_creation(self):
        """Test bin creation."""
        bin = HistogramBin(gradient_sum=1.5, hessian_sum=2.0, count=10)
        
        assert bin.gradient_sum == 1.5
        assert bin.hessian_sum == 2.0
        assert bin.count == 10
    
    def test_bin_addition(self):
        """Test bin addition."""
        bin1 = HistogramBin(gradient_sum=1.0, hessian_sum=2.0, count=5)
        bin2 = HistogramBin(gradient_sum=0.5, hessian_sum=1.0, count=3)
        
        result = bin1 + bin2
        
        assert result.gradient_sum == 1.5
        assert result.hessian_sum == 3.0
        assert result.count == 8


class TestFeatureBinner:
    """Test feature binning."""
    
    def test_simple_binning(self):
        """Test simple feature binning."""
        binner = FeatureBinner(max_bins=3)
        feature_values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        
        binner.fit(feature_values)
        bin_indices = binner.transform(feature_values)
        
        # Check that all values are binned
        assert len(bin_indices) == len(feature_values)
        assert np.all(bin_indices >= 0)
        assert np.all(bin_indices < binner.num_bins)
    
    def test_missing_values(self):
        """Test handling of missing values."""
        binner = FeatureBinner(max_bins=3)
        feature_values = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
        
        binner.fit(feature_values)
        bin_indices = binner.transform(feature_values)
        
        # Missing values should be in the last bin
        missing_bin = binner.num_bins - 1
        assert bin_indices[2] == missing_bin
    
    def test_single_value(self):
        """Test binning with single unique value."""
        binner = FeatureBinner(max_bins=3)
        feature_values = np.array([1.0, 1.0, 1.0])
        
        binner.fit(feature_values)
        bin_indices = binner.transform(feature_values)
        
        # All values should be in the same bin
        assert np.all(bin_indices == bin_indices[0])
    
    def test_exact_binning(self):
        """Test exact binning (max_bins=None)."""
        binner = FeatureBinner(max_bins=None)
        feature_values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        
        binner.fit(feature_values)
        bin_indices = binner.transform(feature_values)
        
        # Should create bins between consecutive values
        assert len(bin_indices) == len(feature_values)
    
    @given(
        values=st.lists(st.floats(-100, 100, allow_nan=False), min_size=1, max_size=50),
        max_bins=st.integers(1, 10)
    )
    def test_binning_properties(self, values, max_bins):
        """Test binning properties with hypothesis."""
        feature_values = np.array(values)
        binner = FeatureBinner(max_bins=max_bins)
        
        binner.fit(feature_values)
        bin_indices = binner.transform(feature_values)
        
        # All bin indices should be valid
        assert len(bin_indices) == len(feature_values)
        assert np.all(bin_indices >= 0)
        assert np.all(bin_indices < binner.num_bins)


class TestHistogramBuilder:
    """Test histogram builder."""
    
    def test_simple_histogram_building(self):
        """Test simple histogram building."""
        builder = HistogramBuilder(max_bins=3)
        
        X = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0]])
        gradients = np.array([0.1, 0.2, 0.3, 0.4])
        hessians = np.array([1.0, 1.0, 1.0, 1.0])
        sample_indices = np.array([0, 1, 2, 3])
        feature_indices = np.array([0, 1])
        
        builder.fit(X)
        histograms = builder.build_histograms(X, gradients, hessians, sample_indices, feature_indices)
        
        # Should have histograms for both features
        assert len(histograms) == 2
        
        # Each histogram should have bins
        for histogram in histograms:
            assert len(histogram) > 0
            assert all(isinstance(bin, HistogramBin) for bin in histogram)
    
    def test_empty_data(self):
        """Test histogram building with empty data."""
        builder = HistogramBuilder(max_bins=3)
        
        X = np.array([]).reshape(0, 2)
        gradients = np.array([])
        hessians = np.array([])
        sample_indices = np.array([], dtype=int)
        feature_indices = np.array([0, 1])
        
        builder.fit(np.array([[1.0, 2.0]]))  # Fit with dummy data
        histograms = builder.build_histograms(X, gradients, hessians, sample_indices, feature_indices)
        
        # Should still return histograms (empty)
        assert len(histograms) == 2
    
    def test_weighted_samples(self):
        """Test histogram building with sample weights."""
        builder = HistogramBuilder(max_bins=3)
        
        X = np.array([[1.0], [2.0], [3.0]])
        sample_weights = np.array([2.0, 1.0, 3.0])
        
        builder.fit(X, sample_weights)
        
        # Binning should account for weights
        assert builder.is_fitted


class TestPrefixSums:
    """Test prefix sum computation."""
    
    def test_simple_prefix_sums(self):
        """Test simple prefix sum computation."""
        histogram = [
            HistogramBin(gradient_sum=1.0, hessian_sum=2.0, count=1),
            HistogramBin(gradient_sum=2.0, hessian_sum=3.0, count=2),
            HistogramBin(gradient_sum=3.0, hessian_sum=4.0, count=3),
        ]
        
        grad_prefix, hess_prefix = compute_prefix_sums(histogram)
        
        expected_grad = [1.0, 3.0, 6.0]
        expected_hess = [2.0, 5.0, 9.0]
        
        assert grad_prefix == expected_grad
        assert hess_prefix == expected_hess
    
    def test_empty_histogram(self):
        """Test prefix sums with empty histogram."""
        histogram = []
        
        grad_prefix, hess_prefix = compute_prefix_sums(histogram)
        
        assert grad_prefix == []
        assert hess_prefix == []
    
    def test_single_bin(self):
        """Test prefix sums with single bin."""
        histogram = [HistogramBin(gradient_sum=5.0, hessian_sum=10.0, count=5)]
        
        grad_prefix, hess_prefix = compute_prefix_sums(histogram)
        
        assert grad_prefix == [5.0]
        assert hess_prefix == [10.0]


if __name__ == "__main__":
    pytest.main([__file__])