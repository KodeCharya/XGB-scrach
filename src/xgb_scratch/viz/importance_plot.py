"""Feature importance visualization utilities."""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Optional, List, Tuple, Union
from matplotlib.figure import Figure

from ..core.booster import Booster


def plot_importance(booster: Union[Booster, Dict[int, float]], 
                   importance_type: str = "gain",
                   max_num_features: int = 20,
                   feature_names: Optional[List[str]] = None,
                   title: Optional[str] = None,
                   figsize: Tuple[int, int] = (10, 6),
                   ax: Optional[plt.Axes] = None) -> Figure:
    """Plot feature importance.
    
    Args:
        booster: Trained booster or importance dictionary
        importance_type: Type of importance ('gain', 'cover', 'frequency')
        max_num_features: Maximum number of features to show
        feature_names: Names of features
        title: Plot title
        figsize: Figure size
        ax: Matplotlib axes to plot on
        
    Returns:
        Matplotlib figure
    """
    # Get importance scores
    if isinstance(booster, Booster):
        importance = booster.get_feature_importance(importance_type)
    else:
        importance = booster
    
    if not importance:
        raise ValueError("No feature importance scores available")
    
    # Sort by importance
    sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    sorted_features = sorted_features[:max_num_features]
    
    # Prepare data for plotting
    feature_indices = [item[0] for item in sorted_features]
    importance_scores = [item[1] for item in sorted_features]
    
    # Create feature labels
    if feature_names:
        labels = [feature_names[idx] if idx < len(feature_names) else f"f{idx}" 
                 for idx in feature_indices]
    else:
        labels = [f"f{idx}" for idx in feature_indices]
    
    # Create plot
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    
    # Horizontal bar plot
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, importance_scores, color='steelblue', alpha=0.7)
    
    # Customize plot
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()  # Top feature at the top
    ax.set_xlabel(f'{importance_type.capitalize()} Importance')
    
    if title:
        ax.set_title(title)
    else:
        ax.set_title(f'Feature Importance ({importance_type.capitalize()})')
    
    # Add value labels on bars
    for i, (bar, score) in enumerate(zip(bars, importance_scores)):
        width = bar.get_width()
        ax.text(width + max(importance_scores) * 0.01, bar.get_y() + bar.get_height()/2,
                f'{score:.3f}', ha='left', va='center', fontsize=9)
    
    # Adjust layout
    plt.tight_layout()
    
    return fig


def plot_importance_comparison(importances: Dict[str, Dict[int, float]],
                             feature_names: Optional[List[str]] = None,
                             max_num_features: int = 15,
                             figsize: Tuple[int, int] = (12, 8)) -> Figure:
    """Plot comparison of different importance types.
    
    Args:
        importances: Dictionary mapping importance type to importance scores
        feature_names: Names of features
        max_num_features: Maximum number of features to show
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    if not importances:
        raise ValueError("No importance scores provided")
    
    # Get union of top features across all importance types
    all_features = set()
    for imp_dict in importances.values():
        sorted_features = sorted(imp_dict.items(), key=lambda x: x[1], reverse=True)
        top_features = [item[0] for item in sorted_features[:max_num_features]]
        all_features.update(top_features)
    
    # Limit to max_num_features
    all_features = list(all_features)[:max_num_features]
    
    # Create feature labels
    if feature_names:
        labels = [feature_names[idx] if idx < len(feature_names) else f"f{idx}" 
                 for idx in all_features]
    else:
        labels = [f"f{idx}" for idx in all_features]
    
    # Prepare data
    n_features = len(all_features)
    n_types = len(importances)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Set up bar positions
    bar_width = 0.8 / n_types
    x_pos = np.arange(n_features)
    
    colors = plt.cm.Set3(np.linspace(0, 1, n_types))
    
    # Plot bars for each importance type
    for i, (imp_type, imp_dict) in enumerate(importances.items()):
        scores = [imp_dict.get(feature_idx, 0.0) for feature_idx in all_features]
        
        # Normalize scores to [0, 1] for comparison
        max_score = max(scores) if max(scores) > 0 else 1
        normalized_scores = [score / max_score for score in scores]
        
        bars = ax.bar(x_pos + i * bar_width, normalized_scores, bar_width,
                     label=imp_type.capitalize(), color=colors[i], alpha=0.7)
    
    # Customize plot
    ax.set_xlabel('Features')
    ax.set_ylabel('Normalized Importance')
    ax.set_title('Feature Importance Comparison')
    ax.set_xticks(x_pos + bar_width * (n_types - 1) / 2)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig


def save_importance_plot(booster: Union[Booster, Dict[int, float]], filepath: str,
                        importance_type: str = "gain", max_num_features: int = 20,
                        feature_names: Optional[List[str]] = None,
                        title: Optional[str] = None,
                        figsize: Tuple[int, int] = (10, 6),
                        dpi: int = 300) -> None:
    """Save importance plot to file.
    
    Args:
        booster: Trained booster or importance dictionary
        filepath: Output file path
        importance_type: Type of importance
        max_num_features: Maximum number of features to show
        feature_names: Names of features
        title: Plot title
        figsize: Figure size
        dpi: Resolution for saved image
    """
    fig = plot_importance(booster, importance_type, max_num_features,
                         feature_names, title, figsize)
    fig.savefig(filepath, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def plot_training_history(evals_result: Dict[str, Dict[str, List[float]]],
                         metric: Optional[str] = None,
                         figsize: Tuple[int, int] = (10, 6)) -> Figure:
    """Plot training history from evaluation results.
    
    Args:
        evals_result: Evaluation results from booster
        metric: Specific metric to plot (None for all)
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    if not evals_result:
        raise ValueError("No evaluation results available")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(evals_result)))
    
    for i, (eval_name, metrics) in enumerate(evals_result.items()):
        for metric_name, scores in metrics.items():
            if metric is None or metric_name == metric:
                iterations = range(1, len(scores) + 1)
                label = f"{eval_name}_{metric_name}"
                ax.plot(iterations, scores, label=label, color=colors[i], marker='o', markersize=3)
    
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Score')
    ax.set_title('Training History')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig