"""Tree visualization utilities."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Optional, Dict, Any, Tuple
from matplotlib.figure import Figure

from ..core.tree import Tree, Node


def plot_tree(tree: Tree, feature_names: Optional[list] = None,
             max_depth: Optional[int] = None, figsize: Tuple[int, int] = (12, 8),
             ax: Optional[plt.Axes] = None) -> Figure:
    """Plot a decision tree.
    
    Args:
        tree: Tree to plot
        feature_names: Names of features
        max_depth: Maximum depth to plot
        figsize: Figure size
        ax: Matplotlib axes to plot on
        
    Returns:
        Matplotlib figure
    """
    if tree.root is None:
        raise ValueError("Tree has no root node")
    
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    
    # Compute node positions
    positions = _compute_node_positions(tree.root, max_depth)
    
    # Plot nodes and edges
    _plot_nodes(ax, tree.root, positions, feature_names, max_depth)
    _plot_edges(ax, tree.root, positions, max_depth)
    
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Decision Tree')
    
    plt.tight_layout()
    return fig


def _compute_node_positions(root: Node, max_depth: Optional[int] = None) -> Dict[int, Tuple[float, float]]:
    """Compute positions for tree nodes."""
    positions = {}
    
    def _assign_positions(node: Node, x: float, y: float, width: float, depth: int) -> None:
        if max_depth is not None and depth > max_depth:
            return
        
        positions[node.node_id] = (x, y)
        
        if not node.is_leaf() and node.left_child and node.right_child:
            child_width = width / 2
            _assign_positions(node.left_child, x - child_width/2, y - 0.15, child_width, depth + 1)
            _assign_positions(node.right_child, x + child_width/2, y - 0.15, child_width, depth + 1)
    
    _assign_positions(root, 0.5, 0.9, 1.0, 0)
    return positions


def _plot_nodes(ax: plt.Axes, root: Node, positions: Dict[int, Tuple[float, float]],
               feature_names: Optional[list], max_depth: Optional[int]) -> None:
    """Plot tree nodes."""
    
    def _plot_node(node: Node, depth: int) -> None:
        if max_depth is not None and depth > max_depth:
            return
        
        if node.node_id not in positions:
            return
        
        x, y = positions[node.node_id]
        
        if node.is_leaf():
            # Leaf node
            rect = patches.Rectangle((x-0.04, y-0.02), 0.08, 0.04,
                                   linewidth=1, edgecolor='green', facecolor='lightgreen')
            ax.add_patch(rect)
            
            # Leaf value
            leaf_text = f"Leaf\n{node.leaf_value:.3f}" if node.leaf_value else "Leaf"
            ax.text(x, y, leaf_text, ha='center', va='center', fontsize=8, weight='bold')
        else:
            # Internal node
            rect = patches.Rectangle((x-0.06, y-0.03), 0.12, 0.06,
                                   linewidth=1, edgecolor='blue', facecolor='lightblue')
            ax.add_patch(rect)
            
            # Split condition
            if node.split:
                feature_name = (feature_names[node.split.feature_idx] 
                              if feature_names and node.split.feature_idx < len(feature_names)
                              else f"f{node.split.feature_idx}")
                split_text = f"{feature_name}\n<= {node.split.threshold:.3f}"
                ax.text(x, y, split_text, ha='center', va='center', fontsize=8, weight='bold')
        
        # Recursively plot children
        if not node.is_leaf():
            if node.left_child:
                _plot_node(node.left_child, depth + 1)
            if node.right_child:
                _plot_node(node.right_child, depth + 1)
    
    _plot_node(root, 0)


def _plot_edges(ax: plt.Axes, root: Node, positions: Dict[int, Tuple[float, float]],
               max_depth: Optional[int]) -> None:
    """Plot edges between nodes."""
    
    def _plot_edge(node: Node, depth: int) -> None:
        if max_depth is not None and depth > max_depth:
            return
        
        if node.node_id not in positions:
            return
        
        x, y = positions[node.node_id]
        
        if not node.is_leaf():
            # Draw edges to children
            if node.left_child and node.left_child.node_id in positions:
                child_x, child_y = positions[node.left_child.node_id]
                ax.plot([x, child_x], [y-0.03, child_y+0.03], 'k-', linewidth=1)
                # Add "Yes" label
                mid_x, mid_y = (x + child_x) / 2, (y + child_y) / 2
                ax.text(mid_x - 0.02, mid_y, 'Yes', fontsize=7, ha='center')
                _plot_edge(node.left_child, depth + 1)
            
            if node.right_child and node.right_child.node_id in positions:
                child_x, child_y = positions[node.right_child.node_id]
                ax.plot([x, child_x], [y-0.03, child_y+0.03], 'k-', linewidth=1)
                # Add "No" label
                mid_x, mid_y = (x + child_x) / 2, (y + child_y) / 2
                ax.text(mid_x + 0.02, mid_y, 'No', fontsize=7, ha='center')
                _plot_edge(node.right_child, depth + 1)
    
    _plot_edge(root, 0)


def save_tree_plot(tree: Tree, filepath: str, feature_names: Optional[list] = None,
                  max_depth: Optional[int] = None, figsize: Tuple[int, int] = (12, 8),
                  dpi: int = 300) -> None:
    """Save tree plot to file.
    
    Args:
        tree: Tree to plot
        filepath: Output file path
        feature_names: Names of features
        max_depth: Maximum depth to plot
        figsize: Figure size
        dpi: Resolution for saved image
    """
    fig = plot_tree(tree, feature_names, max_depth, figsize)
    fig.savefig(filepath, dpi=dpi, bbox_inches='tight')
    plt.close(fig)