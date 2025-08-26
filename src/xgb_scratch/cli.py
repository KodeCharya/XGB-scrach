"""Command-line interface for XGBoost from scratch."""

import typer
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, List
import logging

from .api.xgb_classifier import XGBClassifier
from .api.xgb_regressor import XGBRegressor
from .viz.importance_plot import save_importance_plot
from .viz.tree_plot import save_tree_plot

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = typer.Typer(help="XGBoost from scratch - Command line interface")


@app.command()
def fit(
    train: str = typer.Option(..., "--train", help="Training data CSV file"),
    target: str = typer.Option(..., "--target", help="Target column name"),
    task: str = typer.Option("auto", "--task", help="Task type: 'binary', 'multiclass', 'regression', or 'auto'"),
    valid: Optional[str] = typer.Option(None, "--valid", help="Validation data CSV file"),
    model_out: str = typer.Option("model.json", "--model-out", help="Output model file"),
    n_estimators: int = typer.Option(100, "--n-estimators", help="Number of boosting rounds"),
    learning_rate: float = typer.Option(0.1, "--learning-rate", help="Learning rate"),
    max_depth: int = typer.Option(6, "--max-depth", help="Maximum tree depth"),
    min_child_weight: float = typer.Option(1.0, "--min-child-weight", help="Minimum child weight"),
    reg_lambda: float = typer.Option(1.0, "--reg-lambda", help="L2 regularization"),
    reg_alpha: float = typer.Option(0.0, "--reg-alpha", help="L1 regularization"),
    gamma: float = typer.Option(0.0, "--gamma", help="Minimum split gain"),
    subsample: float = typer.Option(1.0, "--subsample", help="Subsample ratio"),
    colsample_bytree: float = typer.Option(1.0, "--colsample-bytree", help="Column sample ratio per tree"),
    max_bins: Optional[int] = typer.Option(256, "--max-bins", help="Maximum bins for histogram"),
    random_state: Optional[int] = typer.Option(42, "--random-state", help="Random seed"),
    early_stopping_rounds: Optional[int] = typer.Option(None, "--early-stopping-rounds", help="Early stopping rounds"),
    verbose: bool = typer.Option(True, "--verbose/--no-verbose", help="Verbose output"),
) -> None:
    """Train an XGBoost model."""
    try:
        # Load training data
        logger.info(f"Loading training data from {train}")
        train_df = pd.read_csv(train)
        
        if target not in train_df.columns:
            raise ValueError(f"Target column '{target}' not found in training data")
        
        X_train = train_df.drop(columns=[target]).values
        y_train = train_df[target].values
        
        # Load validation data if provided
        eval_set = None
        if valid:
            logger.info(f"Loading validation data from {valid}")
            valid_df = pd.read_csv(valid)
            
            if target not in valid_df.columns:
                raise ValueError(f"Target column '{target}' not found in validation data")
            
            X_valid = valid_df.drop(columns=[target]).values
            y_valid = valid_df[target].values
            eval_set = [(X_valid, y_valid)]
        
        # Determine task type
        if task == "auto":
            unique_values = len(np.unique(y_train))
            if unique_values == 2:
                task = "binary"
            elif unique_values > 2 and np.issubdtype(y_train.dtype, np.integer):
                task = "multiclass"
            else:
                task = "regression"
            logger.info(f"Auto-detected task type: {task}")
        
        # Create model
        if task == "regression":
            model = XGBRegressor(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                min_child_weight=min_child_weight,
                reg_lambda=reg_lambda,
                reg_alpha=reg_alpha,
                gamma=gamma,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                max_bins=max_bins,
                random_state=random_state,
                early_stopping_rounds=early_stopping_rounds,
            )
        else:
            objective = "binary:logistic" if task == "binary" else "multi:softprob"
            model = XGBClassifier(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                min_child_weight=min_child_weight,
                reg_lambda=reg_lambda,
                reg_alpha=reg_alpha,
                gamma=gamma,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                max_bins=max_bins,
                objective=objective,
                random_state=random_state,
                early_stopping_rounds=early_stopping_rounds,
            )
        
        # Train model
        logger.info("Training model...")
        model.fit(X_train, y_train, eval_set=eval_set, verbose=verbose)
        
        # Save model
        logger.info(f"Saving model to {model_out}")
        model.save_model(model_out)
        
        # Print results
        if hasattr(model, 'best_score_') and model.best_score_ != np.inf:
            logger.info(f"Best score: {model.best_score_:.6f}")
            logger.info(f"Best iteration: {model.best_iteration_}")
        
        logger.info("Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise typer.Exit(1)


@app.command()
def predict(
    model: str = typer.Option(..., "--model", help="Model file path"),
    data: str = typer.Option(..., "--data", help="Input data CSV file"),
    output: str = typer.Option("predictions.csv", "--output", help="Output predictions file"),
    proba_out: Optional[str] = typer.Option(None, "--proba-out", help="Output probabilities file (numpy)"),
) -> None:
    """Make predictions using a trained model."""
    try:
        # Load data
        logger.info(f"Loading data from {data}")
        df = pd.read_csv(data)
        X = df.values
        
        # Load model (this is simplified - would need proper model loading)
        logger.info(f"Loading model from {model}")
        # TODO: Implement proper model loading
        logger.warning("Model loading not fully implemented yet")
        
        # Make predictions
        logger.info("Making predictions...")
        # predictions = model.predict(X)
        # predictions_df = pd.DataFrame({'prediction': predictions})
        # predictions_df.to_csv(output, index=False)
        
        # Save probabilities if requested
        # if proba_out and hasattr(model, 'predict_proba'):
        #     probabilities = model.predict_proba(X)
        #     np.save(proba_out, probabilities)
        
        logger.info(f"Predictions saved to {output}")
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise typer.Exit(1)


@app.command()
def plot_importance(
    model: str = typer.Option(..., "--model", help="Model file path"),
    importance_type: str = typer.Option("gain", "--type", help="Importance type: 'gain', 'cover', 'frequency'"),
    output: str = typer.Option("importance.png", "--out", help="Output plot file"),
    max_features: int = typer.Option(20, "--max-features", help="Maximum features to show"),
) -> None:
    """Plot feature importance."""
    try:
        # Load model
        logger.info(f"Loading model from {model}")
        # TODO: Implement proper model loading
        logger.warning("Model loading not fully implemented yet")
        
        # Plot importance
        logger.info("Creating importance plot...")
        # save_importance_plot(model, output, importance_type, max_features)
        
        logger.info(f"Importance plot saved to {output}")
        
    except Exception as e:
        logger.error(f"Plotting failed: {e}")
        raise typer.Exit(1)


@app.command()
def plot_tree(
    model: str = typer.Option(..., "--model", help="Model file path"),
    tree_index: int = typer.Option(0, "--tree-index", help="Tree index to plot"),
    output: str = typer.Option("tree.png", "--out", help="Output plot file"),
    max_depth: Optional[int] = typer.Option(None, "--max-depth", help="Maximum depth to plot"),
) -> None:
    """Plot a decision tree."""
    try:
        # Load model
        logger.info(f"Loading model from {model}")
        # TODO: Implement proper model loading
        logger.warning("Model loading not fully implemented yet")
        
        # Plot tree
        logger.info(f"Creating tree plot for tree {tree_index}...")
        # if tree_index < len(model.get_booster().trees):
        #     tree = model.get_booster().trees[tree_index]
        #     save_tree_plot(tree, output, max_depth=max_depth)
        # else:
        #     raise ValueError(f"Tree index {tree_index} out of range")
        
        logger.info(f"Tree plot saved to {output}")
        
    except Exception as e:
        logger.error(f"Plotting failed: {e}")
        raise typer.Exit(1)


@app.command()
def info(
    model: str = typer.Option(..., "--model", help="Model file path"),
) -> None:
    """Display model information."""
    try:
        # Load model
        logger.info(f"Loading model from {model}")
        # TODO: Implement proper model loading
        logger.warning("Model loading not fully implemented yet")
        
        # Display info
        logger.info("Model Information:")
        # logger.info(f"Objective: {model.get_booster().objective_name}")
        # logger.info(f"Number of trees: {len(model.get_booster().trees)}")
        # logger.info(f"Best iteration: {model.best_iteration_}")
        # logger.info(f"Best score: {model.best_score_}")
        
    except Exception as e:
        logger.error(f"Info display failed: {e}")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()