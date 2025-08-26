"""Model serialization and deserialization."""

import json
import numpy as np
from typing import Dict, Any, Optional
from pathlib import Path

from .booster import Booster


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder for numpy arrays and types."""
    
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


def save_model(booster: Booster, filepath: str) -> None:
    """Save booster model to JSON file.
    
    Args:
        booster: Trained booster
        filepath: Output file path
    """
    model_dict = {
        "version": "0.1.0",
        "booster": booster.to_dict(),
    }
    
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(model_dict, f, cls=NumpyEncoder, indent=2)


def load_model(filepath: str) -> Booster:
    """Load booster model from JSON file.
    
    Args:
        filepath: Input file path
        
    Returns:
        Loaded booster
    """
    with open(filepath, 'r') as f:
        model_dict = json.load(f)
    
    # Check version compatibility
    version = model_dict.get("version", "0.1.0")
    if version != "0.1.0":
        raise ValueError(f"Unsupported model version: {version}")
    
    # Reconstruct booster
    booster_dict = model_dict["booster"]
    
    booster = Booster(
        objective=booster_dict["objective"],
        n_estimators=booster_dict["n_estimators"],
        learning_rate=booster_dict["learning_rate"],
        max_depth=booster_dict["max_depth"],
        min_child_weight=booster_dict["min_child_weight"],
        reg_lambda=booster_dict["reg_lambda"],
        reg_alpha=booster_dict["reg_alpha"],
        gamma=booster_dict["gamma"],
        subsample=booster_dict["subsample"],
        colsample_bytree=booster_dict["colsample_bytree"],
        colsample_bylevel=booster_dict["colsample_bylevel"],
        colsample_bynode=booster_dict["colsample_bynode"],
        max_bins=booster_dict["max_bins"],
    )
    
    # Set state
    booster.base_score = booster_dict["base_score"]
    booster.num_classes = booster_dict["num_classes"]
    booster.best_iteration = booster_dict["best_iteration"]
    booster.best_score = booster_dict["best_score"]
    booster.evals_result = booster_dict["evals_result"]
    
    # TODO: Reconstruct trees from dictionary
    # This would require implementing tree deserialization
    booster.trees = []  # Placeholder
    
    return booster


def model_to_json(booster: Booster) -> str:
    """Convert booster to JSON string.
    
    Args:
        booster: Trained booster
        
    Returns:
        JSON string
    """
    model_dict = {
        "version": "0.1.0",
        "booster": booster.to_dict(),
    }
    
    return json.dumps(model_dict, cls=NumpyEncoder, indent=2)


def model_from_json(json_str: str) -> Booster:
    """Load booster from JSON string.
    
    Args:
        json_str: JSON string
        
    Returns:
        Loaded booster
    """
    model_dict = json.loads(json_str)
    
    # Check version compatibility
    version = model_dict.get("version", "0.1.0")
    if version != "0.1.0":
        raise ValueError(f"Unsupported model version: {version}")
    
    # Reconstruct booster (similar to load_model)
    booster_dict = model_dict["booster"]
    
    booster = Booster(
        objective=booster_dict["objective"],
        n_estimators=booster_dict["n_estimators"],
        learning_rate=booster_dict["learning_rate"],
        max_depth=booster_dict["max_depth"],
        min_child_weight=booster_dict["min_child_weight"],
        reg_lambda=booster_dict["reg_lambda"],
        reg_alpha=booster_dict["reg_alpha"],
        gamma=booster_dict["gamma"],
        subsample=booster_dict["subsample"],
        colsample_bytree=booster_dict["colsample_bytree"],
        colsample_bylevel=booster_dict["colsample_bylevel"],
        colsample_bynode=booster_dict["colsample_bynode"],
        max_bins=booster_dict["max_bins"],
    )
    
    # Set state
    booster.base_score = booster_dict["base_score"]
    booster.num_classes = booster_dict["num_classes"]
    booster.best_iteration = booster_dict["best_iteration"]
    booster.best_score = booster_dict["best_score"]
    booster.evals_result = booster_dict["evals_result"]
    
    # TODO: Reconstruct trees
    booster.trees = []
    
    return booster