from .embed_mlp import EmbedMLP
from .classic_mlp import ClassicMLP
import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Dict, Any
import json
import pickle
from pathlib import Path
import sys
from typing import cast

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def _resolve_best_config_path(dataset: str) -> Path:
    candidates = [
        OUTPUTS_DIR / dataset / "models" / "best_configs.json",  # new layout
        OUTPUTS_DIR / "results" / dataset / "best_configs.json",  # legacy layout (root/outputs)
        PROJECT_ROOT / "src" / "outputs" / "results" / dataset / "best_configs.json",  # legacy layout (src/outputs)
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Best config not found in any of the locations: {candidates}")


def _resolve_model_path(dataset: str, model_file: str) -> Path:
    candidates = [
        OUTPUTS_DIR / dataset / "models" / model_file,  # new layout
        OUTPUTS_DIR / "models" / dataset / model_file,  # legacy layout (root/outputs)
        PROJECT_ROOT / "src" / "outputs" / "models" / dataset / model_file,  # legacy layout (src/outputs)
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Model '{model_file}' not found in any of the locations: {candidates}")


def _load_best_config(dataset: str, model_name: str) -> dict[str, Any]:
    cfg_path = _resolve_best_config_path(dataset)

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg_json = json.load(f)

    model_cfg_obj = cfg_json.get(model_name, {})
    # Compatible with both the new schema (direct config) and the old one (wrapped in best_config)
    best_cfg = model_cfg_obj.get("best_config", model_cfg_obj) if isinstance(model_cfg_obj, dict) else {}
    if not best_cfg:
        raise ValueError(f"best_configs.json has no configuration for {model_name}.")
    return best_cfg

def _load_decision_threshold(dataset_name: str) -> float:
    """Read the optimized decision threshold for embed_mlp from eval_results.json."""
    eval_path = OUTPUTS_DIR / dataset_name / "models" / "eval_results.json"
    if not eval_path.exists():
        # raise an exception if the file does not exist
        raise FileNotFoundError(f"eval_results.json not found at: {eval_path}")
    with open(eval_path, "r", encoding="utf-8") as f:
        eval_json = json.load(f)

    threshold = eval_json.get("embed_mlp", {}).get("best_threshold", 0.5)
    return float(threshold or 0.5)

def load_embed_model(dataset: str, device: torch.device) -> EmbedMLP:
    model_path = _resolve_model_path(dataset, "embed_mlp_best.pkl")

    best_cfg = _load_best_config(dataset, "embed_mlp")

    model = EmbedMLP(
        input_num_dim=int(best_cfg["input_num_dim"]),
        cat_dims=list(best_cfg["cat_dims"]),
        emb_dims=best_cfg.get("emb_dims", None),
        hidden_dims=(int(best_cfg["hidden_h1"]), int(best_cfg["hidden_h2"])),
        dropout=float(best_cfg.get("dropout", 0.3)),
    )

    try:
        state_obj = torch.load(model_path, map_location=device, weights_only=True)  # pyright: ignore[reportUnknownMemberType]
    except TypeError:
        state_obj = torch.load(model_path, map_location=device)  # pyright: ignore[reportUnknownMemberType]

    if not isinstance(state_obj, dict):
        raise ValueError("embed_mlp_best.pkl is not a state_dict as expected.")

    state = cast(dict[str, torch.Tensor], state_obj)

    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def load_classic_model(dataset: str, device: torch.device) -> ClassicMLP:
    model_path = _resolve_model_path(dataset, "classic_mlp_best.pkl")

    best_cfg = _load_best_config(dataset, "classic_mlp")

    model = ClassicMLP(
        input_dim=int(best_cfg["input_dim"]),
        hidden_dims=(int(best_cfg["hidden_h1"]), int(best_cfg["hidden_h2"])),
        dropout=float(best_cfg.get("dropout", 0.3)),
    )

    try:
        state_obj = torch.load(model_path, map_location=device, weights_only=True)  # pyright: ignore[reportUnknownMemberType]
    except TypeError:
        state_obj = torch.load(model_path, map_location=device)  # pyright: ignore[reportUnknownMemberType]

    if not isinstance(state_obj, dict):
        raise ValueError("classic_mlp_best.pkl is not a state_dict as expected.")

    state = cast(dict[str, torch.Tensor], state_obj)

    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def load_xgboost_model(dataset: str) -> Any:
    model_path = _resolve_model_path(dataset, "xgboost_best.pkl")

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return model


def load_random_forest_model(dataset: str) -> Any:
    model_path = _resolve_model_path(dataset, "random_forest_best.pkl")

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return model


def load_model(model_name: str, dataset: str, device: torch.device | None = None) -> Any:
    if model_name == "embed_mlp":
        if device is None:
            raise ValueError("device is required when loading embed_mlp.")
        return load_embed_model(dataset, device)
    if model_name == "classic_mlp":
        if device is None:
            raise ValueError("device is required when loading classic_mlp.")
        return load_classic_model(dataset, device)
    if model_name == "xgboost":
        return load_xgboost_model(dataset)
    if model_name == "random_forest":
        return load_random_forest_model(dataset)
    raise ValueError(f"Model name '{model_name}' is not supported.")

def create_dataloaders(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 64,
    shuffle: bool = False,
) -> DataLoader:
    X_t = torch.from_numpy(X).float()
    y_t = torch.from_numpy(y).long()
    ds = TensorDataset(X_t, y_t)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

def _split_num_cat(X_all: np.ndarray, cat_idxs: list[int]) -> tuple[np.ndarray, np.ndarray]:
    if not cat_idxs:
        return X_all.astype(np.float32), np.zeros((X_all.shape[0], 0), dtype=np.int64)
    x_cat = X_all[:, cat_idxs].astype(np.int64)
    num_idxs = [i for i in range(X_all.shape[1]) if i not in cat_idxs]
    x_num = X_all[:, num_idxs].astype(np.float32)
    return x_num, x_cat

def create_embedding_dataloaders(
    X: np.ndarray,
    y: np.ndarray,
    cat_idxs: list[int],
    batch_size: int = 64,
    shuffle: bool = False,
) -> Dict[str, DataLoader]:
    xnum, xcat = _split_num_cat(X, cat_idxs)

    ds = TensorDataset(
        torch.from_numpy(xnum).float(),
        torch.from_numpy(xcat).long(),
        torch.from_numpy(y).long(),
    )

    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)