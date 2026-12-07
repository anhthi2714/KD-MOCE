# contains the train_model() function, which takes a model, train loader, val loader, test loader, 
# and a config (number of epochs, lr, ...) and returns the trained model together with the metrics on val/test, 
# computes the loss, updates the weights, and applies early stopping when the loss stops decreasing to avoid overfitting, 
# and saves the best model based on the val/test metric so it can be reloaded later for model explanation. 
# This function is called in main.py to train the DNN models. 
# Tree models are trained by calling fit() of xgboost or randomforest directly in main.py.

import copy
from typing import Any, Dict, Iterable, List, Optional, Tuple, Sequence

import torch
from torch import nn
import torch.nn.functional as F


def _to_device(x: Any, device: torch.device) -> Any:
    if torch.is_tensor(x):
        return x.to(device)
    return x


def _forward_with_target(
    model: nn.Module,
    batch: Any,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Supports 2 batch formats:
    - ClassicMLP: (x, y)
    - EmbedMLP: (x_num, x_cat, y)
    """
    if not isinstance(batch, (tuple, list)):
        raise ValueError("Batch must be a tuple/list, e.g. (x, y) or (x_num, x_cat, y).")

    if len(batch) == 2:
        x, y = batch
        x = _to_device(x, device)
        y = _to_device(y, device).float().view(-1, 1)
        out = model(x)
        return out, y

    if len(batch) == 3:
        x_num, x_cat, y = batch
        x_num = _to_device(x_num, device)
        x_cat = _to_device(x_cat, device).long()
        y = _to_device(y, device).float().view(-1, 1)
        out = model(x_num, x_cat)
        return out, y

    raise ValueError("Invalid batch. Expected (x, y) or (x_num, x_cat, y).")


class WeightedBCELoss(nn.Module):
    def __init__(self, class_weights: Sequence[float]) -> None:
        super().__init__()
        weight_tensor = torch.as_tensor(class_weights, dtype=torch.float32)
        if weight_tensor.numel() != 2:
            raise ValueError("WeightedBCELoss requires exactly 2 class weights for binary classification.")
        self.register_buffer("class_weights", weight_tensor)

    def forward(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float().view(-1, 1)
        probs = probs.view(-1, 1)
        class_weights = self.class_weights.to(targets.device)
        sample_weights = class_weights[targets.long().view(-1)].view_as(targets)
        losses = F.binary_cross_entropy(probs, targets, reduction="none")
        return (losses * sample_weights).mean()


def set_prediction_threshold(model: nn.Module, threshold: float) -> None:
    model.__dict__["prediction_threshold"] = float(threshold)


def get_prediction_threshold(model: nn.Module, default: float = 0.5) -> float:
    threshold = getattr(model, "prediction_threshold", default)
    try:
        return float(threshold)
    except (TypeError, ValueError):
        return float(default)

def _run_epoch(
    model: nn.Module,
    loader: Iterable,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in loader:
        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            probs, y = _forward_with_target(model, batch, device)
            loss = criterion(probs, y)

            if is_train:
                loss.backward()
                optimizer.step()

        preds = (probs >= 0.5).float()
        total_correct += (preds == y).sum().item()
        total_loss += loss.item() * y.size(0)
        total_samples += y.size(0)

    epoch_loss = total_loss / max(total_samples, 1)
    epoch_acc = total_correct / max(total_samples, 1)
    return epoch_loss, epoch_acc


def train_model(
    model: nn.Module,
    train_loader: Iterable,
    val_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,  # BCE or BCEWithLogits (use BCE if the model outputs sigmoid)
    max_epochs: int = 100,
    patience: int = 10,
    min_delta: float = 0.0,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    """
    Train the model with early stopping on val_loss.

    Returns:
        model: model with the best weights (by val_loss) loaded
        history: dict with train/val loss and acc for each epoch
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    if isinstance(criterion, nn.Module):
        criterion = criterion.to(device)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        train_loss, train_acc = _run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
        )
        val_loss, val_acc = _run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            optimizer=None,
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if verbose:
            print(
                f"Epoch {epoch:03d}/{max_epochs} | "
                f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
            )

        if val_loss < (best_val_loss - min_delta):
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch}. Best val_loss={best_val_loss:.4f}")
                break

    # reload the best weights
    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict(
    model: nn.Module,
    test_loader: Iterable,
    device: Optional[torch.device] = None,
    threshold: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Predict probabilities and labels from test_loader.
    Returns:
      - probs: predicted probabilities (N,)
      - preds: predicted binary labels (N,)
    Supports batches:
      - (x, y) or (x_num, x_cat, y) or (x,)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()

    if threshold is None:
        threshold = get_prediction_threshold(model, default=0.5)

    all_probs: List[torch.Tensor] = []
    all_preds: List[torch.Tensor] = []

    for batch in test_loader:
        if isinstance(batch, (tuple, list)):
            if len(batch) == 1:
                x = _to_device(batch[0], device)
                probs = model(x)
            elif len(batch) == 2:
                # usually (x, y): ignore y when predicting
                x = _to_device(batch[0], device)
                probs = model(x)
            elif len(batch) == 3:
                x_num = _to_device(batch[0], device)
                x_cat = _to_device(batch[1], device).long()
                probs = model(x_num, x_cat)
            else:
                raise ValueError("Invalid test batch.")
        else:
            x = _to_device(batch, device)
            probs = model(x)

        probs = probs.view(-1)
        preds = (probs >= threshold).long()

        all_probs.append(probs.cpu())
        all_preds.append(preds.cpu())

    return torch.cat(all_probs, dim=0), torch.cat(all_preds, dim=0)