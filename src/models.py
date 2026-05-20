"""
models.py
=========
Model definitions and the factory function ``get_model_specs()``.

Contains:
    TorchMLP              — raw ``nn.Module`` feed-forward network
    TorchMLPRegressor     — scikit-learn-compatible wrapper with early stopping
                            and internal target normalisation
    get_model_specs()     — returns the list of model configs used in
                            ``RandomizedSearchCV`` sweeps
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import trange

from src.config_loader import (
    MLP_EARLY_STOPPING_PATIENCE_DEFAULT,
    MLP_MAX_EPOCHS_DEFAULT,
    N_RANDOM_SEARCH_ITER_MLP,
    N_RANDOM_SEARCH_ITER_TREE,
    RANDOM_STATE,
    TRAIN_BAR,
)
from src.utils import seed_everything

# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


# ---------------------------------------------------------------------------
# PyTorch MLP architecture
# ---------------------------------------------------------------------------

class TorchMLP(nn.Module):
    """
    Fully-connected feed-forward network.

    Parameters
    ----------
    input_dim : int
    hidden_layers : tuple[int, ...]
        Number of units in each hidden layer.
    activation : {"relu", "leaky_relu"}
    dropout : float
    batch_norm : bool
    """

    def __init__(
        self,
        input_dim: int,
        hidden_layers: tuple = (128, 64),
        activation: str = "relu",
        dropout: float = 0.0,
        batch_norm: bool = False,
    ):
        super().__init__()
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for TorchMLP.")

        act_map = {
            "relu":       lambda: nn.ReLU(),
            "leaky_relu": lambda: nn.LeakyReLU(negative_slope=0.01),
        }
        if activation not in act_map:
            raise ValueError(f"Unsupported activation: {activation!r}")
        act_factory = act_map[activation]

        layers: list[nn.Module] = []
        prev = input_dim
        for units in hidden_layers:
            layers.append(nn.Linear(prev, units))
            if batch_norm:
                layers.append(nn.BatchNorm1d(units))
            layers.append(act_factory())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = units
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# scikit-learn wrapper
# ---------------------------------------------------------------------------

class TorchMLPRegressor(BaseEstimator, RegressorMixin):
    """
    sklearn-compatible PyTorch MLP regressor.

    Internally normalises targets (zero-mean, unit-std) and applies
    early stopping on a held-out validation fraction.
    """

    def __init__(
        self,
        hidden_layers=(128, 64),
        activation="relu",
        dropout=0.0,
        batch_norm=False,
        learning_rate=1e-3,
        weight_decay=1e-4,
        batch_size=64,
        max_epochs=MLP_MAX_EPOCHS_DEFAULT,
        patience=MLP_EARLY_STOPPING_PATIENCE_DEFAULT,
        val_fraction=0.15,
        device="auto",
        random_state=RANDOM_STATE,
        verbose=False,
    ):
        self.hidden_layers = hidden_layers
        self.activation = activation
        self.dropout = dropout
        self.batch_norm = batch_norm
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.device = device
        self.random_state = random_state
        self.verbose = verbose

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_device(self):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is not installed.")
        import torch
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    # ------------------------------------------------------------------
    # fit / predict
    # ------------------------------------------------------------------

    def fit(self, X, y):
        import torch
        import torch.nn as nn

        seed_everything(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1)

        # Target normalisation
        self.y_mean_ = float(np.mean(y))
        self.y_std_  = float(np.std(y) + 1e-8)
        y_scaled = (y - self.y_mean_) / self.y_std_

        indices = np.arange(len(X))
        train_idx, val_idx = train_test_split(
            indices,
            test_size=self.val_fraction,
            random_state=self.random_state,
            shuffle=True,
        )

        device = self._resolve_device()
        self.device_ = str(device)
        self.model_ = TorchMLP(
            input_dim=X.shape[1],
            hidden_layers=tuple(self.hidden_layers),
            activation=self.activation,
            dropout=float(self.dropout),
            batch_norm=bool(self.batch_norm),
        ).to(device)

        X_train_t = torch.tensor(X[train_idx], dtype=torch.float32)
        y_train_t = torch.tensor(y_scaled[train_idx], dtype=torch.float32)
        X_val_t   = torch.tensor(X[val_idx], dtype=torch.float32).to(device)
        y_val_t   = torch.tensor(y_scaled[val_idx], dtype=torch.float32).to(device)

        loader = DataLoader(
            TensorDataset(X_train_t, y_train_t),
            batch_size=int(self.batch_size),
            shuffle=True,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=float(self.learning_rate),
            weight_decay=float(self.weight_decay),
        )
        loss_fn = nn.SmoothL1Loss(beta=0.5)

        best_state     = None
        best_val_loss  = np.inf
        bad_epochs     = 0
        self.training_history_: list[dict] = []

        epoch_bar = trange(
            int(self.max_epochs),
            desc=f"MLP {self.activation}",
            position=4,
            leave=False,
            **TRAIN_BAR,
        )

        for epoch in epoch_bar:
            self.model_.train()
            train_losses = []
            for xb, yb in loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(self.model_(xb), yb)
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.detach().cpu().item()))

            self.model_.eval()
            with torch.no_grad():
                val_loss = float(
                    loss_fn(self.model_(X_val_t), y_val_t).detach().cpu().item()
                )

            train_loss = float(np.mean(train_losses))
            self.training_history_.append(
                {"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss}
            )

            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in self.model_.state_dict().items()
                }
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= int(self.patience):
                    break

            if best_state is not None:
                self.model_.load_state_dict(best_state)

            self.n_epochs_     = len(self.training_history_)
            self.best_val_loss_ = float(best_val_loss)

            epoch_bar.set_postfix(
                train=f"{train_loss:.4f}",
                val=f"{val_loss:.4f}",
                best=f"{best_val_loss:.4f}",
                patience=f"{bad_epochs}/{self.patience}",
            )

        return self

    def predict(self, X):
        import torch
        X = np.asarray(X, dtype=np.float32)
        device = torch.device(self.device_)
        self.model_.eval()
        preds = []
        with torch.no_grad():
            for start in range(0, len(X), 4096):
                xb = torch.tensor(X[start: start + 4096], dtype=torch.float32).to(device)
                preds.append(self.model_(xb).detach().cpu().numpy())
        return np.concatenate(preds) * self.y_std_ + self.y_mean_

    def save_torch_bundle(self, path: str) -> None:
        import torch
        bundle = {
            "state_dict":       self.model_.state_dict(),
            "params":           self.get_params(),
            "y_mean":           self.y_mean_,
            "y_std":            self.y_std_,
            "device":           self.device_,
            "training_history": self.training_history_,
        }
        torch.save(bundle, path)


# ---------------------------------------------------------------------------
# Model spec factory
# ---------------------------------------------------------------------------

def get_model_specs() -> List[Dict[str, Any]]:
    """
    Return a list of model configuration dicts consumed by
    ``trainer.train_one_configuration``.

    Each dict contains:
        key       — unique string identifier
        label     — human-readable label
        estimator — unfitted sklearn-compatible estimator
        n_iter    — number of ``RandomizedSearchCV`` iterations
        params    — hyper-parameter search space
    """
    specs: List[Dict[str, Any]] = []

    # XGBoost
    if XGBOOST_AVAILABLE:
        specs.append({
            "key":   "xgboost",
            "label": "XGBoost",
            "estimator": XGBRegressor(
                objective="reg:squarederror",
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                eval_metric="rmse",
            ),
            "n_iter": N_RANDOM_SEARCH_ITER_TREE,
            "params": {
                "regressor__n_estimators":   [100, 200, 400, 700],
                "regressor__max_depth":      [2, 3, 4, 5, 6],
                "regressor__learning_rate":  [0.01, 0.03, 0.05, 0.1],
                "regressor__subsample":      [0.7, 0.85, 1.0],
                "regressor__colsample_bytree": [0.7, 0.85, 1.0],
                "regressor__min_child_weight": [1, 3, 5, 10],
                "regressor__gamma":          [0, 0.01, 0.1],
                "regressor__reg_alpha":      [0, 0.001, 0.01],
                "regressor__reg_lambda":     [0.1, 1.0, 5.0],
            },
        })

    # HistGradientBoosting
    specs.append({
        "key":   "hist_gb",
        "label": "HistGradBoost",
        "estimator": HistGradientBoostingRegressor(
            loss="squared_error",
            random_state=RANDOM_STATE,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=30,
        ),
        "n_iter": N_RANDOM_SEARCH_ITER_TREE,
        "params": {
            "regressor__max_iter":        [100, 200, 400, 700],
            "regressor__learning_rate":   [0.01, 0.03, 0.05, 0.1],
            "regressor__max_leaf_nodes":  [7, 15, 31, 63],
            "regressor__max_depth":       [None, 2, 3, 5, 8],
            "regressor__min_samples_leaf": [5, 10, 20, 40],
            "regressor__l2_regularization": [0.0, 0.001, 0.01, 0.1, 1.0],
        },
    })

    # PyTorch MLPs
    if TORCH_AVAILABLE:
        for activation in ["relu", "leaky_relu"]:
            specs.append({
                "key":   f"mlp_{activation}",
                "label": f"MLP_{activation}",
                "estimator": TorchMLPRegressor(
                    activation=activation,
                    device="auto",
                    random_state=RANDOM_STATE,
                    verbose=False,
                ),
                "n_iter": N_RANDOM_SEARCH_ITER_MLP,
                "params": {
                    "regressor__hidden_layers": [
                        (64, 32), (128, 64), (256, 128),
                        (128, 64, 32), (256, 128, 64),
                    ],
                    "regressor__dropout":       [0.0, 0.05, 0.1, 0.2],
                    "regressor__batch_norm":    [False, True],
                    "regressor__learning_rate": [3e-4, 1e-3, 3e-3],
                    "regressor__weight_decay":  [0.0, 1e-5, 1e-4, 1e-3],
                    "regressor__batch_size":    [32, 64, 128],
                    "regressor__max_epochs":    [MLP_MAX_EPOCHS_DEFAULT],
                    "regressor__patience":      [MLP_EARLY_STOPPING_PATIENCE_DEFAULT],
                },
            })

    return specs
