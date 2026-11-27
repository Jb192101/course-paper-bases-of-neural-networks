from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, RegressorMixin
from torch.utils.data import DataLoader, TensorDataset

RANDOM_STATE = 42


def _build_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "tanh":
        return nn.Tanh()
    if name == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.01)
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"Неизвестная активация: {name}")


def _build_mlp(
    in_dim: int,
    hidden_dims: list[int],
    activation: str,
    dropout: float,
    batchnorm: bool,
) -> nn.Sequential:
    """Собирает MLP: Linear -> [BatchNorm] -> Activation -> [Dropout] на каждом слое."""
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        if batchnorm:
            layers.append(nn.BatchNorm1d(h))
        layers.append(_build_activation(activation))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


class MLPRegressor(BaseEstimator, RegressorMixin):
    """
    sklearn-совместимая обёртка над PyTorch MLP для регрессии.

    Parameters
    ----------
    hidden_dims : list[int]
        Размеры скрытых слоёв. По умолчанию [128, 64] — простой 2-слойный MLP.
    activation : str
        'relu' | 'gelu' | 'tanh' | 'leaky_relu' | 'silu'.
    dropout : float
        Вероятность dropout на каждом скрытом слое.
    batchnorm : bool
        Использовать ли BatchNorm после Linear.
    lr : float
        Learning rate.
    batch_size : int
        Размер батча.
    n_epochs : int
        Число эпох.
    optimizer : str
        'adam' | 'adamw' | 'sgd'.
    scheduler : str
        'none' | 'cosine' | 'step'.
    weight_decay : float
        L2-регуляризация оптимизатора.
    loss_fn : str
        'mse' | 'huber' | 'l1'.
    patience : int
        Early stopping: сколько эпох терпеть без улучшения val-loss.
    device : str
        'cpu' | 'cuda' | 'auto'.
    random_state : int
    """

    def __init__(
        self,
        hidden_dims: list[int] | None = None,
        activation: str = "relu",
        dropout: float = 0.0,
        batchnorm: bool = False,
        lr: float = 1e-3,
        batch_size: int = 64,
        n_epochs: int = 100,
        optimizer: str = "adam",
        scheduler: str = "none",
        weight_decay: float = 0.0,
        loss_fn: str = "mse",
        patience: int = 15,
        device: str = "auto",
        random_state: int = RANDOM_STATE,
    ):
        self.hidden_dims = hidden_dims
        self.activation = activation
        self.dropout = dropout
        self.batchnorm = batchnorm
        self.lr = lr
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.weight_decay = weight_decay
        self.loss_fn = loss_fn
        self.patience = patience
        self.device = device
        self.random_state = random_state

    def _resolve_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _make_optimizer(self, params):
        name = self.optimizer.lower()
        if name == "adam":
            return torch.optim.Adam(params, lr=self.lr, weight_decay=self.weight_decay)
        if name == "adamw":
            return torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        if name == "sgd":
            return torch.optim.SGD(params, lr=self.lr, momentum=0.9, weight_decay=self.weight_decay)
        raise ValueError(f"Неизвестный оптимизатор: {self.optimizer}")

    def _make_scheduler(self, opt):
        name = self.scheduler.lower()
        if name == "none":
            return None
        if name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.n_epochs)
        if name == "step":
            return torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, self.n_epochs // 3), gamma=0.3)
        raise ValueError(f"Неизвестный scheduler: {self.scheduler}")

    def _make_loss(self):
        name = self.loss_fn.lower()
        if name == "mse":
            return nn.MSELoss()
        if name == "huber":
            return nn.HuberLoss()
        if name == "l1":
            return nn.L1Loss()
        raise ValueError(f"Неизвестная loss_fn: {self.loss_fn}")

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1, 1)

        n = len(X)
        rng = np.random.default_rng(self.random_state)
        idx = rng.permutation(n)
        val_size = max(1, int(0.15 * n))
        val_idx, tr_idx = idx[:val_size], idx[val_size:]

        X_tr = torch.from_numpy(X[tr_idx])
        y_tr = torch.from_numpy(y[tr_idx])
        X_val = torch.from_numpy(X[val_idx]).to(self._resolve_device())
        y_val = torch.from_numpy(y[val_idx]).to(self._resolve_device())

        loader = DataLoader(
            TensorDataset(X_tr, y_tr),
            batch_size=self.batch_size,
            shuffle=True,
        )

        self.device_ = self._resolve_device()
        hidden = self.hidden_dims or [128, 64]
        self.model_ = _build_mlp(
            in_dim=X.shape[1],
            hidden_dims=hidden,
            activation=self.activation,
            dropout=self.dropout,
            batchnorm=self.batchnorm,
        ).to(self.device_)

        opt = self._make_optimizer(self.model_.parameters())
        sched = self._make_scheduler(opt)
        loss_fn = self._make_loss()

        best_val = math.inf
        best_state = copy.deepcopy(self.model_.state_dict())
        epochs_no_improve = 0

        for _ in range(self.n_epochs):
            self.model_.train()
            for xb, yb in loader:
                xb, yb = xb.to(self.device_), yb.to(self.device_)
                opt.zero_grad()
                pred = self.model_(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                opt.step()
            if sched is not None:
                sched.step()

            self.model_.eval()
            with torch.no_grad():
                val_pred = self.model_(X_val)
                val_loss = loss_fn(val_pred, y_val).item()

            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_state = copy.deepcopy(self.model_.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    break

        self.model_.load_state_dict(best_state)
        self.best_val_loss_ = best_val
        return self

    def predict(self, X):
        self.model_.eval()
        X = np.asarray(X, dtype=np.float32)
        with torch.no_grad():
            pred = self.model_(torch.from_numpy(X).to(self.device_))
        return pred.cpu().numpy().ravel()