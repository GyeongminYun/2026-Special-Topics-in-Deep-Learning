"""
train.py — NH3_LSTM_Prediction
LSTM 모델 학습. EarlyStopping(patience=20), best model 저장.

체크포인트: results/checkpoints/lstm_B_{combo_id}_pred{pred_len}.pt
"""

import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from lstm_model import LSTMForecast
from config import FEATURE_COMBINATIONS, CONDITION

DATA_DIR    = _ROOT / 'data' / 'processed' / f'condition_{CONDITION}'
RESULTS_DIR = _ROOT / 'results'
CKPT_DIR    = RESULTS_DIR / 'checkpoints'
LOG_DIR     = RESULTS_DIR / 'logs'

MODEL_NAME  = 'lstm'


def get_model(n_features: int, d_model: int = 64, n_layers: int = 2, pred_len: int = 1) -> nn.Module:
    return LSTMForecast(n_features=n_features, d_model=d_model,
                        n_layers=n_layers, pred_len=pred_len)


class EarlyStopping:
    def __init__(self, patience: int = 20, min_delta: float = 1e-6):
        self.patience   = patience
        self.min_delta  = min_delta
        self.counter    = 0
        self.best_loss  = float('inf')
        self._best_state: dict | None = None

    def step(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss   = val_loss
            self._best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter     = 0
            return False
        self.counter += 1
        return self.counter >= self.patience

    def restore_best(self, model: nn.Module) -> None:
        if self._best_state is not None:
            model.load_state_dict(self._best_state)


def train(
    combo_id: str,
    pred_len: int = 1,
    d_model: int = 64,
    n_layers: int = 2,
    batch_size: int = 64,
    lr: float = 1e-3,
    max_epochs: int = 300,
    patience: int = 20,
    device: str | None = None,
) -> tuple[nn.Module, str]:
    """학습 후 (model, checkpoint_path) 반환."""
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    feature_indices = FEATURE_COMBINATIONS[combo_id]['indices']
    n_features      = len(feature_indices)

    X_train = np.load(DATA_DIR / f'X_train_pred{pred_len}.npy')[:, :, feature_indices]
    y_train = np.load(DATA_DIR / f'y_train_pred{pred_len}.npy')
    X_val   = np.load(DATA_DIR / f'X_val_pred{pred_len}.npy')[:, :, feature_indices]
    y_val   = np.load(DATA_DIR / f'y_val_pred{pred_len}.npy')

    def make_loader(X, y, shuffle: bool) -> DataLoader:
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          num_workers=0, pin_memory=(device == 'cuda'))

    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader   = make_loader(X_val,   y_val,   shuffle=False)

    model     = get_model(n_features, d_model, n_layers, pred_len).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    stopper   = EarlyStopping(patience=patience)

    combo_name = FEATURE_COMBINATIONS[combo_id]['name']
    tag        = f'{MODEL_NAME.upper()} | {combo_id}({combo_name}) | pred_len={pred_len} | n_feat={n_features}'
    log_path   = LOG_DIR / f'{MODEL_NAME}_B_{combo_id}_pred{pred_len}.log'

    print(f"\n{'='*70}")
    print(f"[train] {tag}")
    print(f"  Device: {device} | X_train: {X_train.shape} | X_val: {X_val.shape}")
    print(f"{'='*70}")

    with open(log_path, 'w', encoding='utf-8') as log:
        log.write(f'{tag}\n')
        log.write(f'device={device}, batch={batch_size}, lr={lr}, patience={patience}\n\n')

        for epoch in range(1, max_epochs + 1):
            model.train()
            train_loss = 0.0
            for X_b, y_b in train_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                optimizer.zero_grad()
                loss = criterion(model(X_b), y_b)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(X_b)
            train_loss /= len(X_train)

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for X_b, y_b in val_loader:
                    X_b, y_b = X_b.to(device), y_b.to(device)
                    val_loss += criterion(model(X_b), y_b).item() * len(X_b)
            val_loss /= len(X_val)

            line = f'Epoch {epoch:4d} | Train {train_loss:.6f} | Val {val_loss:.6f}'
            if epoch % 20 == 0 or epoch == 1:
                print(line)
            log.write(line + '\n')
            log.flush()

            if stopper.step(val_loss, model):
                print(f'[train] Early stopping at epoch {epoch} (best val: {stopper.best_loss:.6f})')
                break

    stopper.restore_best(model)

    ckpt_path = CKPT_DIR / f'{MODEL_NAME}_B_{combo_id}_pred{pred_len}.pt'
    torch.save(model.state_dict(), ckpt_path)
    print(f'[train] Saved → {ckpt_path}')
    return model, str(ckpt_path)
