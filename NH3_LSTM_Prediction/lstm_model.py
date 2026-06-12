"""
lstm_model.py
2-layer LSTM 기반 시계열 예측 모델.
"""

import torch
import torch.nn as nn


class LSTMForecast(nn.Module):
    def __init__(
        self,
        n_features: int = 5,
        d_model: int = 64,
        n_layers: int = 2,
        pred_len: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=d_model,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, n_features)
        Returns:
            (batch, pred_len)
        """
        out, _ = self.lstm(x)
        out = self.norm(out[:, -1, :])
        return self.head(out)
