"""
tsmixer_model.py
TSMixer: An All-MLP Architecture for Time Series Forecasting (Google Research, 2023).
Temporal mixing + Feature mixing 블록을 교대로 쌓아 NH3 예측.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _TemporalMixing(nn.Module):
    """시간 축(seq_len)에 걸쳐 공유 Linear 적용. 각 feature 채널 독립 처리."""
    def __init__(self, seq_len: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(seq_len)
        self.linear = nn.Linear(seq_len, seq_len)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, seq_len, n_features)
        h = x.permute(0, 2, 1)        # (B, n_features, seq_len)
        h = self.norm(h)
        h = self.linear(h)             # Linear 적용 (seq_len → seq_len)
        h = F.relu(self.drop(h))
        h = h.permute(0, 2, 1)        # (B, seq_len, n_features)
        return x + h                   # Residual


class _FeatureMixing(nn.Module):
    """feature 축에 걸쳐 2층 MLP 적용. 각 timestep 독립 처리."""
    def __init__(self, n_features: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(n_features)
        self.fc1 = nn.Linear(n_features, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_features)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, seq_len, n_features)
        h = self.norm(x)
        h = self.fc1(h)
        h = F.relu(self.drop(h))
        h = self.fc2(h)
        h = self.drop(h)
        return x + h                   # Residual


class _MixingBlock(nn.Module):
    def __init__(self, seq_len: int, n_features: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.temporal = _TemporalMixing(seq_len, dropout)
        self.feature = _FeatureMixing(n_features, hidden_dim, dropout) if n_features > 1 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.temporal(x)
        if self.feature is not None:
            x = self.feature(x)
        return x


class TSMixerForecast(nn.Module):
    def __init__(
        self,
        n_features: int = 5,
        d_model: int = 64,      # feature mixing 은닉 차원
        n_layers: int = 2,      # MixingBlock 수
        pred_len: int = 1,
        seq_len: int = 48,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features

        self.blocks = nn.ModuleList([
            _MixingBlock(seq_len, n_features, d_model, dropout)
            for _ in range(n_layers)
        ])

        # 시간 축을 pred_len으로 투영 (feature 축별 독립)
        self.temporal_proj = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, n_features)
        Returns:
            (batch, pred_len)  — NH3(index 0) 예측
        """
        for block in self.blocks:
            x = block(x)

        # (B, seq_len, n_features) → (B, n_features, seq_len) → Linear → (B, n_features, pred_len)
        x = x.permute(0, 2, 1)
        x = self.temporal_proj(x)   # (B, n_features, pred_len)

        # NH3는 항상 첫 번째 feature (index 0)
        return x[:, 0, :]           # (B, pred_len)
