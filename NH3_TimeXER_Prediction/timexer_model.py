"""
timexer_model.py
TimeXER: Empowering Transformers for Time Series Forecasting with Exogenous Variables
(NeurIPS 2024).

NH3(index 0)를 내생 변수(endogenous), 나머지를 외생 변수(exogenous)로 분리 처리.
NH3 단독(n_features=1)이면 외생 브랜치 없이 패치 Transformer로 동작.
"""

import torch
import torch.nn as nn

SEQ_LEN = 48
PATCH_LEN = 8          # 48 / 8 = 6 patches
N_PATCHES = SEQ_LEN // PATCH_LEN


class _TimeXERLayer(nn.Module):
    """Encoder layer: self-attention on endogenous + cross-attention global→exogenous."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, with_exog: bool):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)

        self.with_exog = with_exog
        if with_exog:
            self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
            self.ln_cross = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, d_model),
        )
        self.ln_ffn = nn.LayerNorm(d_model)

    def forward(
        self,
        x_en: torch.Tensor,           # (B, n_patches+1, d_model)
        x_ex: torch.Tensor | None,    # (B, n_exog, d_model) or None
    ) -> torch.Tensor:
        # Self-attention on all endogenous tokens (patches + global)
        h, _ = self.self_attn(x_en, x_en, x_en)
        x_en = self.ln1(x_en + h)

        # Cross-attention: global token (query) → exogenous tokens (key, value)
        if self.with_exog and x_ex is not None:
            g = x_en[:, -1:, :]                      # (B, 1, d_model) — global token
            h_c, _ = self.cross_attn(g, x_ex, x_ex)
            g = self.ln_cross(g + h_c)               # (B, 1, d_model)
            x_en = torch.cat([x_en[:, :-1, :], g], dim=1)

        # FFN
        x_en = self.ln_ffn(x_en + self.ffn(x_en))
        return x_en


class TimeXERForecast(nn.Module):
    def __init__(
        self,
        n_features: int = 5,
        d_model: int = 64,
        n_layers: int = 2,
        pred_len: int = 1,
        n_heads: int = 4,
        patch_len: int = PATCH_LEN,
        seq_len: int = SEQ_LEN,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.n_patches = seq_len // patch_len
        self.n_exog = n_features - 1   # NH3 제외한 나머지

        # Endogenous: NH3 패치 임베딩
        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.n_patches, d_model)
        )
        self.global_token = nn.Parameter(
            torch.zeros(1, 1, d_model)
        )

        # Exogenous: 각 외생 변수의 시계열 → d_model 토큰
        if self.n_exog > 0:
            self.exog_embed = nn.Linear(seq_len, d_model)
            self.exog_pos = nn.Parameter(
                torch.zeros(1, self.n_exog, d_model)
            )

        ffn_dim = d_model * 2
        self.layers = nn.ModuleList([
            _TimeXERLayer(d_model, n_heads, ffn_dim, with_exog=(self.n_exog > 0))
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, pred_len)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.global_token, std=0.02)
        if self.n_exog > 0:
            nn.init.trunc_normal_(self.exog_pos, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, n_features)   — NH3 is index 0
        Returns:
            (batch, pred_len)
        """
        B = x.size(0)

        # ── Endogenous: NH3 ────────────────────────────
        x_en = x[:, :, 0]                       # (B, seq_len)
        # 비중첩 패치 분할: (B, n_patches, patch_len)
        x_en = x_en.unfold(1, self.patch_len, self.patch_len)
        x_en = self.patch_embed(x_en)            # (B, n_patches, d_model)
        x_en = x_en + self.pos_embed             # positional embedding

        # Global token 추가
        g = self.global_token.expand(B, -1, -1)  # (B, 1, d_model)
        x_en = torch.cat([x_en, g], dim=1)       # (B, n_patches+1, d_model)

        # ── Exogenous ───────────────────────────────────
        x_ex = None
        if self.n_exog > 0:
            x_ex = x[:, :, 1:]                   # (B, seq_len, n_exog)
            x_ex = x_ex.permute(0, 2, 1)         # (B, n_exog, seq_len)
            x_ex = self.exog_embed(x_ex)          # (B, n_exog, d_model)
            x_ex = x_ex + self.exog_pos

        # ── Encoder ─────────────────────────────────────
        for layer in self.layers:
            x_en = layer(x_en, x_ex)

        x_en = self.norm(x_en)

        # Global token(마지막 토큰)으로 예측
        g_out = x_en[:, -1, :]                   # (B, d_model)
        return self.head(g_out)                   # (B, pred_len)
