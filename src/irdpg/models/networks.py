import torch
from torch import nn


class TemporalEncoder(nn.Module):
    """Shared per-asset temporal encoder: projection -> GRU -> attention."""

    def __init__(self, feature_dim, hidden_size=128, attention_heads=4, dropout=0.1):
        super().__init__()
        if hidden_size % attention_heads != 0:
            raise ValueError("hidden_size 必须能被 attention_heads 整除")
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
        )
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.attention = nn.MultiheadAttention(
            hidden_size, attention_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [batch, assets, sequence, features]
        batch, assets, steps, features = x.shape
        x = x.reshape(batch * assets, steps, features)
        x = self.projection(x)
        sequence, _ = self.gru(x)
        attended, _ = self.attention(sequence, sequence, sequence, need_weights=False)
        encoded = self.norm(sequence[:, -1, :] + self.dropout(attended[:, -1, :]))
        return encoded.reshape(batch, assets, -1)


class PortfolioActor(nn.Module):
    """Produces long-only target weights, with the final slot reserved for cash."""

    def __init__(self, feature_dim, hidden_size=128, attention_heads=4, dropout=0.1):
        super().__init__()
        self.encoder = TemporalEncoder(feature_dim, hidden_size, attention_heads, dropout)
        self.asset_score = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),
        )
        self.cash_score = nn.Parameter(torch.zeros(1))

    def forward(self, state):
        encoded = self.encoder(state)
        scores = self.asset_score(encoded).squeeze(-1)
        cash = self.cash_score.expand(scores.shape[0], 1)
        return torch.softmax(torch.cat([scores, cash], dim=1), dim=1)


class PortfolioCritic(nn.Module):
    """Centralized critic over asset embeddings and proposed portfolio weights."""

    def __init__(self, feature_dim, hidden_size=128, attention_heads=4, dropout=0.1):
        super().__init__()
        self.encoder = TemporalEncoder(feature_dim, hidden_size, attention_heads, dropout)
        self.value = nn.Sequential(
            nn.Linear(hidden_size + 1, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, state, weights):
        encoded = self.encoder(state)
        pooled = encoded.mean(dim=1)
        # cash is included in weights; expose invested exposure to critic
        invested = weights[:, :-1].sum(dim=1, keepdim=True)
        return self.value(torch.cat([pooled, invested], dim=1))
