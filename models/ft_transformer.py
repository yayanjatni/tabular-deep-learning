"""
FT-Transformer — Feature Tokenizer + Transformer for tabular data.
Based on "Revisiting Deep Learning Models for Tabular Data" (Gorishniy et al., 2021).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ReZero(nn.Module):
    """ReZero normalization: learnable scaling of residual connections."""

    def __init__(self, dim):
        super().__init__()
        self.res_weight = nn.Parameter(torch.zeros(1))

    def forward(self, x, residual):
        return x + self.res_weight * residual


class FeatureTokenizer(nn.Module):
    """Tokenizes numerical and categorical features into embeddings."""

    def __init__(
        self,
        numerical_features,
        categorical_features,
        cat_cardinalities,
        d_token,
        bias=True,
    ):
        super().__init__()
        self.numerical_features = numerical_features
        self.categorical_features = categorical_features
        n_num = len(numerical_features)
        n_cat = len(categorical_features)

        # Numerical feature projections
        if n_num > 0:
            self.num_proj = nn.Linear(n_num, n_num * d_token, bias=bias)
        else:
            self.num_proj = None

        # Categorical embeddings
        self.cat_embeddings = nn.ModuleList()
        for cardinality in cat_cardinalities:
            self.cat_embeddings.append(nn.Embedding(cardinality, d_token))

        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        self.n_tokens = 1 + n_num + n_cat  # CLS + numerical + categorical

    def forward(self, num_features, cat_features):
        batch_size = num_features.shape[0] if num_features is not None else cat_features.shape[0]
        device = self.cls_token.device

        tokens = []
        # CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        tokens.append(cls_tokens)

        # Numerical features
        if self.num_proj is not None and num_features is not None:
            num_tokens = self.num_proj(num_features).reshape(batch_size, -1, self.cls_token.shape[-1])
            tokens.append(num_tokens)

        # Categorical features
        if len(self.cat_embeddings) > 0 and cat_features is not None:
            for i, emb in enumerate(self.cat_embeddings):
                cat_tokens = emb(cat_features[:, i])
                tokens.append(cat_tokens.unsqueeze(1))

        return torch.cat(tokens, dim=1)


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention with ReZero."""

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.rezero = ReZero(d_model)
        self.scale = math.sqrt(self.d_head)

    def forward(self, x):
        residual = x
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) / self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, T, D)
        out = self.proj(out)
        out = self.dropout(out)
        out = self.rezero(out, residual)
        return out


class FeedForward(nn.Module):
    """Feed-forward block with ReZero."""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.rezero = ReZero(d_model)
        self.activation = nn.GELU()

    def forward(self, x):
        residual = x
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.dropout(x)
        x = self.rezero(x, residual)
        return x


class TransformerEncoderLayer(nn.Module):
    """Single transformer encoder layer."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, x):
        x = self.attention(x)
        x = self.ff(x)
        return x


class FTTransformer(nn.Module):
    """FT-Transformer for tabular data classification."""

    def __init__(
        self,
        numerical_features=None,
        categorical_features=None,
        cat_cardinalities=None,
        n_classes=2,
        d_token=192,
        n_heads=8,
        n_layers=3,
        d_ff=256,
        dropout=0.1,
    ):
        super().__init__()
        if numerical_features is None:
            numerical_features = []
        if categorical_features is None:
            categorical_features = []
        if cat_cardinalities is None:
            cat_cardinalities = []

        self.tokenizer = FeatureTokenizer(
            numerical_features=numerical_features,
            categorical_features=categorical_features,
            cat_cardinalities=cat_cardinalities,
            d_token=d_token,
        )

        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_token, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.head = nn.Linear(d_token, n_classes)

    def forward(self, num_features=None, cat_features=None):
        x = self.tokenizer(num_features, cat_features)
        for layer in self.encoder_layers:
            x = layer(x)
        # CLS token output
        cls_output = x[:, 0, :]
        return self.head(cls_output)

    def get_attention_weights(self, num_features=None, cat_features=None):
        """Return attention weights for interpretability."""
        x = self.tokenizer(num_features, cat_features)
        attention_weights = []
        for layer in self.encoder_layers:
            if hasattr(layer.attention, 'last_attn'):
                attention_weights.append(layer.attention.last_attn)
        return attention_weights
