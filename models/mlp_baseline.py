"""
MLP baselines with residual connections, batch normalization, and dropout.
Supports categorical feature embeddings and configurable depth/width.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Residual MLP block with BatchNorm and Dropout."""

    def __init__(self, dim, dropout=0.0, activation="relu"):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.dropout = nn.Dropout(dropout)

        if activation == "relu":
            self.act = nn.ReLU(inplace=True)
        elif activation == "gelu":
            self.act = nn.GELU()
        elif activation == "leaky_relu":
            self.act = nn.LeakyReLU(inplace=True)
        else:
            self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x
        x = self.linear1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.bn2(x)
        x = self.dropout(x)
        return self.act(x + residual)


class MLP(nn.Module):
    """Configurable MLP with categorical embeddings and residual blocks."""

    def __init__(
        self,
        n_num_features=0,
        cat_cardinalities=None,
        cat_embedding_dim=16,
        hidden_dims=None,
        n_classes=2,
        dropout=0.1,
        activation="relu",
        use_residual=True,
    ):
        super().__init__()
        if cat_cardinalities is None:
            cat_cardinalities = []
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]

        self.n_num_features = n_num_features

        # Categorical embeddings
        self.cat_embeddings = nn.ModuleList()
        total_cat_dim = 0
        for cardinality in cat_cardinalities:
            emb_dim = min(cat_embedding_dim, cardinality // 2 + 1)
            emb_dim = max(emb_dim, 2)
            self.cat_embeddings.append(nn.Embedding(cardinality, emb_dim))
            total_cat_dim += emb_dim

        # Input dimension
        input_dim = n_num_features + total_cat_dim

        # Build network
        layers = []
        prev_dim = input_dim
        for i, h_dim in enumerate(hidden_dims):
            if use_residual and prev_dim == h_dim:
                layers.append(ResidualBlock(h_dim, dropout, activation))
            else:
                layers.append(nn.Linear(prev_dim, h_dim))
                layers.append(nn.BatchNorm1d(h_dim))
                if activation == "relu":
                    layers.append(nn.ReLU(inplace=True))
                elif activation == "gelu":
                    layers.append(nn.GELU())
                elif activation == "leaky_relu":
                    layers.append(nn.LeakyReLU(inplace=True))
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim

        self.hidden = nn.Sequential(*layers)
        self.head = nn.Linear(prev_dim, n_classes)

    def forward(self, num_features=None, cat_features=None):
        features = []
        if num_features is not None:
            features.append(num_features)
        if cat_features is not None and len(self.cat_embeddings) > 0:
            cat_embs = []
            for i, emb in enumerate(self.cat_embeddings):
                cat_embs.append(emb(cat_features[:, i]))
            features.append(torch.cat(cat_embs, dim=-1))
        x = torch.cat(features, dim=-1) if len(features) > 1 else features[0]
        x = self.hidden(x)
        return self.head(x)


class ResMLP(MLP):
    """Residual MLP with all hidden layers being residual blocks."""

    def __init__(
        self,
        n_num_features=0,
        cat_cardinalities=None,
        cat_embedding_dim=16,
        hidden_dim=128,
        n_layers=4,
        n_classes=2,
        dropout=0.1,
        activation="relu",
    ):
        hidden_dims = [hidden_dim] * n_layers
        super().__init__(
            n_num_features=n_num_features,
            cat_cardinalities=cat_cardinalities,
            cat_embedding_dim=cat_embedding_dim,
            hidden_dims=hidden_dims,
            n_classes=n_classes,
            dropout=dropout,
            activation=activation,
            use_residual=True,
        )
