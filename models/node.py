"""
NODE — Neural Oblivious Decision Ensembles for tabular data.
Based on "Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data" (Popov et al., 2019).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ObliviousDecisionTree(nn.Module):
    """Differentiable oblivious decision tree."""

    def __init__(self, input_dim, depth=5, output_dim=2, tree_width=2):
        super().__init__()
        self.depth = depth
        self.tree_width = tree_width
        self.output_dim = output_dim

        # Feature selection per level
        self.feature_selector = nn.Linear(input_dim, depth)

        # Decision thresholds per level
        self.thresholds = nn.Parameter(torch.randn(depth, tree_width))

        # Leaf values (2^depth possible leaves)
        n_leaves = 2 ** depth
        self.leaf_values = nn.Parameter(torch.randn(n_leaves, output_dim))

    def forward(self, x):
        batch_size = x.shape[0]

        # Feature selection at each depth level
        # shape: (batch, depth)
        feature_scores = self.feature_selector(x)

        # Decision: soft binarization of feature-threshold comparisons
        # shape: (batch, depth, tree_width)
        decisions = feature_scores.unsqueeze(-1) - self.thresholds.unsqueeze(0)
        decisions = torch.sigmoid(decisions)  # (batch, depth, tree_width)

        # Combine multiple splits per level via max (or mean)
        decisions = decisions.mean(dim=-1)  # (batch, depth)

        # Convert to leaf probabilities via cartesian product
        # Each depth level contributes a binary decision
        # shape: (batch, 2^depth)
        leaf_idx = decisions.new_zeros(batch_size, 1, device=x.device)
        for d in range(self.depth):
            # P(left) = 1 - decision, P(right) = decision
            left_prob = 1 - decisions[:, d:d+1]
            right_prob = decisions[:, d:d+1]
            # Combine: each existing path splits into left and right
            leaf_idx = torch.cat([leaf_idx * left_prob, leaf_idx * right_prob], dim=1)

        # Weighted leaf values
        # shape: (batch, output_dim)
        output = leaf_idx @ self.leaf_values
        return output


class EnsembleLayer(nn.Module):
    """Layer of multiple oblivious decision trees."""

    def __init__(self, input_dim, n_trees=16, depth=5, output_dim=2, tree_width=2):
        super().__init__()
        self.trees = nn.ModuleList([
            ObliviousDecisionTree(input_dim, depth, output_dim // n_trees, tree_width)
            for _ in range(n_trees)
        ])

    def forward(self, x):
        outputs = [tree(x) for tree in self.trees]
        return torch.cat(outputs, dim=-1)


class NODE(nn.Module):
    """Neural Oblivious Decision Ensemble."""

    def __init__(
        self,
        input_dim,
        n_classes=2,
        n_layers=2,
        n_trees=16,
        depth=5,
        tree_width=2,
        hidden_dim=128,
        dropout=0.0,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.n_trees = n_trees
        self.depth = depth

        # Initial projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # Tree ensemble layers
        self.tree_layers = nn.ModuleList()
        for i in range(n_layers):
            self.tree_layers.append(
                EnsembleLayer(hidden_dim, n_trees, depth, hidden_dim, tree_width)
            )

        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        x = self.input_proj(x)
        for layer in self.tree_layers:
            tree_out = layer(x)
            x = x + self.dropout(tree_out)
        return self.head(x)

    def get_feature_importance(self):
        """Aggregate feature importance across all trees and layers."""
        importance = []
        for layer in self.tree_layers:
            for tree in layer.trees:
                # Importance approximated by feature selector weights
                w = tree.feature_selector.weight.abs().mean(dim=0)
                importance.append(w)
        if importance:
            return torch.stack(importance).mean(dim=0)
        return None
