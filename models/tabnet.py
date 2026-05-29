"""
TabNet — Sparse attention-based feature selection for tabular data.
Based on "TabNet: Attentive Interpretable Tabular Learning" (Arik & Pfister, 2019).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def sparsemax(logits, dim=-1):
    """Sparsemax activation: sparse alternative to softmax."""
    sorted_logits, _ = torch.sort(logits, descending=True, dim=dim)
    cumsum = torch.cumsum(sorted_logits, dim=dim)
    arange = torch.arange(1, sorted_logits.size(dim) + 1, device=logits.device, dtype=logits.dtype)
    k = arange.unsqueeze(0) if dim == -1 else arange.unsqueeze(-1)
    support = (cumsum - 1) / k
    is_valid = sorted_logits > support
    k_valid = is_valid.sum(dim=dim, keepdim=True)
    tau = (cumsum.gather(dim, (k_valid - 1).clamp(min=0)) - 1) / k_valid.clamp(min=1)
    out = (logits - tau).clamp(min=0)
    return out


class GhostBatchNorm(nn.Module):
    """Ghost batch normalization: virtual batch size for small batches."""

    def __init__(self, num_features, virtual_batch_size=128, momentum=0.01):
        super().__init__()
        self.virtual_batch_size = virtual_batch_size
        self.bn = nn.BatchNorm1d(num_features, momentum=momentum)

    def forward(self, x):
        chunks = x.chunk(int(np.ceil(x.shape[0] / self.virtual_batch_size)), dim=0)
        res = [self.bn(chunk) for chunk in chunks]
        return torch.cat(res, dim=0)


class GLUBlock(nn.Module):
    """Gated Linear Unit block for feature transformation."""

    def __init__(self, input_dim, output_dim, ghost_bn=True):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim * 2)
        self.bn = GhostBatchNorm(output_dim * 2) if ghost_bn else nn.BatchNorm1d(output_dim * 2)

    def forward(self, x):
        x = self.bn(self.fc(x))
        x = F.glu(x, dim=-1)
        return x


class FeatureTransformer(nn.Module):
    """Shared feature transformer block."""

    def __init__(self, input_dim, output_dim, n_shared=2, n_independent=2, ghost_bn=True):
        super().__init__()
        self.shared = nn.ModuleList([
            GLUBlock(output_dim, output_dim, ghost_bn) for _ in range(n_shared)
        ])
        self.independent = nn.ModuleList([
            GLUBlock(input_dim if i == 0 else output_dim, output_dim, ghost_bn)
            for i in range(n_independent)
        ])
        self.skip = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()

    def forward(self, x):
        # Independent first
        out = x
        for block in self.independent:
            out = block(out)
        # Shared
        for block in self.shared:
            out = out + block(out)
        return out + self.skip(x)


class AttentiveTransformer(nn.Module):
    """Attentive transformer for sparse feature selection."""

    def __init__(self, input_dim, output_dim, ghost_bn=True):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        self.bn = GhostBatchNorm(output_dim) if ghost_bn else nn.BatchNorm1d(output_dim)

    def forward(self, x, prior):
        x = self.bn(self.fc(x))
        x = sparsemax(x, dim=-1) * prior
        return x


class TabNetEncoder(nn.Module):
    """TabNet encoder with multiple decision steps."""

    def __init__(
        self,
        input_dim,
        output_dim,
        n_d=64,
        n_a=64,
        n_steps=5,
        gamma=1.3,
        n_shared=2,
        n_independent=2,
        ghost_bn=True,
        virtual_batch_size=128,
        momentum=0.02,
    ):
        super().__init__()
        self.n_steps = n_steps
        self.n_d = n_d
        self.n_a = n_a
        self.gamma = gamma

        # Feature transformer parameters (shared across steps)
        self.feature_transform = FeatureTransformer(
            input_dim, n_d + n_a, n_shared, n_independent, ghost_bn
        )
        # Attentive transformers (one per step)
        self.attentive = nn.ModuleList([
            AttentiveTransformer(n_a, input_dim, ghost_bn) for _ in range(n_steps)
        ])
        # Feature transformers for each decision step
        self.decision_transform = nn.ModuleList([
            FeatureTransformer(input_dim, n_d + n_a, n_shared, n_independent, ghost_bn)
            for _ in range(n_steps)
        ])

        # Final classification layer
        self.final_fc = nn.Linear(n_d, output_dim)

        # Learnable scale factor
        self.coef = nn.Parameter(torch.zeros(1, n_steps))

    def forward(self, x):
        batch_size = x.shape[0]
        prior = torch.ones(batch_size, x.shape[1], device=x.device)

        # Aggregated features
        aggregated_mask = torch.zeros(batch_size, x.shape[1], device=x.device)
        aggregated_features = torch.zeros(batch_size, self.n_d, device=x.device)

        # Track attention sparsity for entropy regularization
        entropies = []

        for step in range(self.n_steps):
            # Attentive transformer
            mask = self.attentive[step](prior, prior)
            # Masked features
            masked_x = x * mask
            # Feature transformer
            step_features = self.decision_transform[step](masked_x)
            d, a = step_features[:, :self.n_d], step_features[:, self.n_d:]
            # Update aggregated
            aggregated_features += d
            aggregated_mask += mask
            # Update prior
            prior = prior * (self.gamma - mask)
            # Entropy for sparsity regularization
            mask_soft = mask / (mask.sum(dim=-1, keepdim=True) + 1e-10)
            entropy = -(mask_soft * torch.log(mask_soft + 1e-10)).sum(dim=-1).mean()
            entropies.append(entropy)

        output = self.final_fc(aggregated_features)

        return output, aggregated_mask, entropies


class TabNet(nn.Module):
    """TabNet model for tabular data classification."""

    def __init__(
        self,
        input_dim,
        output_dim,
        n_d=64,
        n_a=64,
        n_steps=5,
        gamma=1.3,
        cat_emb_dim=None,
        cat_idxs=None,
        n_shared=2,
        n_independent=2,
        ghost_bn=True,
        virtual_batch_size=128,
        momentum=0.02,
        lambda_sparse=1e-3,
    ):
        super().__init__()
        self.encoder = TabNetEncoder(
            input_dim=input_dim,
            output_dim=output_dim,
            n_d=n_d,
            n_a=n_a,
            n_steps=n_steps,
            gamma=gamma,
            n_shared=n_shared,
            n_independent=n_independent,
            ghost_bn=ghost_bn,
            virtual_batch_size=virtual_batch_size,
            momentum=momentum,
        )
        self.lambda_sparse = lambda_sparse

    def forward(self, x):
        output, mask, entropies = self.encoder(x)
        return output

    def get_loss(self, x, y, criterion):
        output, mask, entropies = self.encoder(x)
        task_loss = criterion(output, y)
        # Entropy regularization for sparsity
        entropy_loss = -torch.stack(entropies).mean()
        return task_loss + self.lambda_sparse * entropy_loss, output
