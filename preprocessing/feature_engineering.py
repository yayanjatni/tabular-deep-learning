"""
Feature engineering: polynomial features, interactions, target encoding, frequency encoding.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures as SkPoly


class PolynomialFeatures:
    """Generate polynomial features for numerical columns."""

    def __init__(self, degree=2, interaction_only=False, include_bias=False):
        self.degree = degree
        self.interaction_only = interaction_only
        self.include_bias = include_bias
        self.poly = SkPoly(
            degree=degree,
            interaction_only=interaction_only,
            include_bias=include_bias,
        )
        self.fitted = False

    def fit(self, X, numeric_cols):
        if len(numeric_cols) > 0:
            self.poly.fit(X[numeric_cols])
            self.numeric_cols = numeric_cols
            self.fitted = True
        return self

    def transform(self, X):
        if not self.fitted:
            return X
        poly_features = self.poly.transform(X[self.numeric_cols])
        poly_cols = [f"poly_{i}" for i in range(poly_features.shape[1])]
        poly_df = pd.DataFrame(poly_features, columns=poly_cols, index=X.index)
        return pd.concat([X, poly_df], axis=1)


class InteractionFeatures:
    """Create pairwise interaction features."""

    def __init__(self, max_features=100):
        self.max_features = max_features

    def fit(self, X, numeric_cols):
        if len(numeric_cols) >= 2:
            self.numeric_cols = numeric_cols
            self.fitted = True
        return self

    def transform(self, X):
        if not hasattr(self, 'fitted') or not self.fitted:
            return X
        interactions = []
        cols = self.numeric_cols[:self.max_features]
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                col_name = f"{cols[i]}_x_{cols[j]}"
                interactions.append(X[cols[i]] * X[cols[j]])
        if interactions:
            interact_df = pd.DataFrame(np.column_stack(interactions),
                                       columns=[f"interact_{i}" for i in range(len(interactions))],
                                       index=X.index)
            return pd.concat([X, interact_df], axis=1)
        return X


class TargetEncoder:
    """Target encoding for categorical features."""

    def __init__(self, smoothing=10.0, min_samples_leaf=5):
        self.smoothing = smoothing
        self.min_samples_leaf = min_samples_leaf
        self.mappings = {}

    def fit(self, X, y, categorical_cols):
        y = np.asarray(y).ravel()
        self.global_mean = y.mean()

        for col in categorical_cols:
            if col not in X.columns:
                continue
            stats = X[[col]].copy()
            stats['target'] = y
            agg = stats.groupby(col)['target'].agg(['count', 'mean'])
            agg['smoothing'] = 1.0 / (1.0 + np.exp(-(agg['count'] - self.min_samples_leaf) / self.smoothing))
            agg['encoded'] = agg['mean'] * agg['smoothing'] + self.global_mean * (1 - agg['smoothing'])
            self.mappings[col] = agg['encoded'].to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        for col, mapping in self.mappings.items():
            X[col + "_target_enc"] = X[col].map(mapping).fillna(self.global_mean)
        return X


class FrequencyEncoder:
    """Frequency encoding for categorical features."""

    def __init__(self):
        self.freq_maps = {}

    def fit(self, X, categorical_cols):
        for col in categorical_cols:
            if col in X.columns:
                self.freq_maps[col] = X[col].value_counts().to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        for col, freq_map in self.freq_maps.items():
            X[col + "_freq"] = X[col].map(freq_map).fillna(0)
        return X
