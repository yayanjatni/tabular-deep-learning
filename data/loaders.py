"""
Tabular dataset loaders for common benchmarks and custom CSV files.
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import LabelEncoder


class TabularDataset:
    """Wrapper for a tabular dataset with train/val/test splits."""

    def __init__(self, X_train, y_train, X_val, y_val, X_test, y_test,
                 numeric_cols, categorical_cols, target_col, task="binary"):
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.X_test = X_test
        self.y_test = y_test
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.target_col = target_col
        self.task = task
        self.n_classes = len(np.unique(y_train)) if task == "multiclass" else 2

    @property
    def n_num_features(self):
        return len(self.numeric_cols) if self.numeric_cols else 0

    @property
    def n_cat_features(self):
        return len(self.categorical_cols) if self.categorical_cols else 0

    def get_cat_cardinalities(self):
        if not self.categorical_cols:
            return []
        cardinalities = []
        for col in self.categorical_cols:
            if col in self.X_train.columns:
                cardinalities.append(int(self.X_train[col].nunique()) + 1)
        return cardinalities


class AdultLoader:
    """Adult Income dataset loader (binary classification)."""

    def __init__(self, test_size=0.2, val_size=0.2, random_state=42):
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state

    def load(self):
        X, y = fetch_openml(name="adult", version=2, return_X_y=True, as_frame=True)

        # Identify column types
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

        # Encode target
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)

        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=self.test_size,
            random_state=self.random_state, stratify=y_encoded
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=self.val_size,
            random_state=self.random_state, stratify=y_train
        )

        return TabularDataset(
            X_train=X_train.reset_index(drop=True),
            y_train=y_train,
            X_val=X_val.reset_index(drop=True),
            y_val=y_val,
            X_test=X_test.reset_index(drop=True),
            y_test=y_test,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            target_col="income",
            task="binary",
        )


class HousingLoader:
    """Kaggle Housing Prices dataset (regression)."""

    def __init__(self, test_size=0.2, val_size=0.15, random_state=42):
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state

    def load(self):
        X, y = fetch_openml(name="house_sales", version=3, return_X_y=True, as_frame=True)

        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y.values, test_size=self.test_size, random_state=self.random_state
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=self.val_size, random_state=self.random_state
        )

        return TabularDataset(
            X_train=X_train.reset_index(drop=True),
            y_train=y_train,
            X_val=X_val.reset_index(drop=True),
            y_val=y_val,
            X_test=X_test.reset_index(drop=True),
            y_test=y_test,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            target_col="price",
            task="regression",
        )


class BankMarketingLoader:
    """Bank Marketing dataset (binary classification)."""

    def __init__(self, test_size=0.2, val_size=0.2, random_state=42):
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state

    def load(self):
        X, y = fetch_openml(name="bank-marketing", version=1, return_X_y=True, as_frame=True)

        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

        le = LabelEncoder()
        y_encoded = le.fit_transform(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=self.test_size,
            random_state=self.random_state, stratify=y_encoded
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=self.val_size,
            random_state=self.random_state, stratify=y_train
        )

        return TabularDataset(
            X_train=X_train.reset_index(drop=True),
            y_train=y_train,
            X_val=X_val.reset_index(drop=True),
            y_val=y_val,
            X_test=X_test.reset_index(drop=True),
            y_test=y_test,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            target_col="y",
            task="binary",
        )


class CustomCSVLoader:
    """Load a custom CSV file with schema specification."""

    def __init__(self, filepath, target_col, numeric_cols=None, categorical_cols=None,
                 test_size=0.2, val_size=0.15, random_state=42):
        self.filepath = filepath
        self.target_col = target_col
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state

    def load(self):
        df = pd.read_csv(self.filepath)

        if self.target_col not in df.columns:
            raise ValueError(f"Target column '{self.target_col}' not found in CSV")

        y = df.pop(self.target_col).values

        # Auto-detect column types if not specified
        if self.numeric_cols is None:
            self.numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if self.categorical_cols is None:
            self.categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

        task = "regression" if y.dtype in [np.float64, np.float32, float] else "binary"

        X_train, X_test, y_train, y_test = train_test_split(
            df, y, test_size=self.test_size, random_state=self.random_state,
            stratify=y if task != "regression" else None
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=self.val_size, random_state=self.random_state,
            stratify=y_train if task != "regression" else None
        )

        return TabularDataset(
            X_train=X_train.reset_index(drop=True),
            y_train=y_train,
            X_val=X_val.reset_index(drop=True),
            y_val=y_val,
            X_test=X_test.reset_index(drop=True),
            y_test=y_test,
            numeric_cols=self.numeric_cols,
            categorical_cols=self.categorical_cols,
            target_col=self.target_col,
            task=task,
        )


def get_dataset(name, **kwargs):
    """Factory function to get a dataset by name."""
    loaders = {
        "adult": AdultLoader,
        "housing": HousingLoader,
        "bank": BankMarketingLoader,
    }
    if name in loaders:
        return loaders[name](**kwargs).load()
    elif name.endswith(".csv"):
        return CustomCSVLoader(filepath=name, **kwargs).load()
    else:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(loaders.keys())}")
