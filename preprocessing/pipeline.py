"""
Feature preprocessing pipeline: scaling, encoding, imputation.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.impute import SimpleImputer


class Pipeline:
    """Composable preprocessing pipeline for tabular data."""

    def __init__(self, numeric_strategy="standard", cat_strategy="label",
                 numeric_fill="mean", cat_fill="most_frequent"):
        self.numeric_strategy = numeric_strategy
        self.cat_strategy = cat_strategy
        self.numeric_fill = numeric_fill
        self.cat_fill = cat_fill
        self.fitted = False

    def fit(self, X_train, numeric_cols, categorical_cols):
        # Numeric preprocessing
        if numeric_cols:
            self.num_imputer = SimpleImputer(strategy=self.numeric_fill)
            self.num_imputer.fit(X_train[numeric_cols])

            if self.numeric_strategy == "standard":
                self.num_scaler = StandardScaler()
            elif self.numeric_strategy == "minmax":
                self.num_scaler = MinMaxScaler()
            else:
                raise ValueError(f"Unknown numeric strategy: {self.numeric_strategy}")
            self.num_scaler.fit(self.num_imputer.transform(X_train[numeric_cols]))
        else:
            self.num_imputer = None
            self.num_scaler = None

        # Categorical preprocessing
        self.cat_encoders = {}
        if categorical_cols:
            self.cat_imputer = SimpleImputer(strategy=self.cat_fill, fill_value="missing")
            self.cat_imputer.fit(X_train[categorical_cols])

            imputed_cats = self.cat_imputer.transform(X_train[categorical_cols])
            for i, col in enumerate(categorical_cols):
                le = LabelEncoder()
                le.fit(imputed_cats[:, i])
                self.cat_encoders[col] = le
        else:
            self.cat_imputer = None

        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.fitted = True
        return self

    def transform(self, X, fit=False):
        processed = []

        # Numeric
        if self.numeric_cols:
            num_data = X[self.numeric_cols].copy()
            num_data = self.num_imputer.transform(num_data)
            num_data = self.num_scaler.transform(num_data)
            processed.append(pd.DataFrame(num_data, columns=self.numeric_cols, index=X.index))

        # Categorical
        if self.categorical_cols:
            cat_data = X[self.categorical_cols].copy()
            cat_data = self.cat_imputer.transform(cat_data)
            cat_encoded = []
            for i, col in enumerate(self.categorical_cols):
                encoded = self.cat_encoders[col].transform(cat_data[:, i])
                cat_encoded.append(encoded)
            cat_df = pd.DataFrame(np.column_stack(cat_encoded),
                                  columns=self.categorical_cols, index=X.index)
            processed.append(cat_df)

        if len(processed) == 1:
            return processed[0]
        return pd.concat(processed, axis=1)

    def fit_transform(self, X_train, numeric_cols, categorical_cols):
        self.fit(X_train, numeric_cols, categorical_cols)
        return self.transform(X_train)

    def inverse_transform_numeric(self, X):
        if self.num_scaler is not None and self.numeric_cols:
            inv = self.num_scaler.inverse_transform(X[self.numeric_cols])
            return pd.DataFrame(inv, columns=self.numeric_cols, index=X.index)
        return X


class StandardScalerPipeline(Pipeline):
    """Preprocessing with StandardScaler for numerical and LabelEncoder for categorical."""

    def __init__(self):
        super().__init__(numeric_strategy="standard", cat_strategy="label",
                         numeric_fill="mean", cat_fill="most_frequent")


class MinMaxScalerPipeline(Pipeline):
    """Preprocessing with MinMaxScaler for numerical and LabelEncoder for categorical."""

    def __init__(self):
        super().__init__(numeric_strategy="minmax", cat_strategy="label",
                         numeric_fill="mean", cat_fill="most_frequent")
