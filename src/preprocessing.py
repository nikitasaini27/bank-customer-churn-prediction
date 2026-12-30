"""Load the data, split it and build the preprocessor."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (CATEGORICAL_COLS, DATA_FILE, DROP_COLS,
                        RANDOM_STATE, TARGET, TEST_SIZE)
from src.features import add_features


def load_split():
    df = pd.read_csv(DATA_FILE).drop(columns=DROP_COLS)
    df = add_features(df)
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                            random_state=RANDOM_STATE)


def build_preprocessor(X):
    numeric_cols = [c for c in X.columns if c not in CATEGORICAL_COLS]
    return ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"),
         CATEGORICAL_COLS),
    ])


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_split()
    pre = build_preprocessor(X_train)
    print("Train:", pre.fit_transform(X_train).shape)
    print("Test:", pre.transform(X_test).shape)
    print("Churn % train:", round(y_train.mean() * 100, 2))
    print("Churn % test:", round(y_test.mean() * 100, 2))
    print(pd.read_csv(DATA_FILE)["NumOfProducts"].value_counts())