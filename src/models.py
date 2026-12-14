"""Pipeline (preprocessing + model) dan daftar model. Semua model memakai preprocessing yang sama."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import SEED
from .features import FEATURE_SETS, derive_features


def get_models(seed: int = SEED) -> dict:
    """Satu baseline + empat model kandidat dari pendekatan berbeda."""
    return {
        "baseline_dummy": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=3000, random_state=seed),
        "decision_tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                max_features="sqrt", n_jobs=2, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200,
                                                                 early_stopping=False, random_state=seed),
    }


# Ruang pencarian kecil dan beralasan; hanya dipakai pada MODEL TERPILIH.
PARAM_GRIDS = {
    "logistic_regression": {"model__C": [0.01, 0.1, 1.0, 10.0]},
    "decision_tree": {"model__max_depth": [3, 5, 8], "model__min_samples_leaf": [20, 50, 100]},
    "random_forest": {"model__min_samples_leaf": [3, 10, 30], "model__max_features": ["sqrt", 0.5]},
    "hist_gradient_boosting": {"model__learning_rate": [0.03, 0.1],
                               "model__max_leaf_nodes": [8, 31],
                               "model__l2_regularization": [0.0, 1.0]},
}


def build_pipeline(model, feature_set: str) -> Pipeline:
    num, cat = FEATURE_SETS[feature_set]
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)), ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ], remainder="drop")
    return Pipeline([
        ("derive", FunctionTransformer(derive_features, validate=False)),
        ("prep", prep),
        ("model", model),
    ])
