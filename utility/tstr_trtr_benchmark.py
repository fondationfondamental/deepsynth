"""
TSTR vs TRTR benchmark: utility of synthetic FACE-BD-style data for
predicting functioning (FAST total + sub-scores).

WHAT THIS DOES
--------------
Train-on-Synthetic-Test-on-Real (TSTR) vs Train-on-Real-Test-on-Real (TRTR)
is the standard "utility" evaluation for synthetic tabular health data (as
opposed to fidelity metrics like marginal-distribution similarity, or the
paper-replication logs you already have for Olie 2015 / Etain 2017). The
question it answers is narrower and more practical than "does synthetic
data look statistically like real data?": it asks "if I train a model on
synthetic data instead of real data, how much worse does it perform on
real patients?" A small TRTR-TSTR gap means the synthetic data preserves
enough of the real predictive structure to be useful as a training-data
substitute or augmentation source; a large gap (or a sign flip in feature
importance / PCA structure) means it doesn't, even if marginal
distributions matched fine.

Targets (regression unless noted):
    fast_autonomy, fast_occupational, fast_cognitive, fast_financial,
    fast_interpersonal, fast_leisure, fast_total   (all continuous, 0-max)
    fast_impairment (binary, derived: fast_total > IMPAIRMENT_THRESHOLD,
    the clinical cutoff used in the FAST validation paper and in Etain 2017)

Predictors: demographic + clinical + neuropsychological variables (NOT
including any FAST component, to avoid predicting FAST from FAST).

Models:
    - ridge / logistic_regression : linear baseline
    - random_forest               : sklearn RandomForest(Regressor|Classifier)
    - xgboost                     : XGBoost (skipped with a warning if the
                                     `xgboost` package isn't installed)
    - mlp                         : sklearn MLP (a real, small feed-forward
                                     neural net - the "DL" baseline that
                                     needs no extra install)
    - ft_transformer              : a compact FT-Transformer (Gorishniy et
                                     al. 2021, feature-tokenizer + standard
                                     transformer encoder + CLS token), the
                                     "something newer" architecture. Needs
                                     PyTorch; skipped with a clear message if
                                     `torch` isn't importable. NOTE: this
                                     model was written and reviewed but could
                                     NOT be executed in the sandbox used to
                                     build this script (torch failed to
                                     install: "No space left on device") -
                                     test it on your own machine before
                                     trusting its numbers; every other model
                                     in this file WAS run end-to-end on
                                     synthetic test data.

Fair-comparison safeguard: TSTR and TRTR training sets are subsampled to
the same size (the smaller of the two) before fitting, so a gap reflects
data QUALITY, not one dataset simply being bigger. Same real held-out test
set is used for every model/target, and is never touched by any synthetic
data or by TRTR/TSTR training in any form.

Bonus checks tied to the same "does the synthetic data teach the same
lessons as the real data" question, but NOT part of the TSTR/TRTR loop
itself:
    - compare_pca()            : do the same variables explain variance in
                                  real vs. synthetic data (your request)?
    - feature importance overlap (for linear/tree models): do real- and
      synthetic-trained models agree on WHICH variables drive the
      prediction, not just how well they predict?

Dependencies: pandas, numpy, scipy, scikit-learn (required)
              xgboost (optional, xgboost model skipped otherwise)
              torch   (optional, ft_transformer model skipped otherwise)
    pip install pandas numpy scipy scikit-learn --break-system-packages
    pip install xgboost --break-system-packages   # optional
    pip install torch --break-system-packages     # optional, large download
"""

from __future__ import annotations

import pickle
import time
import warnings
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
warnings.filterwarnings("always", category=UserWarning)

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


# --------------------------------------------------------------------------- #
# 0. Configuration
# --------------------------------------------------------------------------- #

NUMERIC_PREDICTORS = [
    "age", "bmi", "education_level", "age_at_onset", "n_lifetime_hospitalizations",
    "madrs_total", "ymrs_total", "qids_sr", "altman", "stai", "mars_total",
    "ctq_physical_abuse", "ctq_emotional_neglect", "ctq_physical_neglect",
    "ctq_sexual_abuse", "ctq_emotional_abuse", "ctq_total",
    "tmt_a_time", "tmt_b_time", "cvlt_listA_total", "cvlt_short_free",
    "cvlt_delayed_free", "fluency_letter", "fluency_category",
    "wais_processing_speed_index",
]
CATEGORICAL_PREDICTORS = ["centre", "gender", "bd_diagnosis", "suicide_attempt_history"]

FAST_PRIMARY_TARGET = "fast_total"
FAST_SUBSCORE_TARGETS = [
    "fast_autonomy", "fast_occupational", "fast_cognitive", "fast_financial",
    "fast_interpersonal", "fast_leisure",
]
# The sub-scores are NOT independent evidence from the total: fast_total IS
# their sum, so they're mechanically correlated with it (and with each
# other, since they share underlying clinical drivers). Treat a "gap" that
# shows up on several sub-scores as ONE underlying signal repeated several
# times, not several independent findings - see build_tstr_trtr_log()'s
# summary section, which reports fast_total as the headline result and the
# sub-scores as supporting/diagnostic detail (useful for spotting WHICH
# functional domain the generator gets wrong, even when it gets the total
# right - but not to be double-counted as extra "gaps" in the overall verdict).
INCLUDE_SUBSCORES = True   # set False to only benchmark fast_total + fast_impairment (faster run)

IMPAIRMENT_TARGET = "fast_impairment"
IMPAIRMENT_THRESHOLD = 12   # FAST total > 12 = functional impairment (Rosa et al. 2007 / Etain 2017)

SUICIDE_SEVERITY_TARGET = "suicide_severity_group"   # non_SA / non_severe_SA / severe_SA,
                          # 3-class - same derivation as olie_2015_analysis.py's `group`
                          # variable (isf05: any suicide attempt; isf09: severe attempt /
                          # ICU admission). A genuinely different construct from FAST: not
                          # mechanically driven by the mood-severity axis (MADRS/QIDS-SR)
                          # that dominates FAST prediction, so it tests a different part
                          # of the synthetic data's structure. NOTE: suicide_attempt_history
                          # (a CATEGORICAL_PREDICTORS entry) is derived from the SAME raw
                          # isf05/isf09 columns and is therefore excluded from the predictor
                          # set specifically for this target (see EXTRA_EXCLUDED_PREDICTORS
                          # below) - keeping it would leak the non_SA vs. any-attempt split
                          # of the label directly into a predictor, which the generic
                          # "exclude the target itself" safeguard in
                          # run_tstr_trtr_for_target does not catch on its own (it's a
                          # different column, just derived from the same source data).
EXTRA_EXCLUDED_PREDICTORS = {
    SUICIDE_SEVERITY_TARGET: ["suicide_attempt_history"],
}

TEST_SIZE = 0.3
RANDOM_STATE = 42
MATCH_TRAIN_SIZE = True   # subsample the bigger of {real_train, synth_train} down
                          # to the smaller, so TSTR vs TRTR isn't confounded by N

# Flags for "gap worth looking at" - purely a reporting heuristic, not a
# statistical test; tune to taste.
REGRESSION_R2_GAP_FLAG = 0.15
CLASSIFICATION_AUC_GAP_FLAG = 0.05

PCA_N_COMPONENTS = 5
PCA_TOP_K_LOADINGS = 5


# --------------------------------------------------------------------------- #
# 0bis. Raw BP export -> canonical column names (self-contained, mirrors the
# conventions used in olie_2015_analysis.py / etain2017_analysis.py so the
# same prepared DataFrame can in principle be reused across all three
# scripts - see those files for the fuller derivation logic, e.g. the
# suicide-attempt-history isf05/isf09 handling reproduced here verbatim).
# --------------------------------------------------------------------------- #

BP_RAW_TO_CANONICAL = {
    "siteid": "centre", "sex": "gender", "age": "age", "edulevel": "education_level",
    "arm": "bd_diagnosis", "bmi": "bmi",
    "agedebutpremier_episode": "age_at_onset",
    "nboccur_hospitalisation": "n_lifetime_hospitalizations",
    "madrs_": "madrs_total", "ymrs_": "ymrs_total",
    "qidsr120": "qids_sr", "altman_": "altman", "staya": "stai", "mars_": "mars_total",
    "ctq29": "ctq_physical_abuse", "ctq31": "ctq_emotional_neglect",
    "ctq33": "ctq_physical_neglect", "ctq35": "ctq_sexual_abuse",
    "ctq37": "ctq_emotional_abuse", "ctq39": "ctq_total",
    "tmta01_": "tmt_a_time", "tmtb01_": "tmt_b_time",
    "cvlt06_": "cvlt_listA_total", "cvlt08_": "cvlt_short_free", "cvlt10_": "cvlt_delayed_free",
    "fv01_": "fluency_letter", "fv12_": "fluency_category",
    "ivt01_w": "wais_processing_speed_index",
    "fast25": "fast_autonomy", "fast26": "fast_occupational", "fast27": "fast_cognitive",
    "fast28": "fast_financial", "fast29": "fast_interpersonal", "fast30": "fast_leisure",
    "fast_": "fast_total",
}


def _isf_label(series: "pd.Series | None", code_to_label: dict) -> pd.Series:
    """Same isf05/isf09 normalization used in the companion scripts: handles
    both integer-coded and text-labeled versions of the BP export."""
    if series is None:
        return pd.Series(dtype=object)
    non_null = series.dropna()
    is_numeric_coded = len(non_null) > 0 and pd.to_numeric(non_null, errors="coerce").notna().all()
    if is_numeric_coded:
        codes = pd.to_numeric(series, errors="coerce")
        return codes.map(code_to_label)
    return series.astype(str).str.strip().str.lower().where(series.notna())


def load_quantile_transformers(path: str) -> dict:
    """Loads the pickled {column_name: fitted sklearn.QuantileTransformer}
    dict produced by your deepsynth preprocessing pipeline."""
    with open(path, "rb") as f:
        return pickle.load(f)


def inverse_quantile_transform_columns(
    df: pd.DataFrame, quantile_transformers: dict, columns: Sequence[str],
) -> pd.DataFrame:
    """
    Inverts a fitted sklearn QuantileTransformer(output_distribution=
    "normal") for the given columns, turning quantile-transformed (roughly
    standard-normal) values back onto the original clinical scale.

    This is an EXACT inverse (via qt.inverse_transform), not an
    approximation - a mean/std z-score reconstruction would NOT work here,
    because QuantileTransformer is a nonlinear, rank-based map, not an
    affine one. The one thing that can't be recovered is whatever got
    clipped to the 2nd/98th percentile before the transformer was fit (see
    your preprocessing script): inverse_transform() can only return values
    within that clipped range, never the original extremes beyond it. This
    matters little for a mid-distribution clinical cutoff like FAST>12, but
    keep it in mind if you inspect extreme values afterwards.
    """
    out = df.copy()
    missing = [c for c in columns if c not in quantile_transformers]
    if missing:
        warnings.warn(
            f"No fitted QuantileTransformer found for {missing} - left as-is "
            "(still on the quantile-transformed scale). Check "
            "quantile_transformers.keys() from your pickle for the exact "
            "column names your preprocessing script used.",
            stacklevel=2,
        )
    for col in columns:
        if col not in quantile_transformers or col not in out.columns:
            continue
        qt = quantile_transformers[col]
        values = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=np.float64)
        mask = ~np.isnan(values)
        if mask.sum() == 0:
            continue
        inverted = np.full_like(values, np.nan)
        inverted[mask] = qt.inverse_transform(values[mask].reshape(-1, 1)).flatten()
        out[col] = inverted
    return out


def prepare_bp_dataframe(raw: pd.DataFrame, quantile_transformers: Optional[dict] = None) -> pd.DataFrame:
    """Rename raw BP columns to canonical names and derive suicide_attempt_history
    and fast_impairment. See BP_RAW_TO_CANONICAL / IMPAIRMENT_THRESHOLD above.

    If `quantile_transformers` is given (the pickle produced by your
    deepsynth preprocessing, {raw_column_name: fitted QuantileTransformer}),
    every raw column present in BOTH `raw` and that dict is inverse-
    transformed back onto its original clinical scale BEFORE anything else
    happens - this is required for IMPAIRMENT_THRESHOLD (and any other
    absolute clinical cutoff) to mean what it's supposed to mean. Without
    it, if your CSV is already in quantile-transformed space, fast_total
    silently isn't on a 0-72 scale anymore and every threshold-based
    variable derived from it is meaningless.
    """
    raw = raw.copy()
    if quantile_transformers is not None:
        cols_to_invert = [c for c in raw.columns if c in quantile_transformers]
        if cols_to_invert:
            raw = inverse_quantile_transform_columns(raw, quantile_transformers, cols_to_invert)
        else:
            warnings.warn(
                "quantile_transformers was provided but none of its keys matched "
                "column names in this CSV - no inversion applied. Check "
                "quantile_transformers.keys() vs. this file's column names.",
                stacklevel=2,
            )

    df = raw.rename(columns=BP_RAW_TO_CANONICAL).copy()

    for col in ("centre", "gender", "bd_diagnosis"):
        if col in df.columns:
            df[col] = df[col].astype("category")

    isf05 = _isf_label(raw.get("isf05"), {0: "non", 1: "oui"})
    isf09 = _isf_label(raw.get("isf09"), {0: "ne sais pas", 1: "non", 2: "oui"})
    df["suicide_attempt_history"] = ((isf05 == "oui") | (isf09 == "oui")).astype("category")

    # suicide_severity_group: non_SA / non_severe_SA / severe_SA - same
    # derivation as olie_2015_analysis.py's `group` variable. isf09="ne
    # sais pas" (unknown severity) is left as NaN (excluded), matching
    # that script's documented assumption - see its prepare_bp_dataframe()
    # docstring for the caveat that this exclusion rule isn't verified
    # against the FACE-BD codebook.
    isf09_known = isf09.where(isf09 != "ne sais pas", np.nan)
    severity_group = pd.Series(np.nan, index=raw.index, dtype=object)
    severity_group[isf05 == "non"] = "non_SA"
    severity_group[(isf05 == "oui") & (isf09_known == "non")] = "non_severe_SA"
    severity_group[isf09_known == "oui"] = "severe_SA"
    df[SUICIDE_SEVERITY_TARGET] = severity_group.astype("category")

    if "fast_total" in df.columns:
        # BUGFIX: `NaN > threshold` evaluates to False in pandas, not NaN -
        # so rows with a missing fast_total used to get silently labeled
        # "not impaired" (0.0) instead of being excluded. That inflates N
        # for the classification target relative to the regression targets
        # and can badly distort (or degenerate) the class balance. Compute
        # explicitly through a numeric series so missingness is preserved.
        fast_total_numeric = pd.to_numeric(df["fast_total"], errors="coerce")
        df[IMPAIRMENT_TARGET] = np.where(
            fast_total_numeric.notna(),
            (fast_total_numeric > IMPAIRMENT_THRESHOLD).astype(float),
            np.nan,
        )

    return df


# --------------------------------------------------------------------------- #
# 1. Preprocessing pipeline
# --------------------------------------------------------------------------- #

def build_preprocessor(numeric_vars: Sequence[str], categorical_vars: Sequence[str]) -> ColumnTransformer:
    """Median-impute + standardize numeric vars; mode-impute + one-hot
    encode categorical vars (unseen categories at transform time are
    ignored, e.g. a centre present in one dataset but not the other)."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, list(numeric_vars)),
        ("cat", categorical_pipe, list(categorical_vars)),
    ])


def get_feature_group_mapping(preprocessor: ColumnTransformer,
                               numeric_vars: Sequence[str],
                               categorical_vars: Sequence[str]) -> list[str]:
    """Maps each column of the transformed feature matrix back to its
    original variable name (one-hot columns from the same categorical
    variable all map back to that variable), for feature-importance
    aggregation. Must be called on an ALREADY-FITTED preprocessor."""
    groups = list(numeric_vars)
    onehot = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    for var, cats in zip(categorical_vars, onehot.categories_):
        groups.extend([var] * len(cats))
    return groups


# --------------------------------------------------------------------------- #
# 2. FT-Transformer (optional, requires torch) - "something newer"
# --------------------------------------------------------------------------- #
#
# Compact implementation of an FT-Transformer (Gorishniy et al., "Revisiting
# Deep Learning Models for Tabular Data", NeurIPS 2021): each of the already
# preprocessed (imputed/scaled/one-hot) input columns is treated as one
# scalar "feature", tokenized into a d_token-dim embedding via a learned
# per-feature weight+bias, a CLS token is prepended, the sequence goes
# through a standard nn.TransformerEncoder, and the CLS token's output is
# read out through a linear head. This is a self-contained scikit-learn-style
# wrapper (fit/predict/predict_proba) so it slots into the same evaluation
# loop as the other models.
#
# NOT EXECUTED in the environment this script was built in (torch failed to
# install: "No space left on device") - the class below was written
# carefully and is standard/well-tested architecture, but you should smoke-
# test it (e.g. `model.fit(X[:50], y[:50]); model.predict(X[:10])`) on your
# own machine before trusting its benchmark numbers, unlike every other
# model in this file which WAS run end-to-end during development.

if TORCH_AVAILABLE:

    class _FTTransformerCore(nn.Module):
        def __init__(self, n_features: int, d_token: int = 32, n_heads: int = 4,
                     n_layers: int = 2, dropout: float = 0.1, out_dim: int = 1):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(n_features, d_token) * 0.02)
            self.bias = nn.Parameter(torch.zeros(n_features, d_token))
            self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_token, nhead=n_heads, dim_feedforward=d_token * 4,
                dropout=dropout, batch_first=True, activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
            self.norm = nn.LayerNorm(d_token)
            self.head = nn.Linear(d_token, out_dim)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            # x: (batch, n_features) -> tokens: (batch, n_features, d_token)
            tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
            cls = self.cls_token.expand(x.shape[0], -1, -1)
            seq = torch.cat([cls, tokens], dim=1)
            enc = self.encoder(seq)
            return self.head(self.norm(enc[:, 0]))

    class FTTransformerSKLearn:
        """Minimal sklearn-style wrapper (fit/predict/predict_proba) around
        _FTTransformerCore, for regression or classification (binary OR
        multi-class, unified via softmax/CrossEntropyLoss - a binary
        problem is just the n_classes=2 case, no special-casing needed)."""

        def __init__(self, task: str = "regression", classes: Optional[Sequence] = None,
                     d_token: int = 32, n_heads: int = 4,
                     n_layers: int = 2, dropout: float = 0.1, lr: float = 1e-3,
                     max_epochs: int = 100, batch_size: int = 64, patience: int = 10,
                     random_state: int = RANDOM_STATE):
            self.task = task
            # `classes` fixes the FULL label universe (and therefore the
            # output layer size) upfront for classification, independent of
            # which classes a given training split happens to contain -
            # this is what lets TRTR and TSTR be compared on identical
            # footing even if e.g. the rarest bd_diagnosis category is
            # under-represented (or briefly absent) in one of the two
            # training samples after MATCH_TRAIN_SIZE subsampling.
            self.classes = list(classes) if classes is not None else None
            self.d_token, self.n_heads, self.n_layers, self.dropout = d_token, n_heads, n_layers, dropout
            self.lr, self.max_epochs, self.batch_size, self.patience = lr, max_epochs, batch_size, patience
            self.random_state = random_state
            self.model_: Optional[_FTTransformerCore] = None
            self.classes_: Optional[np.ndarray] = None

        def fit(self, X: np.ndarray, y: np.ndarray):
            torch.manual_seed(self.random_state)
            X = np.asarray(X, dtype=np.float32)

            if self.task == "classification":
                if self.classes is None:
                    raise ValueError("FTTransformerSKLearn(task='classification') requires `classes`.")
                self.classes_ = np.asarray(self.classes)
                class_to_idx = {c: i for i, c in enumerate(self.classes_)}
                y_idx = np.array([class_to_idx[v] for v in y], dtype=np.int64)
                out_dim = len(self.classes_)
                loss_fn = nn.CrossEntropyLoss()
                y_arr = y_idx
                y_dtype = torch.long
            else:
                out_dim = 1
                loss_fn = nn.MSELoss()
                y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)
                y_dtype = torch.float32

            n_val = max(1, int(0.15 * len(X)))
            rng = np.random.default_rng(self.random_state)
            idx = rng.permutation(len(X))
            val_idx, train_idx = idx[:n_val], idx[n_val:]

            X_train = torch.tensor(X[train_idx])
            y_train = torch.tensor(y_arr[train_idx], dtype=y_dtype)
            X_val = torch.tensor(X[val_idx])
            y_val = torch.tensor(y_arr[val_idx], dtype=y_dtype)

            self.model_ = _FTTransformerCore(
                n_features=X.shape[1], d_token=self.d_token, n_heads=self.n_heads,
                n_layers=self.n_layers, dropout=self.dropout, out_dim=out_dim,
            )
            optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr)

            best_val, best_state, patience_left = float("inf"), None, self.patience
            n_batches = max(1, len(X_train) // self.batch_size)

            for _ in range(self.max_epochs):
                self.model_.train()
                perm = torch.randperm(len(X_train))
                for b in range(n_batches):
                    batch_idx = perm[b * self.batch_size:(b + 1) * self.batch_size]
                    if len(batch_idx) == 0:
                        continue
                    optimizer.zero_grad()
                    out = self.model_(X_train[batch_idx])
                    loss = loss_fn(out, y_train[batch_idx])
                    loss.backward()
                    optimizer.step()

                self.model_.eval()
                with torch.no_grad():
                    val_loss = loss_fn(self.model_(X_val), y_val).item()
                if val_loss < best_val - 1e-4:
                    best_val, best_state, patience_left = val_loss, {k: v.clone() for k, v in self.model_.state_dict().items()}, self.patience
                else:
                    patience_left -= 1
                    if patience_left <= 0:
                        break

            if best_state is not None:
                self.model_.load_state_dict(best_state)
            return self

        def predict(self, X: np.ndarray) -> np.ndarray:
            self.model_.eval()
            with torch.no_grad():
                out = self.model_(torch.tensor(np.asarray(X, dtype=np.float32))).numpy()
            if self.task == "classification":
                return self.classes_[np.argmax(out, axis=1)]
            return out.ravel()

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            self.model_.eval()
            with torch.no_grad():
                logits = self.model_(torch.tensor(np.asarray(X, dtype=np.float32))).numpy()
            # Numerically stable softmax over the class dimension.
            shifted = logits - logits.max(axis=1, keepdims=True)
            exp = np.exp(shifted)
            return exp / exp.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- #
# 3. Model registry
# --------------------------------------------------------------------------- #

def get_regression_models() -> dict:
    models = {
        "ridge": lambda: Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=300, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "mlp": lambda: MLPRegressor(
            hidden_layer_sizes=(64, 32), max_iter=1000, early_stopping=True,
            random_state=RANDOM_STATE,
        ),
    }
    if XGBOOST_AVAILABLE:
        models["xgboost"] = lambda: xgb.XGBRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=-1,
        )
    if TORCH_AVAILABLE:
        models["ft_transformer"] = lambda: FTTransformerSKLearn(task="regression")
    return models


def get_classification_models(classes: Sequence) -> dict:
    """`classes` is the FULL set of possible class labels for this target
    (union of what's observed in real + synthetic data - see
    run_tstr_trtr_for_target), fixed once per target regardless of which
    subset a given TRTR/TSTR training split happens to contain. Only
    ft_transformer actually needs it (its output layer size must be fixed
    upfront); sklearn/xgboost classifiers infer classes from the training
    data automatically and are handled generically downstream via
    _full_proba_matrix()."""
    n_classes = len(classes)
    models = {
        "logistic_regression": lambda: LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=300, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1,
            class_weight="balanced",
        ),
        "mlp": lambda: MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=1000, early_stopping=True,
            random_state=RANDOM_STATE,
        ),
    }
    if XGBOOST_AVAILABLE:
        models["xgboost"] = lambda: xgb.XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=-1,
            eval_metric="mlogloss" if n_classes > 2 else "logloss",
        )
    if TORCH_AVAILABLE:
        models["ft_transformer"] = lambda: FTTransformerSKLearn(task="classification", classes=list(classes))
    return models


# Models for which a simple, well-defined feature-importance vector exists
# (linear coefficients or tree impurity/gain-based importances). MLP and
# FT-Transformer are excluded - a fair importance measure for them would
# require permutation importance (expensive, not implemented here).
IMPORTANCE_ELIGIBLE_MODELS = {"ridge", "logistic_regression", "random_forest", "xgboost"}


def get_model_importances(model, task: str) -> Optional[np.ndarray]:
    if hasattr(model, "feature_importances_"):
        return np.asarray(model.feature_importances_)
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        # BUGFIX: for multi-class LogisticRegression, coef_ has shape
        # (n_classes, n_features) - .ravel() used to flatten this into a
        # (n_classes * n_features,) vector, which no longer lines up with
        # the feature-group mapping and silently produced garbage
        # importances for any target with >2 classes. Average the
        # per-class |coef| instead, giving one (n_features,) vector.
        return np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
    return None


# --------------------------------------------------------------------------- #
# 4. Evaluation
# --------------------------------------------------------------------------- #

@dataclass
class ConditionResult:
    metrics: dict
    importances_by_var: Optional[pd.Series] = None


def _full_proba_matrix(model, X_test: np.ndarray, classes: Sequence) -> Optional[np.ndarray]:
    """
    Returns an (n_samples, len(classes)) probability matrix, with columns
    ALWAYS aligned to `classes` in that fixed order - regardless of which
    subset of classes the model actually saw during training.

    This matters because sklearn's predict_proba() only returns columns for
    classes present in the training fold: with a skewed or rare-category
    target (fast_impairment, or the rarest bd_diagnosis category after
    MATCH_TRAIN_SIZE subsampling), TRTR and TSTR can easily end up training
    on different subsets of classes. Naively indexing predict_proba()'s
    output (e.g. `[:, 1]` for "the positive class") then either crashes
    (fewer columns than expected) or silently reads the wrong class. Here,
    any class in `classes` that the model never saw gets a fixed
    probability of 0 in its column - the honest, well-defined answer for
    "this model was never taught this class exists".
    """
    if not hasattr(model, "predict_proba"):
        return None
    proba = model.predict_proba(X_test)
    model_classes = list(getattr(model, "classes_", list(classes)[:proba.shape[1]]))
    classes = list(classes)
    full = np.zeros((X_test.shape[0], len(classes)))
    for j, cls in enumerate(model_classes):
        if cls in classes:
            full[:, classes.index(cls)] = proba[:, j]
    return full


def _evaluate(model, X_test: np.ndarray, y_test: np.ndarray, task: str,
              classes: Optional[Sequence] = None) -> dict:
    if task == "regression":
        preds = model.predict(X_test)
        rho, _ = spearmanr(y_test, preds) if len(set(y_test)) > 1 else (np.nan, np.nan)
        return {
            "r2": r2_score(y_test, preds),
            "mae": mean_absolute_error(y_test, preds),
            "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
            "spearman": rho,
        }

    # Classification - binary or multi-class, unified.
    classes = list(classes)
    proba_matrix = _full_proba_matrix(model, X_test, classes)
    if proba_matrix is None:
        preds = model.predict(X_test)
        return {"accuracy": accuracy_score(y_test, preds)}

    preds = np.asarray(classes)[np.argmax(proba_matrix, axis=1)]
    n_classes_present = len(set(y_test) & set(classes))
    accuracy = accuracy_score(y_test, preds)

    try:
        ll = log_loss(y_test, proba_matrix, labels=classes)
    except Exception:
        ll = np.nan

    try:
        # Chance-corrected agreement: accuracy alone can look decent just
        # because one class is slightly more common - kappa subtracts out
        # the accuracy you'd expect from guessing according to the class
        # distribution, so 0 means "no better than chance" and 1 means
        # perfect agreement, regardless of how skewed `classes` is.
        kappa = cohen_kappa_score(y_test, preds, labels=classes)
    except Exception:
        kappa = np.nan

    if len(classes) == 2:
        pos_idx = classes.index(1) if 1 in classes else 1
        y_score = proba_matrix[:, pos_idx]
        return {
            "auc": roc_auc_score(y_test, y_score) if n_classes_present > 1 else np.nan,
            "average_precision": average_precision_score(y_test, y_score) if n_classes_present > 1 else np.nan,
            "brier": brier_score_loss(y_test, y_score),
            "accuracy": accuracy,
            "log_loss": ll,
            "kappa": kappa,
        }

    # Multi-class: AUC and F1 as macro one-vs-rest averages (comparable in
    # spirit to the binary AUC - "how well does the model separate each
    # class from the rest, averaged across classes", not weighted by class
    # frequency, so a rare category like BD-NOS counts as much as BD-I).
    try:
        auc_macro = roc_auc_score(
            y_test, proba_matrix, multi_class="ovr", average="macro", labels=classes,
        ) if n_classes_present > 1 else np.nan
    except Exception:
        auc_macro = np.nan
    return {
        "auc": auc_macro,
        "f1_macro": f1_score(y_test, preds, average="macro", labels=classes, zero_division=0),
        "accuracy": accuracy,
        "log_loss": ll,
        "kappa": kappa,
    }


def _fit_and_eval(
    X_train_raw: pd.DataFrame, y_train: np.ndarray,
    X_test_raw: pd.DataFrame, y_test: np.ndarray,
    model_factory, task: str,
    numeric_vars: Sequence[str], categorical_vars: Sequence[str],
    classes: Optional[Sequence] = None,
) -> Optional[ConditionResult]:
    """Fits ITS OWN preprocessor on X_train_raw (never on test data), then
    fits the model and evaluates on X_test_raw through that same
    preprocessor. This is what makes TRTR and TSTR two genuinely separate
    pipelines rather than sharing a scaler/imputer fit on real data."""
    model = model_factory()
    if model is None:
        return None

    preprocessor = build_preprocessor(numeric_vars, categorical_vars)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    if hasattr(X_train, "toarray"):
        X_train, X_test = X_train.toarray(), X_test.toarray()

    try:
        model.fit(X_train, y_train)
    except Exception as exc:
        warnings.warn(f"Model fit failed ({model_factory}): {exc}", stacklevel=2)
        return None

    metrics = _evaluate(model, X_test, y_test, task, classes=classes)

    importances = None
    raw_imp = get_model_importances(model, task)
    if raw_imp is not None:
        groups = get_feature_group_mapping(preprocessor, numeric_vars, categorical_vars)
        importances = pd.Series(raw_imp, index=groups).groupby(level=0).sum().sort_values(ascending=False)

    return ConditionResult(metrics=metrics, importances_by_var=importances)


def _match_train_size(train_a: pd.DataFrame, train_b: pd.DataFrame, random_state: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = min(len(train_a), len(train_b))
    return (
        train_a.sample(n=n, random_state=random_state) if len(train_a) > n else train_a,
        train_b.sample(n=n, random_state=random_state) if len(train_b) > n else train_b,
    )


def run_tstr_trtr_for_target(
    df_real: pd.DataFrame, df_synth: pd.DataFrame,
    target: str, task: str,
    real_train_idx: pd.Index, real_test_idx: pd.Index,
    numeric_vars: Sequence[str] = NUMERIC_PREDICTORS,
    categorical_vars: Sequence[str] = CATEGORICAL_PREDICTORS,
    match_train_size: bool = MATCH_TRAIN_SIZE,
    extra_excluded_predictors: Sequence[str] = (),
) -> dict:
    """
    Runs TRTR and TSTR for every registered model, for a single target
    variable. real_train_idx / real_test_idx fix the SAME real train/test
    split across all targets and models (computed once in run_full_benchmark
    so results are comparable to each other).

    `target` is automatically removed from numeric_vars/categorical_vars if
    present (so a target that also happens to be a default predictor - e.g.
    bd_diagnosis, normally in CATEGORICAL_PREDICTORS - never gets to predict
    itself; this is a generic safeguard, not specific to any one target).

    `extra_excluded_predictors`: additional columns to drop from the
    predictor set for this run - for cases the generic safeguard above
    doesn't catch, e.g. suicide_attempt_history is a DIFFERENT column from
    suicide_severity_group but derived from the same raw isf05/isf09
    source, so leaving it in would leak part of the label directly into a
    predictor (see EXTRA_EXCLUDED_PREDICTORS).
    """
    numeric_vars = [v for v in numeric_vars if v != target and v not in extra_excluded_predictors]
    categorical_vars = [v for v in categorical_vars if v != target and v not in extra_excluded_predictors]
    feature_cols = list(numeric_vars) + list(categorical_vars)

    real_train_full = df_real.loc[real_train_idx]
    real_test_full = df_real.loc[real_test_idx]

    real_train = real_train_full.dropna(subset=[target])
    real_test = real_test_full.dropna(subset=[target])
    synth_train = df_synth.dropna(subset=[target])

    if match_train_size:
        real_train, synth_train = _match_train_size(real_train, synth_train, RANDOM_STATE)

    raw_classes = None
    classes = None
    class_to_idx = None
    if task == "classification":
        # Fixed once from the FULL real+synthetic populations (not just
        # whatever ends up in a given train split - see _full_proba_matrix
        # for why this matters), sorted for a deterministic column order.
        raw_classes = sorted(
            pd.concat([df_real[target], df_synth[target]]).dropna().unique().tolist(),
            key=lambda v: str(v),
        )
        # Internally, every model works on 0..n-1 integer-encoded labels
        # rather than the raw values (which might be non-contiguous ints
        # like bd_diagnosis's {1, 2, 3}, or arbitrary strings/booleans).
        # This isn't just cosmetic: XGBoost's multi-class objective
        # actively REQUIRES labels to be contiguous integers starting at 0
        # and raises "Invalid classes inferred from unique values of y" for
        # anything else - encoding once here, uniformly for every model
        # (not just XGBoost), avoids a special case and keeps TRTR/TSTR/
        # _full_proba_matrix all working in the same label space.
        class_to_idx = {c: i for i, c in enumerate(raw_classes)}
        classes = list(range(len(raw_classes)))

    def _encode(y: np.ndarray) -> np.ndarray:
        if task != "classification":
            return y
        return np.array([class_to_idx[v] for v in y])

    models = get_regression_models() if task == "regression" else get_classification_models(classes)

    results = {}
    for model_name, factory in models.items():
        trtr = _fit_and_eval(
            real_train[feature_cols], _encode(real_train[target].to_numpy()),
            real_test[feature_cols], _encode(real_test[target].to_numpy()),
            factory, task, numeric_vars, categorical_vars, classes=classes,
        )
        tstr = _fit_and_eval(
            synth_train[feature_cols], _encode(synth_train[target].to_numpy()),
            real_test[feature_cols], _encode(real_test[target].to_numpy()),
            factory, task, numeric_vars, categorical_vars, classes=classes,
        )
        results[model_name] = {"TRTR": trtr, "TSTR": tstr}

    results["_n"] = {
        "real_train": len(real_train), "synth_train": len(synth_train), "real_test": len(real_test),
    }
    results["_classes"] = raw_classes
    return results


def run_full_benchmark(
    df_real: pd.DataFrame, df_synth: pd.DataFrame,
    numeric_vars: Sequence[str] = NUMERIC_PREDICTORS,
    categorical_vars: Sequence[str] = CATEGORICAL_PREDICTORS,
    test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE,
    include_subscores: bool = INCLUDE_SUBSCORES,
) -> dict:
    """Runs TSTR/TRTR for fast_total (primary target) + fast_impairment
    (classification), optionally the 6 FAST sub-scores (secondary/
    diagnostic, see INCLUDE_SUBSCORES), plus the PCA comparison. Returns
    everything needed by build_tstr_trtr_log()."""
    t_start = time.time()

    def _step(msg):
        print(f"\n[{time.time()-t_start:6.1f}s] {msg}")

    real_train_idx, real_test_idx = train_test_split(
        df_real.index, test_size=test_size, random_state=random_state
    )

    _step(f"Primary target: {FAST_PRIMARY_TARGET}...")
    primary_results = run_tstr_trtr_for_target(
        df_real, df_synth, FAST_PRIMARY_TARGET, "regression", real_train_idx, real_test_idx,
        numeric_vars, categorical_vars,
    )

    subscore_results = {}
    subscore_correlations = {}
    if include_subscores:
        # How correlated is each sub-score with the total, on REAL data?
        # Shown in the report so a run of similar gaps across sub-scores
        # can be read as "one signal, several correlated measurements" and
        # not double-counted as independent findings.
        for var in FAST_SUBSCORE_TARGETS:
            sub = df_real[[var, FAST_PRIMARY_TARGET]].dropna()
            subscore_correlations[var] = sub[var].corr(sub[FAST_PRIMARY_TARGET]) if len(sub) > 2 else np.nan

        for target in FAST_SUBSCORE_TARGETS:
            _step(f"Secondary/diagnostic target: {target}...")
            subscore_results[target] = run_tstr_trtr_for_target(
                df_real, df_synth, target, "regression", real_train_idx, real_test_idx,
                numeric_vars, categorical_vars,
            )
    else:
        _step("Sub-scores skipped (INCLUDE_SUBSCORES=False).")

    _step(f"Classification target: {IMPAIRMENT_TARGET}...")
    impairment_classes = sorted(pd.concat([df_real[IMPAIRMENT_TARGET], df_synth[IMPAIRMENT_TARGET]]).dropna().unique().tolist())
    class_balance = _check_class_balance(df_real, df_synth, IMPAIRMENT_TARGET, real_train_idx, real_test_idx, impairment_classes)
    impairment_results = run_tstr_trtr_for_target(
        df_real, df_synth, IMPAIRMENT_TARGET, "classification", real_train_idx, real_test_idx,
        numeric_vars, categorical_vars,
    )

    _step(f"Suicide-severity target: {SUICIDE_SEVERITY_TARGET}...")
    severity_classes = sorted(
        pd.concat([df_real[SUICIDE_SEVERITY_TARGET], df_synth[SUICIDE_SEVERITY_TARGET]]).dropna().unique().tolist(),
        key=str,
    )
    severity_balance = _check_class_balance(df_real, df_synth, SUICIDE_SEVERITY_TARGET, real_train_idx, real_test_idx, severity_classes)
    severity_results = run_tstr_trtr_for_target(
        df_real, df_synth, SUICIDE_SEVERITY_TARGET, "classification", real_train_idx, real_test_idx,
        numeric_vars, categorical_vars,
        extra_excluded_predictors=EXTRA_EXCLUDED_PREDICTORS.get(SUICIDE_SEVERITY_TARGET, []),
    )

    _step("PCA comparison (variance structure real vs synthetic)...")
    pca_df = compare_pca(df_real, df_synth, numeric_vars)

    _step(f"Done (total time: {time.time()-t_start:.1f}s)")
    return {
        "primary": {FAST_PRIMARY_TARGET: primary_results},
        "subscores": subscore_results,
        "subscore_correlations": subscore_correlations,
        "classification": {IMPAIRMENT_TARGET: impairment_results},
        "classification_balance": {IMPAIRMENT_TARGET: class_balance},
        "suicide_severity": {SUICIDE_SEVERITY_TARGET: severity_results},
        "suicide_severity_balance": {SUICIDE_SEVERITY_TARGET: severity_balance},
        "pca_comparison": pca_df,
    }


def _check_class_balance(
    df_real: pd.DataFrame, df_synth: pd.DataFrame, target: str,
    real_train_idx: pd.Index, real_test_idx: pd.Index,
    classes: Sequence,
) -> dict:
    """
    Reports the per-class proportions for `target` in each of the three
    sub-populations that actually get used (real train, real test,
    synthetic - full), and warns loudly if any of them is degenerate: a
    single class present (AUC/F1 undefined, LogisticRegression refuses to
    fit outright), a class entirely missing relative to the global
    `classes` list (that model will always assign it ~0 probability, which
    is a real and possibly informative failure mode rather than a bug, but
    easy to misread as a modeling error if not flagged), or - for a binary
    target specifically - a severely skewed prevalence.

    Works for both binary (fast_impairment) and multi-class
    (bd_diagnosis) targets uniformly.
    """
    balance = {}
    for label, series in [
        ("real_train", df_real.loc[real_train_idx, target]),
        ("real_test", df_real.loc[real_test_idx, target]),
        ("synthetic", df_synth[target]),
    ]:
        s = series.dropna()
        proportions = s.value_counts(normalize=True).reindex(classes, fill_value=0.0).to_dict() if len(s) else {}
        present_classes = sorted(s.unique().tolist(), key=str)
        balance[label] = {"n": len(s), "proportions": proportions, "classes_present": present_classes}

        if len(present_classes) < 2:
            warnings.warn(
                f"'{target}' has only ONE class in {label} (n={len(s)}). AUC/F1 will be "
                "undefined (NaN) and some models will refuse to fit for this population. "
                "This is almost always an upstream issue (e.g. a threshold miscalibrated "
                "for the actual scale of the underlying variable, or a rare category that "
                "genuinely doesn't appear in this sample) - check the class proportions "
                "printed in the report before trusting the classification results.",
                stacklevel=2,
            )
        missing_globally = set(classes) - set(present_classes)
        if missing_globally:
            warnings.warn(
                f"'{target}' never takes value(s) {sorted(missing_globally, key=str)} in "
                f"{label} (n={len(s)}), even though they appear elsewhere in the data. Any "
                "model trained on this population will assign ~0 probability to that class "
                "by construction - informative if it reflects genuine rarity, a red flag if "
                "it means the synthetic generator never produces that category at all.",
                stacklevel=2,
            )
        if len(classes) == 2 and len(present_classes) == 2:
            prevalence = proportions.get(1, proportions.get(True, np.nan))
            if isinstance(prevalence, (int, float)) and (prevalence < 0.02 or prevalence > 0.98):
                warnings.warn(
                    f"'{target}' is severely imbalanced in {label} (prevalence={prevalence:.3f}, "
                    f"n={len(s)}). AUC/AP results for this population may be unstable even if "
                    "not literally undefined.",
                    stacklevel=2,
                )
    return balance


# --------------------------------------------------------------------------- #
# 5. PCA comparison: do the same variables explain variance in both datasets?
# --------------------------------------------------------------------------- #

def _top_k_loadings(component: np.ndarray, var_names: Sequence[str], k: int) -> list[tuple[str, float]]:
    order = np.argsort(-np.abs(component))[:k]
    return [(var_names[i], float(component[i])) for i in order]


def compare_pca(
    df_real: pd.DataFrame, df_synth: pd.DataFrame,
    variables: Sequence[str] = NUMERIC_PREDICTORS,
    n_components: int = PCA_N_COMPONENTS, top_k: int = PCA_TOP_K_LOADINGS,
) -> pd.DataFrame:
    """
    Fits PCA separately on real and synthetic data (each standardized on
    its own mean/SD), then matches components between the two by loading
    similarity (Hungarian assignment on |cosine similarity|, since PCA
    components are only defined up to a sign flip and scipy/sklearn give no
    guarantee that PC1 in one fit corresponds to PC1 in the other once the
    two datasets differ). For each matched pair, reports explained variance
    on each side, the (signed) cosine similarity of the loading vectors, and
    how many of the top-k contributing variables overlap.
    """
    common_vars = [v for v in variables if v in df_real.columns and v in df_synth.columns]
    real_complete = df_real[common_vars].dropna()
    synth_complete = df_synth[common_vars].dropna()

    n_components = min(n_components, len(common_vars))
    Xr = StandardScaler().fit_transform(real_complete)
    Xs = StandardScaler().fit_transform(synth_complete)

    pca_r = PCA(n_components=n_components, random_state=RANDOM_STATE).fit(Xr)
    pca_s = PCA(n_components=n_components, random_state=RANDOM_STATE).fit(Xs)

    cos_sim = pca_r.components_ @ pca_s.components_.T   # (k, k), signed
    abs_sim = np.abs(cos_sim)
    row_ind, col_ind = linear_sum_assignment(-abs_sim)

    rows = []
    for r_idx, s_idx in zip(row_ind, col_ind):
        top_real = _top_k_loadings(pca_r.components_[r_idx], common_vars, top_k)
        top_synth = _top_k_loadings(pca_s.components_[s_idx], common_vars, top_k)
        overlap = len({v for v, _ in top_real} & {v for v, _ in top_synth})
        rows.append({
            "real_PC": r_idx + 1,
            "synth_PC_matched": s_idx + 1,
            "explained_var_real": pca_r.explained_variance_ratio_[r_idx],
            "explained_var_synth": pca_s.explained_variance_ratio_[s_idx],
            "cosine_similarity": cos_sim[r_idx, s_idx],
            f"top{top_k}_real": ", ".join(f"{v}({w:+.2f})" for v, w in top_real),
            f"top{top_k}_synth": ", ".join(f"{v}({w:+.2f})" for v, w in top_synth),
            f"top{top_k}_overlap": overlap,
        })
    return pd.DataFrame(rows).sort_values("real_PC").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 6. Report
# --------------------------------------------------------------------------- #

def _report_one_target(lines: list, target: str, model_results: dict, task: str) -> list:
    """Appends the per-model TRTR/TSTR detail + feature-importance overlap
    for one target to `lines`, and returns the list of gaps observed
    (one per model) for this target - the caller decides how to aggregate
    gaps ACROSS targets (this is where primary vs. secondary targets are
    treated differently, see build_tstr_trtr_log)."""
    n_info = model_results.get("_n", {})
    lines.append(
        f"    N: real_train={n_info.get('real_train')}, synth_train={n_info.get('synth_train')}, "
        f"real_test={n_info.get('real_test')}"
    )

    importances_trtr, importances_tstr = {}, {}
    gaps = []

    for model_name, cond in model_results.items():
        if model_name in ("_n", "_classes"):
            continue
        trtr, tstr = cond.get("TRTR"), cond.get("TSTR")
        if trtr is None or tstr is None:
            lines.append(f"    [{model_name}] SKIPPED (dependency unavailable or fit failed)")
            continue

        if task == "regression":
            r2_trtr, r2_tstr = trtr.metrics["r2"], tstr.metrics["r2"]
            gap = r2_trtr - r2_tstr
            gaps.append(gap)
            flag = "  <-- GAP NOTABLE" if gap > REGRESSION_R2_GAP_FLAG else ""
            lines.append(
                f"    [{model_name}] R2: TRTR={r2_trtr:.3f} TSTR={r2_tstr:.3f} (gap={gap:+.3f}){flag}   "
                f"| MAE: TRTR={trtr.metrics['mae']:.2f} TSTR={tstr.metrics['mae']:.2f}   "
                f"| Spearman: TRTR={trtr.metrics['spearman']:.3f} TSTR={tstr.metrics['spearman']:.3f}"
            )
        else:
            auc_trtr, auc_tstr = trtr.metrics.get("auc", np.nan), tstr.metrics.get("auc", np.nan)
            gap = auc_trtr - auc_tstr if pd.notna(auc_trtr) and pd.notna(auc_tstr) else np.nan
            gaps.append(gap)
            flag = "  <-- GAP NOTABLE" if pd.notna(gap) and gap > CLASSIFICATION_AUC_GAP_FLAG else ""
            if "average_precision" in trtr.metrics:
                # Binary.
                lines.append(
                    f"    [{model_name}] AUC: TRTR={auc_trtr:.3f} TSTR={auc_tstr:.3f} (gap={gap:+.3f}){flag}   "
                    f"| AP: TRTR={trtr.metrics['average_precision']:.3f} TSTR={tstr.metrics['average_precision']:.3f}   "
                    f"| Brier: TRTR={trtr.metrics['brier']:.3f} TSTR={tstr.metrics['brier']:.3f}   "
                    f"| Kappa: TRTR={trtr.metrics.get('kappa', float('nan')):.3f} TSTR={tstr.metrics.get('kappa', float('nan')):.3f}"
                )
            else:
                # Multi-class: AUC/F1 are macro one-vs-rest averages (see _evaluate).
                lines.append(
                    f"    [{model_name}] AUC(macro-ovr): TRTR={auc_trtr:.3f} TSTR={auc_tstr:.3f} (gap={gap:+.3f}){flag}   "
                    f"| F1(macro): TRTR={trtr.metrics['f1_macro']:.3f} TSTR={tstr.metrics['f1_macro']:.3f}   "
                    f"| Accuracy: TRTR={trtr.metrics['accuracy']:.3f} TSTR={tstr.metrics['accuracy']:.3f}   "
                    f"| Kappa: TRTR={trtr.metrics.get('kappa', float('nan')):.3f} TSTR={tstr.metrics.get('kappa', float('nan')):.3f}   "
                    f"| LogLoss: TRTR={trtr.metrics['log_loss']:.3f} TSTR={tstr.metrics['log_loss']:.3f}"
                )

        if model_name in IMPORTANCE_ELIGIBLE_MODELS:
            if trtr.importances_by_var is not None:
                importances_trtr[model_name] = trtr.importances_by_var
            if tstr.importances_by_var is not None:
                importances_tstr[model_name] = tstr.importances_by_var

    for model_name in importances_trtr:
        if model_name not in importances_tstr:
            continue
        imp_r, imp_s = importances_trtr[model_name], importances_tstr[model_name]
        top_r, top_s = set(imp_r.head(5).index), set(imp_s.head(5).index)
        overlap = len(top_r & top_s)
        common_vars = imp_r.index.intersection(imp_s.index)
        rank_corr = np.nan
        if len(common_vars) > 2:
            rank_corr, _ = spearmanr(imp_r.loc[common_vars], imp_s.loc[common_vars])
        lines.append(
            f"    Feature importance overlap [{model_name}]: top-5 overlap={overlap}/5, "
            f"rank correlation={rank_corr:.2f}"
            f"  (TRTR top-3: {list(imp_r.head(3).index)}; TSTR top-3: {list(imp_s.head(3).index)})"
        )

    return gaps


def _report_class_balance(lines: list, target: str, balance: dict) -> None:
    """Appends a generic (binary- or multi-class-aware) class-balance table
    to `lines`, using the {label: {"n", "proportions", "classes_present"}}
    structure produced by _check_class_balance(). Read this FIRST if AUC/F1
    show up as NaN in the model detail below - it's almost always an
    upstream class-balance issue, not a generator quality signal."""
    if not balance:
        return
    lines.append("Class proportions - check this FIRST if AUC/F1 show up as NaN below:")
    for label, info in balance.items():
        flag = ""
        if len(info.get("classes_present", [])) < 2:
            flag = "  <-- SINGLE CLASS: AUC/F1 undefined for this population, some models will refuse to fit"
        props = ", ".join(f"{k}={v:.3f}" for k, v in info.get("proportions", {}).items())
        lines.append(f"    {label:<12}: n={info.get('n')}, {props}{flag}")


def build_tstr_trtr_log(benchmark_results: dict) -> str:
    lines = []
    lines.append("=" * 78)
    lines.append("TSTR vs TRTR BENCHMARK - Utility of synthetic data for FAST prediction")
    lines.append("=" * 78)
    lines.append(
        "\nTRTR = Train on Real, Test on Real (upper bound: how good can any model\n"
        "get on this problem with real data?). TSTR = Train on Synthetic, Test on\n"
        "the SAME real held-out set. Gap = TRTR - TSTR (regression: R^2 points;\n"
        "classification: AUC points). A small, model-agnostic gap is the signal\n"
        "you want; a gap that is large, or that appears on some models but not\n"
        "others, or that flips sign of predictive relationships (see feature\n"
        "importance overlap below each target), points to a real generator issue\n"
        "rather than noise."
    )

    # --- Primary target: fast_total ---
    lines.append(f"\n=== PRIMARY TARGET: {FAST_PRIMARY_TARGET} (regression) ===")
    lines.append(
        "This is the headline result: fast_total aggregates all 6 sub-domains, "
        "which cancels out sub-score-specific noise and accumulates real signal "
        "(classical test theory / Spearman-Brown), so it should be read as the "
        "single most reliable utility measurement in this report."
    )
    primary_target_results = benchmark_results["primary"][FAST_PRIMARY_TARGET]
    primary_gaps = _report_one_target(lines, FAST_PRIMARY_TARGET, primary_target_results, "regression")

    # --- Secondary/diagnostic targets: FAST sub-scores ---
    subscore_results = benchmark_results.get("subscores", {})
    subscore_gaps_by_target = {}
    if subscore_results:
        corrs = benchmark_results.get("subscore_correlations", {})
        lines.append(
            "\n=== SECONDARY / DIAGNOSTIC TARGETS: FAST sub-scores ===\n"
            "fast_total IS the sum of these 6 sub-scores, so they are mechanically "
            "correlated with it and with each other (correlation with fast_total on "
            "real data shown below). Read a gap that repeats across several "
            "sub-scores as ONE underlying signal seen several times, NOT as "
            "independent confirmation - the summary below counts it that way. What "
            "they're genuinely useful for is diagnosing WHICH functional domain the "
            "generator gets wrong even when the total looks fine."
        )
        for target, model_results in subscore_results.items():
            r = corrs.get(target, np.nan)
            lines.append(f"\n--- {target} (regression, r with fast_total on real data = {r:.2f}) ---")
            subscore_gaps_by_target[target] = _report_one_target(lines, target, model_results, "regression")

    # --- Classification target ---
    lines.append(f"\n=== {IMPAIRMENT_TARGET} (classification, binary) ===")
    lines.append(
        "Closest analogue to a real clinical-decision-support use case "
        f"(fast_total > {IMPAIRMENT_THRESHOLD} = functional impairment, the FAST "
        "validation paper's own cutoff)."
    )
    _report_class_balance(lines, IMPAIRMENT_TARGET, benchmark_results.get("classification_balance", {}).get(IMPAIRMENT_TARGET, {}))
    impairment_results = benchmark_results["classification"][IMPAIRMENT_TARGET]
    classification_gaps = _report_one_target(lines, IMPAIRMENT_TARGET, impairment_results, "classification")

    # --- Suicide severity target ---
    lines.append(f"\n=== {SUICIDE_SEVERITY_TARGET} (classification, multi-class) ===")
    lines.append(
        "Same 3-class derivation as olie_2015_analysis.py's `group` variable "
        "(non_SA / non_severe_SA / severe_SA, from isf05 + isf09). A genuinely "
        "different construct from FAST: not mechanically driven by the "
        "mood-severity axis (MADRS/QIDS-SR) that dominates FAST prediction, so "
        "this tests a different part of the synthetic data's structure. "
        "suicide_attempt_history is excluded from the predictor set here (see "
        "EXTRA_EXCLUDED_PREDICTORS) since it's derived from the same isf05/isf09 "
        "columns and would otherwise leak part of the label. AUC and F1 below are "
        "macro one-vs-rest averages: each class (including the smaller severe_SA "
        "group) counts equally, not weighted by its frequency."
    )
    _report_class_balance(lines, SUICIDE_SEVERITY_TARGET, benchmark_results.get("suicide_severity_balance", {}).get(SUICIDE_SEVERITY_TARGET, {}))
    severity_results = benchmark_results.get("suicide_severity", {}).get(SUICIDE_SEVERITY_TARGET)
    severity_gaps = _report_one_target(lines, SUICIDE_SEVERITY_TARGET, severity_results, "classification") if severity_results else []

    # --- PCA comparison ---
    lines.append("\n--- PCA: do the same variables explain variance in both datasets? ---")
    pca_df = benchmark_results["pca_comparison"]
    if isinstance(pca_df, pd.DataFrame) and not pca_df.empty:
        for _, row in pca_df.iterrows():
            k = [c for c in pca_df.columns if c.startswith("top") and c.endswith("_real")][0].replace("top", "").replace("_real", "")
            lines.append(
                f"\n    Real PC{int(row['real_PC'])} <-> Synth PC{int(row['synth_PC_matched'])} "
                f"(matched by loading similarity)"
            )
            lines.append(
                f"      Explained variance: real={row['explained_var_real']:.3f}  "
                f"synth={row['explained_var_synth']:.3f}   "
                f"cosine similarity of loadings={row['cosine_similarity']:+.3f}"
            )
            lines.append(f"      Top real : {row[f'top{k}_real']}")
            lines.append(f"      Top synth: {row[f'top{k}_synth']}")
            overlap_col = f"top{k}_overlap"
            flag = "  <-- LOW OVERLAP" if row[overlap_col] <= 1 else ""
            lines.append(f"      Top-{k} variable overlap: {row[overlap_col]}/{k}{flag}")
    else:
        lines.append("    (not computed)")

    # --- Summary ---
    lines.append("\n--- Summary ---")
    lines.append(
        f"    PRIMARY (fast_total): mean R2 gap = {np.mean(primary_gaps):+.3f}, "
        f"max = {np.max(primary_gaps):+.3f}"
        + ("  <-- largest single signal in this report" if np.mean(primary_gaps) > REGRESSION_R2_GAP_FLAG else "")
    )
    if subscore_gaps_by_target:
        n_flagged = sum(
            1 for gaps in subscore_gaps_by_target.values() if gaps and np.mean(gaps) > REGRESSION_R2_GAP_FLAG
        )
        lines.append(
            f"    SECONDARY (sub-scores): {n_flagged}/{len(subscore_gaps_by_target)} sub-scores show a "
            "notable mean gap (informational detail on WHICH domain breaks - "
            "correlated with the primary result above, not independent evidence; "
            "do not add this count to the primary gap when judging overall utility)"
        )
    classification_gap_mean = np.nanmean(classification_gaps) if classification_gaps else np.nan
    classification_note = (
        "  <-- NaN: check the class balance diagnostic above, this is almost always an "
        "undefined-AUC / degenerate-class issue, not a generator quality signal"
        if pd.isna(classification_gap_mean) else ""
    )
    lines.append(
        f"    Classification ({IMPAIRMENT_TARGET}): mean AUC gap = {classification_gap_mean:+.3f}{classification_note}"
    )
    severity_gap_mean = np.nanmean(severity_gaps) if severity_gaps else np.nan
    severity_note = (
        "  <-- NaN: check the class balance diagnostic above"
        if pd.isna(severity_gap_mean) else ""
    )
    lines.append(
        f"    Suicide severity ({SUICIDE_SEVERITY_TARGET}): mean AUC(macro-ovr) gap = {severity_gap_mean:+.3f}{severity_note}"
    )
    lines.append(
        "\nReading guide: judge overall utility mainly on the PRIMARY result above. "
        "A model-agnostic, small gap on fast_total is the good outcome. Look "
        "especially for (a) gaps that are large on tree/boosting models but small "
        "on the linear model (suggests the synthetic data preserves linear/marginal "
        "structure but not interactions), (b) low top-k overlap in the PCA or "
        "feature-importance sections even when the R2/AUC gap looks small (the "
        "model may be reaching similar accuracy through a DIFFERENT variable - a "
        "problem if you want the synthetic data to support explanatory/causal "
        "analyses, not just prediction), (c) which specific sub-score(s) drive "
        "the pattern, if any - useful to prioritize what to fix in the generator, "
        "even though it isn't counted as extra evidence in the summary above, and "
        "(d) whether the suicide-severity result agrees with the FAST results or "
        "not - since it tests a largely independent part of the clinical structure, "
        "disagreement between the two is itself informative (e.g. good FAST utility "
        "but poor severity-group utility would mean the generator captures symptom "
        "severity well but not suicide risk stratification specifically - worth "
        "cross-checking against the group-level replication log from "
        "olie_2015_analysis.py, which already flagged severe_SA as a weak spot)."
    )

    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 7. CLI
# --------------------------------------------------------------------------- #

def _load_and_prepare(csv_path: str, quantile_transformers: Optional[dict] = None) -> pd.DataFrame:
    raw_data = pd.read_csv(csv_path, encoding="utf-8-sig", low_memory=False)
    if len(raw_data) and raw_data.iloc[0].astype(str).str.strip().isin(
        ["continue", "cat", "ord", "heure", ""]
    ).mean() > 0.5:
        raw_data = raw_data.iloc[1:].reset_index(drop=True)
        for col in raw_data.columns:
            s = raw_data[col]
            n_before = s.notna().sum()
            if n_before == 0:
                continue
            coerced = pd.to_numeric(s, errors="coerce")
            if coerced.notna().sum() >= 0.9 * n_before:
                raw_data[col] = coerced
    return prepare_bp_dataframe(raw_data, quantile_transformers=quantile_transformers)


if __name__ == "__main__":
    import sys

    args = [a for a in sys.argv[1:] if not a.startswith("--qt=")]
    qt_arg = next((a[len("--qt="):] for a in sys.argv[1:] if a.startswith("--qt=")), None)

    if len(args) < 2:
        print(
            "Usage: python tstr_trtr_benchmark.py real_BP_export.csv synthetic_BP_export.csv "
            "[--qt=quantile_transformers.pkl] [log.txt]\n\n"
            "Both CSVs must contain the raw BP export columns (see BP_RAW_TO_CANONICAL\n"
            "for the expected raw column names).\n\n"
            "--qt=path/to/quantile_transformers.pkl : REQUIRED if your CSVs are already\n"
            "in quantile-transformed space (e.g. straight out of your deepsynth\n"
            "preprocessing pipeline) rather than raw clinical units - otherwise\n"
            "IMPAIRMENT_THRESHOLD and any other absolute cutoff will be applied on the\n"
            "wrong scale and silently produce meaningless results (degenerate class\n"
            "balance, NaN AUC - see the class-balance diagnostic in the report).\n"
            "Every column present in BOTH the pickle and a given CSV is inverse-\n"
            "transformed back to its original clinical scale before anything else runs."
        )
        sys.exit(0)

    quantile_transformers = load_quantile_transformers(qt_arg) if qt_arg else None
    if qt_arg:
        print(f"Loaded {len(quantile_transformers)} fitted QuantileTransformer(s) from {qt_arg}")

    print(f"Loading real data from {args[0]}...")
    df_real = _load_and_prepare(args[0], quantile_transformers)
    print(f"Loading synthetic data from {args[1]}...")
    df_synth = _load_and_prepare(args[1], quantile_transformers)

    if not XGBOOST_AVAILABLE:
        warnings.warn("xgboost not installed - xgboost model will be skipped.", stacklevel=2)
    if not TORCH_AVAILABLE:
        warnings.warn("torch not installed - ft_transformer model will be skipped.", stacklevel=2)

    results = run_full_benchmark(df_real, df_synth)
    log = build_tstr_trtr_log(results)
    print("\n" + log)

    log_path = args[2] if len(args) > 2 else "tstr_trtr_log.txt"
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(log)
    print(f"\nLog written to: {log_path}")
