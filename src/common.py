"""Shared utilities for the CENG463 take-home midterm.

Everything that must be identical across Questions 1, 2, 4 and 5 lives here:
the random seed, the dataset loader, the fixed train/validation/test split,
the preprocessing pipelines for each model family, metric helpers and the
plotting style.
"""
from __future__ import annotations

import json
import warnings
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, KBinsDiscretizer,
                                   OneHotEncoder, OrdinalEncoder,
                                   StandardScaler)

# --------------------------------------------------------------------------
# Paths and seed
# --------------------------------------------------------------------------
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"
FIG = RES / "figures"
TAB = RES / "tables"
ART = RES / "artifacts"
for _p in (DATA, FIG, TAB, ART):
    _p.mkdir(parents=True, exist_ok=True)

warnings.filterwarnings("ignore", message="Bins whose width are too small")
N_JOBS = int(os.environ.get("N_JOBS", "-1"))

# --------------------------------------------------------------------------
# Plot style (palette: fixed categorical order, recessive grid)
# --------------------------------------------------------------------------
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
           "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT2 = "#666666"


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "xtick.color": TEXT2, "ytick.color": TEXT2,
        "lines.linewidth": 2, "lines.markersize": 5,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        "legend.frameon": False,
    })


set_style()


def savefig(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


# --------------------------------------------------------------------------
# Table helpers (CSV for humans + LaTeX for the report)
# --------------------------------------------------------------------------
def save_table(df: pd.DataFrame, name: str, caption: str, label: str | None = None,
               index: bool = False, float_fmt: str = "%.4f", col_fmt: str | None = None):
    df.to_csv(TAB / f"{name}.csv", index=index)
    label = label or f"tab:{name}"
    d = df.copy()
    latex = d.to_latex(index=index, float_format=lambda x: float_fmt % x,
                       escape=True, column_format=col_fmt)
    latex = latex.replace("\\toprule", "\\toprule").replace("NaN", "--")
    body = ("\\begin{table}[H]\n\\centering\n\\small\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
            "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n"
            f"{latex}}}\n\\end{{table}}\n")
    (TAB / f"{name}.tex").write_text(body, encoding="utf-8")
    return df


def save_json(obj, name):
    (ART / f"{name}.json").write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def load_json(name):
    return json.loads((ART / f"{name}.json").read_text(encoding="utf-8"))


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t0


# --------------------------------------------------------------------------
# Classification dataset: UCI Adult (Census Income), OpenML id "adult" v2
# --------------------------------------------------------------------------
TARGET = "class"
POS_LABEL = ">50K"
# fnlwgt (census sampling weight) and education (1:1 duplicate of
# education-num) are dropped -- see Q1 audit for the justification.
DROP_COLS = ["fnlwgt", "education"]
NUM_COLS = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CAT_COLS = ["workclass", "marital-status", "occupation", "relationship",
            "race", "sex", "native-country"]
FEATURES = NUM_COLS + CAT_COLS
SKEWED = ["capital-gain", "capital-loss"]


def load_adult_raw() -> pd.DataFrame:
    path = DATA / "adult_raw.csv"
    if not path.exists():
        from sklearn.datasets import fetch_openml
        df = fetch_openml("adult", version=2, as_frame=True, parser="auto").frame
        df.to_csv(path, index=False)
    df = pd.read_csv(path)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].str.strip()
    return df


def load_adult_clean() -> pd.DataFrame:
    """Raw data -> exact duplicate rows removed (before splitting, so that an
    identical record can never sit in both training and test partitions)."""
    df = load_adult_raw()
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def get_split(df: pd.DataFrame | None = None):
    """Fixed, stratified 60/20/20 split. Returns X/y for train, val, test.
    y is binary int (1 = '>50K')."""
    if df is None:
        df = load_adult_clean()
    X = df[FEATURES].copy()
    y = (df[TARGET] == POS_LABEL).astype(int).values
    X_tmp, X_te, y_tmp, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=SEED)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


# --------------------------------------------------------------------------
# Preprocessing pipelines (every transformer is fitted inside .fit on the
# training data only, so they are leakage-safe inside CV as well)
# --------------------------------------------------------------------------
def _log1p(X):
    return np.log1p(np.clip(X, 0, None))


def _shift1(X):
    """Ordinal codes: unknown (-1) -> 0, known k -> k+1 (CategoricalNB needs >=0)."""
    return np.asarray(X) + 1


def numeric_linear():
    """Median imputation -> log1p for skewed money columns -> z-scaling."""
    skew_idx = [NUM_COLS.index(c) for c in SKEWED]

    def _skew(X):
        X = np.array(X, dtype=float, copy=True)
        X[:, skew_idx] = _log1p(X[:, skew_idx])
        return X
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log_skewed", FunctionTransformer(_skew, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])


def categorical_onehot(min_frequency=20):
    return Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=min_frequency, sparse_output=False)),
    ])


def prep_linear():
    """For Logistic Regression, k-NN, Gaussian NB: dense one-hot + scaled numerics."""
    return ColumnTransformer([
        ("num", numeric_linear(), NUM_COLS),
        ("cat", categorical_onehot(), CAT_COLS),
    ], verbose_feature_names_out=False)


def prep_tree():
    """For tree models: no scaling (split thresholds are scale invariant);
    ordinal codes for categoricals keep the feature count small (12)."""
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_COLS),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), CAT_COLS),
    ], verbose_feature_names_out=False)


def prep_categorical_nb(n_bins=10):
    """For CategoricalNB: quantile-binned numerics + ordinal categoricals,
    shifted so that 'unknown' becomes its own code 0."""
    return ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("bin", KBinsDiscretizer(n_bins=n_bins, encode="ordinal",
                                     strategy="quantile", quantile_method="averaged_inverted_cdf")),
        ]), NUM_COLS),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ("shift", FunctionTransformer(_shift1, feature_names_out="one-to-one")),
        ]), CAT_COLS),
    ], verbose_feature_names_out=False)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
CLASS_NAMES = ["<=50K", ">50K"]


def clf_metrics(y_true, y_pred, y_score=None) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "prec_neg": p[0], "rec_neg": r[0], "f1_neg": f[0],
        "prec_pos": p[1], "rec_pos": r[1], "f1_pos": f[1],
    }
    if y_score is not None:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
    return out


def get_score(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def plot_confusion(ax, y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cmn = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cmn[i, j]:.2f})", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.6 else TEXT, fontsize=8)
    ax.set_xticks([0, 1], CLASS_NAMES)
    ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    ax.grid(False)


# --------------------------------------------------------------------------
# Regression dataset: California Housing (1990 census, block groups)
# --------------------------------------------------------------------------
REG_TARGET = "MedHouseVal"


def load_california() -> pd.DataFrame:
    path = DATA / "california_raw.csv"
    if not path.exists():
        from sklearn.datasets import fetch_california_housing
        fetch_california_housing(as_frame=True).frame.to_csv(path, index=False)
    return pd.read_csv(path)
