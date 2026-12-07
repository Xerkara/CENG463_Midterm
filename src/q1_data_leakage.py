"""Question 1 - Data preparation, leakage and experimental design (Adult)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split, cross_val_predict
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

from common import (CAT_COLS, DROP_COLS, FEATURES, NUM_COLS, PALETTE, POS_LABEL, SEED,
                    TARGET, TEXT, TEXT2, get_split, load_adult_clean, load_adult_raw,
                    prep_linear, prep_tree, prep_categorical_nb, save_json, save_table, savefig)

rng = np.random.default_rng(SEED)


# --------------------------------------------------------------------------
# (a) + (e) Dataset audit
# --------------------------------------------------------------------------
def audit():
    raw = load_adult_raw()
    n_raw = len(raw)
    n_dup = int(raw.duplicated().sum())
    rows = []
    for c in raw.columns:
        s = raw[c]
        is_num = pd.api.types.is_numeric_dtype(s)
        r = {"column": c, "type": "numeric" if is_num else "categorical",
             "missing": int(s.isna().sum()), "missing_%": 100 * s.isna().mean(),
             "n_unique": int(s.nunique())}
        if is_num:
            r.update(min=s.min(), median=s.median(), max=s.max(), skew=s.skew())
        else:
            vc = s.value_counts()
            r.update(min=np.nan, median=np.nan, max=np.nan, skew=np.nan)
            r["top_level"] = f"{vc.index[0]} ({100 * vc.iloc[0] / len(s):.1f}%)"
            r["levels_<0.1%"] = int((vc / len(s) < 0.001).sum())
        rows.append(r)
    aud = pd.DataFrame(rows)

    # issue notes (computed facts, not opinions)
    notes = {
        "fnlwgt": "census sampling weight, not an attribute of the person; dropped",
        "education": "1:1 with education-num (redundant); dropped",
        "capital-gain": f"{int((raw['capital-gain'] == 99999).sum())} rows = 99999 (top-code); "
                        f"{100 * (raw['capital-gain'] == 0).mean():.1f}% zeros",
        "capital-loss": f"{100 * (raw['capital-loss'] == 0).mean():.1f}% zeros",
        "hours-per-week": f"{int((raw['hours-per-week'] == 99).sum())} rows = 99 (cap)",
        "age": f"{int((raw['age'] == 90).sum())} rows = 90 (top-code)",
        "relationship": "Husband/Wife level nearly determines sex (redundancy)",
        "native-country": "high cardinality, very rare levels -> grouped as infrequent",
        "class": "target; imbalanced",
    }
    aud["note"] = aud["column"].map(notes).fillna("")
    # verify the education <-> education-num mapping is one-to-one
    m = raw.groupby("education")["education-num"].nunique().max()
    m2 = raw.groupby("education-num")["education"].nunique().max()
    rel_sex = pd.crosstab(raw["relationship"], raw["sex"])

    cls = raw[TARGET].value_counts()
    summary = {
        "n_raw_rows": n_raw, "n_exact_duplicates": n_dup,
        "n_after_dedup": n_raw - n_dup,
        "n_rows_with_any_missing": int(raw.isna().any(axis=1).sum()),
        "class_counts": cls.to_dict(),
        "positive_rate": float((raw[TARGET] == POS_LABEL).mean()),
        "education_to_num_max_levels": int(m), "num_to_education_max_levels": int(m2),
        "dropped_columns": DROP_COLS,
    }
    save_json(summary, "q1_audit_summary")
    save_table(rel_sex.reset_index(), "q1_relationship_vs_sex",
               "Cross-tabulation of relationship and sex (raw data): the Husband/Wife "
               "levels almost determine sex.")

    show = aud[["column", "type", "missing", "missing_%", "n_unique", "min", "median", "max", "skew", "note"]]
    save_table(show, "q1_audit", "Dataset audit table for UCI Adult (raw, $n=%d$, %d exact "
               "duplicate rows)." % (n_raw, n_dup), float_fmt="%.2f",
               col_fmt="llrrrrrrrp{5.2cm}")

    # class distribution + numeric distributions figure
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.6))
    axes[0].bar(cls.index.astype(str), cls.values, color=PALETTE[:2], width=0.6)
    for i, v in enumerate(cls.values):
        axes[0].text(i, v, f"{v}\n({100 * v / n_raw:.1f}%)", ha="center", va="bottom", fontsize=7)
    axes[0].set_title("Class distribution")
    axes[0].set_ylim(0, cls.max() * 1.25)
    for ax, c in zip(axes[1:], ["age", "hours-per-week", "capital-gain"]):
        ax.hist(raw[c], bins=40, color=PALETTE[0])
        ax.set_title(c)
        if c == "capital-gain":
            ax.set_yscale("log")
    savefig(fig, "q1_distributions")

    miss = raw.isna().sum()
    miss = miss[miss > 0]
    # missingness vs target (is it informative?)
    mrows = []
    for c in miss.index:
        mrows.append({"column": c, "missing": int(miss[c]),
                      "P(>50K | missing)": (raw.loc[raw[c].isna(), TARGET] == POS_LABEL).mean(),
                      "P(>50K | observed)": (raw.loc[raw[c].notna(), TARGET] == POS_LABEL).mean()})
    save_table(pd.DataFrame(mrows), "q1_missing_vs_target",
               "Positive-class rate conditional on missingness: missingness is informative "
               "and is therefore kept as an explicit `Missing' category.")
    return summary


# --------------------------------------------------------------------------
# (b) Split + stratified vs random sampling
# --------------------------------------------------------------------------
def split_study():
    df = load_adult_clean()
    X_tr, X_va, X_te, y_tr, y_va, y_te = get_split(df)
    y = (df[TARGET] == POS_LABEL).astype(int).values
    sizes = pd.DataFrame({
        "partition": ["train", "validation", "test", "total"],
        "n": [len(y_tr), len(y_va), len(y_te), len(y)],
        "share": [len(y_tr) / len(y), len(y_va) / len(y), len(y_te) / len(y), 1.0],
        "n_pos (>50K)": [y_tr.sum(), y_va.sum(), y_te.sum(), y.sum()],
        "pos_rate": [y_tr.mean(), y_va.mean(), y_te.mean(), y.mean()],
    })
    save_table(sizes, "q1_split_sizes", "Fixed stratified 60/20/20 partition (seed 42), "
               "after removing exact duplicates.")

    p0 = y.mean()
    # rare covariate level to show stratifying on y does not balance covariates
    rare_mask = (df["native-country"] == "Germany").values
    q0 = rare_mask.mean()

    def one(n_sub, strat, seed):
        idx = np.arange(len(y))
        if n_sub < len(y):
            idx, _ = train_test_split(idx, train_size=n_sub, random_state=seed, stratify=y)
        yy = y[idx]
        s = yy if strat else None
        i_tmp, i_te = train_test_split(idx, test_size=0.2, random_state=seed + 1, stratify=s)
        s2 = y[i_tmp] if strat else None
        i_tr, i_va = train_test_split(i_tmp, test_size=0.25, random_state=seed + 2, stratify=s2)
        dev = [abs(y[i].mean() - p0) for i in (i_tr, i_va, i_te)]
        cov = abs(rare_mask[i_te].mean() - q0)
        return max(dev), abs(y[i_te].mean() - p0), cov

    rows, raw_dev = [], {}
    R = 500
    for n_sub in [len(y), 2000, 200]:
        for strat in [False, True]:
            res = np.array([one(n_sub, strat, s) for s in range(R)])
            raw_dev[(n_sub, strat)] = res[:, 1]
            rows.append({"n_rows": n_sub, "sampling": "stratified" if strat else "random",
                         "mean |dev| test pos-rate (pp)": 100 * res[:, 1].mean(),
                         "95th pct |dev| test (pp)": 100 * np.percentile(res[:, 1], 95),
                         "max |dev| any partition (pp)": 100 * res[:, 0].max(),
                         "mean |dev| covariate 'Germany' share in test (pp)": 100 * res[:, 2].mean()})
    tab = pd.DataFrame(rows)
    save_table(tab, "q1_strat_vs_random", f"Class-proportion deviation (percentage points) "
               f"from the overall positive rate ({100 * p0:.2f}\\%) over {R} repeated 60/20/20 "
               "splits, for the full data and for two sub-sampled sizes. The last column "
               "tracks a rare covariate level that stratification on $y$ does not control.",
               float_fmt="%.3f")

    fig, axes = plt.subplots(1, 3, figsize=(11, 2.8), sharey=False)
    for ax, n_sub in zip(axes, [len(y), 2000, 200]):
        for k, strat in enumerate([False, True]):
            ax.hist(100 * raw_dev[(n_sub, strat)], bins=30, alpha=0.75, color=PALETTE[k],
                    label="stratified" if strat else "random")
        ax.set_title(f"n = {n_sub}")
        ax.set_xlabel("|test pos-rate - overall| (pp)")
    axes[0].set_ylabel(f"count over {R} splits")
    axes[0].legend()
    savefig(fig, "q1_strat_vs_random")
    return sizes


# --------------------------------------------------------------------------
# (c) Pipeline description
# --------------------------------------------------------------------------
def pipeline_description():
    X_tr, X_va, X_te, y_tr, y_va, y_te = get_split()
    out = []
    for name, p in [("linear / k-NN / GaussianNB (one-hot + scaled)", prep_linear()),
                    ("tree models (ordinal, unscaled)", prep_tree()),
                    ("CategoricalNB (binned + ordinal)", prep_categorical_nb())]:
        Z = p.fit(X_tr).transform(X_va)
        out.append({"representation": name, "n_output_features": Z.shape[1],
                    "NaN after transform (val)": int(np.isnan(np.asarray(Z, float)).sum())})
    # unknown-category check: categories present in val but never in train
    unk = {c: sorted(set(X_va[c].dropna()) - set(X_tr[c].dropna())) for c in CAT_COLS}
    unk = {k: v for k, v in unk.items() if v}
    save_json({"unknown_levels_in_validation": unk}, "q1_unknown_levels")
    save_table(pd.DataFrame(out), "q1_representations",
               "Output dimensionality of the three leakage-safe preprocessing pipelines "
               "(fitted on the training partition, applied to validation).")

    fam = pd.DataFrame([
        ["Logistic Regression", "median", "z-score (+log1p money cols)", "one-hot, 'Missing' level, infrequent<20", "yes: penalty and gradient scale-sensitive"],
        ["k-NN", "median", "z-score (+log1p money cols)", "one-hot, 'Missing' level, infrequent<20", "yes: distances scale-sensitive"],
        ["Gaussian NB", "median", "z-score", "one-hot", "not needed (per-feature Gaussians) but harmless"],
        ["Categorical NB", "median", "quantile binning", "ordinal codes, unknown->own code", "binning replaces scaling"],
        ["Tree / RF / AdaBoost / GB", "median", "none", "ordinal codes, unknown->-1", "no: splits are scale-invariant"],
    ], columns=["model family", "numeric imputation", "numeric transform", "categorical encoding", "scaling relevant?"])
    save_table(fam, "q1_transform_by_family", "Transformations applied per model family. "
               "All transformers are fitted on training data only (inside each CV training fold).",
               col_fmt="p{2.6cm}p{1.6cm}p{2.6cm}p{3.6cm}p{3.6cm}")


# --------------------------------------------------------------------------
# (d) Controlled leakage demonstration
# --------------------------------------------------------------------------
def leakage_demo():
    X_tr, X_va, X_te, y_tr, y_va, y_te = get_split()
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    lr = lambda: LogisticRegression(max_iter=2000)
    rows = []

    # D1: preprocessing (imputation/scaling/encoding) fitted on all training rows before CV
    valid = Pipeline([("prep", prep_linear()), ("clf", lr())])
    s_valid = cross_val_score(valid, X_tr, y_tr, cv=cv, scoring="f1_macro")
    Z_all = prep_linear().fit_transform(X_tr)            # INVALID: sees held-out folds
    s_inv = cross_val_score(lr(), Z_all, y_tr, cv=cv, scoring="f1_macro")
    rows.append(["D1 preprocessing on all rows", "full train", s_valid.mean(), s_valid.std(),
                 s_inv.mean(), s_inv.std()])

    # D2: supervised feature selection on all rows (small n, many candidate features)
    n_small, n_noise, k = 500, 2000, 20
    res_v, res_i, res_v_true, res_i_true = [], [], [], []
    for rep in range(10):
        r = np.random.default_rng(SEED + rep)
        idx = r.choice(len(y_tr), n_small, replace=False)
        Z = prep_linear().fit_transform(X_tr.iloc[idx])
        noise = r.standard_normal((n_small, n_noise))
        Xs = np.hstack([noise])                  # pure noise: true signal is zero
        ys = y_tr[idx]
        pipe_ok = Pipeline([("sel", SelectKBest(f_classif, k=k)), ("clf", lr())])
        res_v.append(cross_val_score(pipe_ok, Xs, ys, cv=cv, scoring="f1_macro").mean())
        sel = SelectKBest(f_classif, k=k).fit(Xs, ys)      # INVALID: uses held-out labels
        res_i.append(cross_val_score(lr(), sel.transform(Xs), ys, cv=cv, scoring="f1_macro").mean())
        # real features + noise
        Xr = np.hstack([Z, noise])
        res_v_true.append(cross_val_score(pipe_ok, Xr, ys, cv=cv, scoring="f1_macro").mean())
        sel2 = SelectKBest(f_classif, k=k).fit(Xr, ys)
        res_i_true.append(cross_val_score(lr(), sel2.transform(Xr), ys, cv=cv, scoring="f1_macro").mean())
    rows.append(["D2 SelectKBest on all rows (pure noise, n=500, p=2000)", "10 subsamples",
                 np.mean(res_v), np.std(res_v), np.mean(res_i), np.std(res_i)])
    rows.append(["D2' SelectKBest on all rows (real + 2000 noise, n=500)", "10 subsamples",
                 np.mean(res_v_true), np.std(res_v_true), np.mean(res_i_true), np.std(res_i_true)])

    # D3: target-derived feature: target encoding of a high-cardinality crossed key
    def key(X):
        return (X["occupation"].fillna("Missing").astype(str) + "|" +
                X["native-country"].fillna("Missing").astype(str) + "|" +
                X["education-num"].astype(str) + "|" + (X["age"] // 5).astype(str) + "|" +
                X["hours-per-week"].astype(str))
    k_tr, k_va = key(X_tr), key(X_va)
    X3_tr = X_tr.assign(combo=k_tr.values)
    X3_va = X_va.assign(combo=k_va.values)
    num_prep = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", StandardScaler())])
    valid3 = Pipeline([("prep", ColumnTransformer([
        ("num", num_prep, NUM_COLS),
        ("te", TargetEncoder(cv=StratifiedKFold(5, shuffle=True, random_state=SEED)), ["combo"])])),
        ("clf", lr())])
    s_valid3 = cross_val_score(valid3, X3_tr, y_tr, cv=cv, scoring="f1_macro")
    # INVALID: in-sample mean target per key computed on ALL training rows (incl. held-out fold)
    te_all = pd.Series(y_tr, index=X_tr.index).groupby(k_tr.values).transform("mean").values
    X3_inv = np.column_stack([num_prep.fit_transform(X_tr[NUM_COLS]), te_all])
    s_inv3 = cross_val_score(lr(), X3_inv, y_tr, cv=cv, scoring="f1_macro")
    rows.append(["D3 target encoding on all rows (crossed key, %d levels)" % k_tr.nunique(),
                 "full train", s_valid3.mean(), s_valid3.std(), s_inv3.mean(), s_inv3.std()])

    # Reality check on the untouched VALIDATION partition: refit each procedure on train,
    # score on validation (the validation rows were never seen by any transformer).
    real = {}
    m = valid.fit(X_tr, y_tr)
    real["D1 valid"] = f1_score(y_va, m.predict(X_va), average="macro")
    real["D1 invalid"] = real["D1 valid"]  # identical model once fitted on train only
    m3 = valid3.fit(X3_tr, y_tr)
    real["D3 valid"] = f1_score(y_va, m3.predict(X3_va), average="macro")
    # invalid procedure deployed: in-sample TE map from train applied to validation keys
    te_map = pd.Series(y_tr).groupby(k_tr.values).mean()
    te_va = k_va.map(te_map).fillna(y_tr.mean()).values
    clf_inv = lr().fit(X3_inv, y_tr)
    X3_va_inv = np.column_stack([num_prep.fit(X_tr[NUM_COLS]).transform(X_va[NUM_COLS]), te_va])
    real["D3 invalid"] = f1_score(y_va, clf_inv.predict(X3_va_inv), average="macro")
    save_json({"validation_macro_f1": real,
               "D3_n_levels": int(k_tr.nunique()),
               "D3_share_singleton_levels": float((k_tr.value_counts() == 1).sum() / k_tr.nunique()),
               "D2_noise_scores_valid": res_v, "D2_noise_scores_invalid": res_i}, "q1_leakage")

    tab = pd.DataFrame(rows, columns=["experiment", "data", "VALID CV macro-F1", "std",
                                      "INVALID CV macro-F1", "std "])
    tab["optimism (invalid - valid)"] = tab["INVALID CV macro-F1"] - tab["VALID CV macro-F1"]
    save_table(tab, "q1_leakage", "Controlled leakage demonstration: 5-fold stratified CV "
               "macro-F1 on the training partition. INVALID procedures are deliberately "
               "wrong and are used only to demonstrate leakage.",
               col_fmt="p{5cm}lrrrrr")
    va = pd.DataFrame([{"procedure": k, "validation macro-F1": v} for k, v in real.items()])
    save_table(va, "q1_leakage_validation", "Reality check: the same procedures refitted on "
               "the training partition and scored once on the validation partition.")

    fig, ax = plt.subplots(figsize=(7, 2.8))
    labels = ["D1 prep.", "D2 noise", "D2' real+noise", "D3 target enc."]
    xv = np.arange(len(labels))
    ax.bar(xv - 0.18, tab["VALID CV macro-F1"], 0.34, color=PALETTE[0], label="valid pipeline",
           yerr=tab["std"], capsize=3)
    ax.bar(xv + 0.18, tab["INVALID CV macro-F1"], 0.34, color=PALETTE[1],
           label="INVALID (leaky) procedure", yerr=tab["std "], capsize=3)
    ax.set_xticks(xv, labels)
    ax.set_ylabel("CV macro-F1")
    ax.set_ylim(0.3, 1.0)
    ax.axhline(0.5, color=TEXT2, lw=0.8, ls=":")
    ax.legend(loc="upper left", ncol=2)
    savefig(fig, "q1_leakage")


# --------------------------------------------------------------------------
# (e) Protocol diagram
# --------------------------------------------------------------------------
def protocol_diagram():
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef4fc", ec=PALETTE[0], fs=7.5, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                color=TEXT, weight="bold" if bold else "normal", wrap=True)

    def arrow(x1, y1, x2, y2, text=""):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1))
        if text:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.8, text, fontsize=6.5, color=TEXT2, ha="center")

    box(2, 37, 17, 7, "UCI Adult raw\n48,842 rows, 14 attr.", bold=True)
    box(25, 37, 22, 7, "Audit; drop 52 exact duplicates;\ndrop fnlwgt, education")
    box(53, 37, 22, 7, "Stratified split on y\nseed = 42, 60 / 20 / 20")
    arrow(19.8, 40.5, 24.2, 40.5)
    arrow(47.8, 40.5, 52.2, 40.5)
    box(2, 25, 20, 5, "TRAIN 60%  (29,274)", fc="#e6f7f2", ec=PALETTE[2], bold=True)
    box(27, 25, 20, 5, "VALIDATION 20%  (9,758)", fc="#fff6e0", ec=PALETTE[3], bold=True)
    box(77, 25, 20, 5, "TEST 20%  (9,758) - locked", fc="#fdeaea", ec=PALETTE[7], bold=True)
    arrow(60, 36.4, 13, 30.8)
    arrow(64, 36.4, 37, 30.8)
    arrow(70, 36.4, 87, 30.8)
    box(1, 7, 22, 12, "Pipelines fitted on TRAIN only\n(impute, encode, scale/bin)\ninside every CV fold.\n"
        "Q1 leakage demo: 5-fold CV\non TRAIN", fs=7)
    box(26, 7, 22, 12, "Q2 / Q4: fit grid on TRAIN,\nselect by VALIDATION\nmacro-F1. Q2e errors and\n"
        "Q4e permutation importance\non VALIDATION", fs=7)
    box(51, 7, 22, 12, "Q5: freeze configs;\n5-fold CV on TRAIN+VAL;\nrobustness + paired bootstrap\n"
        "on VAL; multi-criteria\nselection rule", fs=7)
    box(76, 7, 22, 12, "Refit frozen candidates\non TRAIN+VAL;\nevaluate ONCE on TEST;\nreport selected model",
        fc="#fdeaea", ec=PALETTE[7], fs=7)
    arrow(12, 24.4, 12, 19.6)
    arrow(37, 24.4, 37, 19.6)
    arrow(87, 24.4, 87, 19.6)
    arrow(23.6, 13, 25.4, 13)
    arrow(48.6, 13, 50.4, 13)
    arrow(73.6, 13, 75.4, 13)
    ax.text(50, 1.5, "Rule: no test label is read before the frozen evaluation; the test set never "
            "influences preprocessing, tuning or selection.", fontsize=7.5, color=PALETTE[7], ha="center")
    savefig(fig, "q1_protocol")


if __name__ == "__main__":
    print(audit())
    print(split_study())
    pipeline_description()
    leakage_demo()
    protocol_diagram()
    print("Q1 done")
