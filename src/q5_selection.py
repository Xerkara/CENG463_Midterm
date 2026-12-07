"""Question 5 - Robustness, statistical comparison and model selection (Adult).

Order of operations (enforced by the code):
  1. load frozen hyper-parameters from Q2/Q4 artifacts
  2. 5-fold CV on TRAIN+VALIDATION (a)
  3. robustness study on VALIDATION (b), paired bootstrap on VALIDATION / OOF (c)
  4. multi-criteria table + sensitivity analysis -> selection rule applied (d)
  5. write frozen.json (configs, weights, rule, selected model) BEFORE reading test labels
  6. single final evaluation on TEST (e)
"""
from __future__ import annotations

import datetime as dt

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from common import (ART, CAT_COLS, FEATURES, NUM_COLS, PALETTE, SEED, TEXT2, Timer, clf_metrics,
                    get_score, get_split, load_json, plot_confusion, save_json, save_table, savefig)
from models import build

# --- Author-assigned ordinal scores in [0,1] (higher = better). These are design
# --- judgements, stated explicitly so that the sensitivity analysis can vary them.
INTERPRETABILITY = {"LogReg": 0.90, "NaiveBayes": 0.80, "DecisionTree": 0.60, "kNN": 0.40,
                    "AdaBoost": 0.35, "RandomForest": 0.25, "GradBoost": 0.25}
SIMPLICITY = {"LogReg": 0.90, "NaiveBayes": 0.90, "DecisionTree": 0.90, "kNN": 0.80,
              "RandomForest": 0.70, "AdaBoost": 0.60, "GradBoost": 0.50}
WEIGHTS = {"performance": 0.40, "robustness": 0.20, "interpretability": 0.15, "cost": 0.15,
           "simplicity": 0.10}
NOISE_SEV = [0.0, 0.1, 0.25, 0.5, 1.0]
MISS_SEV = [0.0, 0.1, 0.25, 0.5]
B = 10_000


def candidates():
    q2, q4 = load_json("q2_best_params"), load_json("q4_best_params")
    return {"LogReg": q2["LogReg"], "NaiveBayes": q2["NaiveBayes"], "kNN": q2["kNN"],
            "DecisionTree": q4["DecisionTree"], "RandomForest": q4["RandomForest"],
            "AdaBoost": q4["AdaBoost"], "GradBoost": q4["GradBoost"]}


# ------------------------------------------------------------------ (a)
def cross_validation(C, X_dev, y_dev):
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    fold_rows, oof = [], {m: np.zeros(len(y_dev), int) for m in C}
    times = {m: {"fit": [], "pred": []} for m in C}
    for k, (tr, te) in enumerate(cv.split(X_dev, y_dev)):
        for name, p in C.items():
            m = build(name, dict(p))
            with Timer() as tf:
                m.fit(X_dev.iloc[tr], y_dev[tr])
            with Timer() as tp:
                pr = m.predict(X_dev.iloc[te])
            oof[name][te] = pr
            times[name]["fit"].append(tf.dt)
            times[name]["pred"].append(tp.dt / len(te) * 1e6)  # ms per 1k rows
            fold_rows.append({"fold": k + 1, "model": name, "macro_f1": f1_score(y_dev[te], pr, average="macro"),
                              "accuracy": (pr == y_dev[te]).mean()})
        print("fold", k + 1, "done")
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(ART / "q5_cv_folds.csv", index=False)
    s = folds.groupby("model").agg(cv_macro_f1_mean=("macro_f1", "mean"), cv_macro_f1_std=("macro_f1", "std"),
                                   cv_acc_mean=("accuracy", "mean"), cv_acc_std=("accuracy", "std")).reset_index()
    s["fit time (s)"] = [np.mean(times[m]["fit"]) for m in s.model]
    s["inference (ms / 1k rows)"] = [np.mean(times[m]["pred"]) for m in s.model]
    s = s.sort_values("cv_macro_f1_mean", ascending=False)
    wide = folds.pivot(index="model", columns="fold", values="macro_f1")
    wide.columns = [f"fold {c}" for c in wide.columns]
    s = s.merge(wide.reset_index(), on="model")
    save_table(s, "q5_cv", "Frozen candidates: 5-fold stratified CV on train+validation "
               f"($n={len(y_dev)}$), macro-F1 per fold, mean and standard deviation; mean fit and inference times.",
               float_fmt="%.4f")
    fig, ax = plt.subplots(figsize=(7, 3))
    order = list(s.model)
    for i, m in enumerate(order):
        v = folds[folds.model == m].macro_f1.values
        ax.scatter(np.full(5, i), v, color=PALETTE[i % 8], s=18, zorder=3)
        ax.errorbar(i + 0.15, v.mean(), yerr=v.std(ddof=1), fmt="o", color="#191919", ms=4, capsize=3)
    ax.set_xticks(range(len(order)), order, rotation=20)
    ax.set_ylabel("macro-F1 (5 folds; black = mean ± sd)")
    savefig(fig, "q5_cv")
    return s, oof, times


# ------------------------------------------------------------------ (b)
def robustness(C, X_tr, y_tr, X_va, y_va):
    fitted = {n: build(n, dict(p)).fit(X_tr, y_tr) for n, p in C.items()}
    rng = np.random.default_rng(SEED)
    sd = X_tr[NUM_COLS].std()
    base_noise = rng.standard_normal((len(X_va), len(NUM_COLS)))   # shared by all models and severities
    base_mask = rng.random((len(X_va), len(FEATURES)))             # shared uniform draws -> nested masks
    rows = []
    for s in NOISE_SEV:
        Xc = X_va.copy()
        Xc[NUM_COLS] = X_va[NUM_COLS].values + s * base_noise * sd.values
        for n, m in fitted.items():
            rows.append({"scenario": "gaussian noise on numeric (x train std)", "severity": s, "model": n,
                         "macro_f1": f1_score(y_va, m.predict(Xc), average="macro")})
    for r in MISS_SEV:
        Xc = X_va.copy().astype(object)
        mask = base_mask < r
        for j, f in enumerate(FEATURES):
            Xc.loc[mask[:, j], f] = np.nan
        Xc[NUM_COLS] = Xc[NUM_COLS].astype(float)
        for n, m in fitted.items():
            rows.append({"scenario": "MCAR missing-feature rate", "severity": r, "model": n,
                         "macro_f1": f1_score(y_va, m.predict(Xc), average="macro")})
    rob = pd.DataFrame(rows)
    rob.to_csv(ART / "q5_robustness_long.csv", index=False)
    tabs = []
    for sc in rob.scenario.unique():
        t = rob[rob.scenario == sc].pivot(index="model", columns="severity", values="macro_f1")
        t.columns = [f"{sc.split()[0]} {c}" for c in t.columns]
        tabs.append(t)
    tab = pd.concat(tabs, axis=1)
    save_table(tab.reset_index(), "q5_robustness", "Validation macro-F1 under corruption. Gaussian noise: "
               "$x + s\\,\\sigma_{train}\\,\\varepsilon$ on the five numeric features; MCAR: each cell of all 12 "
               "features set missing with the given rate. Identical perturbations for all models (seed 42).",
               float_fmt="%.3f")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3))
    for ax, sc in zip(axes, rob.scenario.unique()):
        for i, n in enumerate(C):
            d = rob[(rob.scenario == sc) & (rob.model == n)]
            ax.plot(d.severity, d.macro_f1, marker="o", color=PALETTE[i % 8], label=n)
        ax.set_xlabel("severity"); ax.set_ylabel("validation macro-F1"); ax.set_title(sc)
    axes[1].legend(fontsize=7, loc="lower left")
    savefig(fig, "q5_robustness")
    # robustness score: mean retained fraction of clean macro-F1 across non-zero severities, both scenarios
    ret = {}
    for n in C:
        vals = []
        for sc in rob.scenario.unique():
            d = rob[(rob.scenario == sc) & (rob.model == n)].set_index("severity").macro_f1
            vals += list(d.iloc[1:] / d.iloc[0])
        ret[n] = float(np.mean(vals))
    preds = {n: m.predict(X_va) for n, m in fitted.items()}
    return ret, preds, fitted


# ------------------------------------------------------------------ (c)
def paired_bootstrap(y, pa, pb, B=B, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(B)
    for b in range(B):
        i = rng.integers(0, n, n)
        diffs[b] = f1_score(y[i], pa[i], average="macro") - f1_score(y[i], pb[i], average="macro")
    obs = f1_score(y, pa, average="macro") - f1_score(y, pb, average="macro")
    return obs, diffs


def bootstrap_study(cv_summary, val_preds, y_va, oof, y_dev):
    order = list(cv_summary.model)
    best, second = order[0], order[1]
    ens = [m for m in order if m in ("RandomForest", "AdaBoost", "GradBoost")][0]
    pairs = [(best, second), (ens, "LogReg"), ("RandomForest", "DecisionTree")]
    pairs = list(dict.fromkeys(pairs))
    rows, store = [], {}
    for a, b in pairs:
        for src, y, P in [("validation (models fit on train)", y_va, val_preds), ("OOF on train+val (5-fold)", y_dev, oof)]:
            obs, d = paired_bootstrap(y, P[a], P[b])
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append({"A": a, "B": b, "predictions": src, "n (sampling units)": len(y),
                         "observed diff (A-B)": obs, "95% CI low": lo, "95% CI high": hi,
                         "P*(diff<=0)": (d <= 0).mean(),
                         "disagreements": int((P[a] != P[b]).sum())})
            store[(a, b, src)] = d
    save_table(pd.DataFrame(rows), "q5_bootstrap", f"Paired bootstrap of the macro-F1 difference: "
               f"sampling unit = individual example, {B} resamples, percentile 95\\% CI; both models are "
               "scored on the same resampled indices.", float_fmt="%.4f", col_fmt="llp{3cm}rrrrrr")
    fig, axes = plt.subplots(1, len(pairs), figsize=(4 * len(pairs), 2.8))
    for ax, (a, b) in zip(np.atleast_1d(axes), pairs):
        d = store[(a, b, "validation (models fit on train)")]
        ax.hist(d, bins=60, color=PALETTE[0])
        lo, hi = np.percentile(d, [2.5, 97.5])
        for v in (lo, hi):
            ax.axvline(v, color=PALETTE[1], ls="--", lw=1)
        ax.axvline(0, color=TEXT2, lw=1)
        ax.set_title(f"{a} - {b}", fontsize=9); ax.set_xlabel("macro-F1 difference (validation)")
    savefig(fig, "q5_bootstrap")


# ------------------------------------------------------------------ (d)
def mcda(cv_summary, robust, cands):
    s = cv_summary.set_index("model")
    raw = pd.DataFrame({
        "performance (CV macro-F1)": s.cv_macro_f1_mean,
        "robustness (retained F1)": pd.Series(robust),
        "interpretability (ordinal)": pd.Series(INTERPRETABILITY),
        "cost log10(fit s + infer s/10k rows)": np.log10(s["fit time (s)"] + s["inference (ms / 1k rows)"] * 10 / 1000),
        "simplicity (ordinal)": pd.Series(SIMPLICITY),
    }).loc[list(cands)]
    norm = pd.DataFrame(index=raw.index)
    keys = list(WEIGHTS)
    for k, col in zip(keys, raw.columns):
        v = raw[col]
        z = (v - v.min()) / (v.max() - v.min()) if v.max() > v.min() else v * 0 + 1
        norm[k] = 1 - z if k == "cost" else z
    w = pd.Series(WEIGHTS)
    norm["weighted score"] = norm[keys].values @ w.values
    norm = norm.sort_values("weighted score", ascending=False)
    selected = norm.index[0]
    out = raw.join(norm.add_prefix("norm "), how="left").loc[norm.index]
    save_table(out.reset_index(names="model"), "q5_mcda", "Multi-criteria selection table: raw criteria, "
               "min-max normalised scores (cost inverted) and weighted score with default weights "
               + ", ".join(f"{k}={v}" for k, v in WEIGHTS.items()) + ".", float_fmt="%.3f")

    # sensitivity analysis
    def winner(wv):
        sc = norm[keys].values @ np.asarray(wv)
        return norm.index[int(np.argmax(sc))]
    rows = []
    for k in keys:
        for f in [0.0, 0.5, 1.5, 2.0]:
            wv = w.copy(); wv[k] *= f; wv = wv / wv.sum()
            rows.append({"perturbation": f"{k} x{f}", **{kk: round(wv[kk], 3) for kk in keys}, "winner": winner(wv.values)})
    named = {"equal weights": [0.2] * 5, "performance only": [1, 0, 0, 0, 0],
             "performance+robustness": [0.5, 0.5, 0, 0, 0], "deployment (cost-heavy)": [0.3, 0.1, 0.1, 0.4, 0.1],
             "explainability-first": [0.3, 0.1, 0.4, 0.1, 0.1]}
    for nm, wv in named.items():
        wv = np.array(wv) / np.sum(wv)
        rows.append({"perturbation": nm, **{kk: round(x, 3) for kk, x in zip(keys, wv)}, "winner": winner(wv)})
    save_table(pd.DataFrame(rows), "q5_sensitivity", "Sensitivity of the selected model to the weights "
               "(one-at-a-time scaling, renormalised, and named weighting scenarios).", float_fmt="%.3f")
    rng = np.random.default_rng(SEED)
    W = rng.dirichlet(np.ones(5), 5000)
    wins = pd.Series([winner(x) for x in W]).value_counts(normalize=True)
    wins = wins.rename("share of 5000 Dirichlet(1,...,1) weight draws").rename_axis("model").reset_index()
    save_table(wins,
               "q5_dirichlet", "Win frequency under uniformly random weight vectors.", float_fmt="%.3f")
    fig, ax = plt.subplots(figsize=(6.5, 3))
    sc = norm[keys]
    left = np.zeros(len(sc))
    for i, k in enumerate(keys):
        vals = sc[k].values * w[k]
        ax.barh(sc.index, vals, left=left, color=PALETTE[i], label=f"{k} (w={w[k]})", edgecolor="white", linewidth=1)
        left += vals
    ax.invert_yaxis(); ax.set_xlabel("weighted score contribution"); ax.legend(fontsize=7, loc="lower right")
    savefig(fig, "q5_mcda")
    return selected, out


# ------------------------------------------------------------------ (e)
def final_test(C, selected, X_dev, y_dev, X_te, y_te):
    rows, preds = [], {}
    allc = {"Dummy": {}, **C}
    rng = np.random.default_rng(SEED)
    idx = [rng.integers(0, len(y_te), len(y_te)) for _ in range(2000)]
    for n, p in allc.items():
        m = build(n, dict(p)).fit(X_dev, y_dev)
        pr = m.predict(X_te)
        sc = get_score(m, X_te) if n != "Dummy" else None
        preds[n] = pr
        met = clf_metrics(y_te, pr, sc)
        bs = np.array([f1_score(y_te[i], pr[i], average="macro") for i in idx])
        rows.append({"model": n + ("  [SELECTED]" if n == selected else ""), "accuracy": met["accuracy"],
                     "macro_f1": met["macro_f1"], "macro_f1 95% CI": f"[{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]",
                     "F1 <=50K": met["f1_neg"], "F1 >50K": met["f1_pos"], "recall >50K": met["rec_pos"],
                     "roc_auc": met.get("roc_auc", np.nan), "pr_auc": met.get("pr_auc", np.nan)})
    save_table(pd.DataFrame(rows), "q5_test", "Single final evaluation on the untouched test partition "
               f"($n={len(y_te)}$). All frozen candidates refitted on train+validation; 95\\% CI from 2000 "
               "bootstrap resamples of test examples (descriptive only).", float_fmt="%.4f")
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    plot_confusion(axes[0], y_te, preds[selected], f"{selected} (selected) - TEST")
    plot_confusion(axes[1], y_te, preds["LogReg"], "LogReg - TEST")
    savefig(fig, "q5_test_confusion")


def main():
    X_tr, X_va, X_te, y_tr, y_va, y_te = get_split()
    X_dev = pd.concat([X_tr, X_va])
    y_dev = np.concatenate([y_tr, y_va])
    C = candidates()
    cv_summary, oof, _ = cross_validation(C, X_dev, y_dev)
    robust, val_preds, _ = robustness(C, X_tr, y_tr, X_va, y_va)
    bootstrap_study(cv_summary, val_preds, y_va, oof, y_dev)
    selected, _ = mcda(cv_summary, robust, C)
    save_json({"frozen_at": dt.datetime.now().isoformat(timespec="seconds"), "configs": C,
               "weights": WEIGHTS, "interpretability": INTERPRETABILITY, "simplicity": SIMPLICITY,
               "rule": "argmax of weighted min-max normalised criteria (default weights); "
                       "ties -> higher CV macro-F1", "selected": selected,
               "threshold": 0.5, "refit_on": "train+validation"}, "frozen")
    final_test(C, selected, X_dev, y_dev, X_te, y_te)
    print("selected:", selected, "\nQ5 done")


if __name__ == "__main__":
    main()
