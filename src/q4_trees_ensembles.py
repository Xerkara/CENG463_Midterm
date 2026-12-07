"""Question 4 - Decision trees, bagging and boosting (Adult).

Same protocol as Q2: fit on TRAIN, select by VALIDATION macro-F1; the test
partition is never touched here."""
from __future__ import annotations

import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, log_loss
from sklearn.tree import DecisionTreeClassifier, plot_tree

from common import (ART, CAT_COLS, FEATURES, N_JOBS, NUM_COLS, PALETTE, SEED, TAB, TEXT2, Timer,
                    clf_metrics, get_score, get_split, load_json, prep_tree, save_json,
                    save_table, savefig)
from models import build


def fit_eval(fam, params, X_tr, y_tr, X_va, y_va):
    m = build(fam, params)
    with Timer() as tf:
        m.fit(X_tr, y_tr)
    tr = f1_score(y_tr, m.predict(X_tr), average="macro")
    with Timer() as tp:
        pv = m.predict(X_va)
    return m, tr, f1_score(y_va, pv, average="macro"), tf.dt, tp.dt


# ------------------------------------------------------------------ (b) single tree
def decision_tree(X_tr, y_tr, X_va, y_va):
    rows = []
    grid = itertools.product(["gini", "entropy"], [3, 5, 8, 12, 16, None], [1, 5, 20, 50, 100],
                             [0.0, 1e-4, 5e-4, 1e-3])
    for crit, md, msl, ccp in grid:
        p = {"criterion": crit, "max_depth": md, "min_samples_leaf": msl, "ccp_alpha": ccp}
        m, tr, va, tf, _ = fit_eval("DecisionTree", p, X_tr, y_tr, X_va, y_va)
        rows.append({**p, "train_macro_f1": tr, "val_macro_f1": va,
                     "n_leaves": m.named_steps["clf"].get_n_leaves(), "fit_s": tf})
    g = pd.DataFrame(rows)
    g["max_depth"] = g["max_depth"].astype(object).where(g["max_depth"].notna(), "None")
    g.to_csv(TAB / "q4_dt_grid.csv", index=False)
    best = g.loc[g.val_macro_f1.idxmax()]
    bp = {"criterion": best.criterion, "max_depth": None if best.max_depth == "None" else int(best.max_depth),
          "min_samples_leaf": int(best.min_samples_leaf), "ccp_alpha": float(best.ccp_alpha)}
    crit_tab = (g.sort_values("val_macro_f1", ascending=False).groupby("criterion").head(1)
                [["criterion", "max_depth", "min_samples_leaf", "ccp_alpha", "n_leaves",
                  "train_macro_f1", "val_macro_f1"]])
    save_table(crit_tab, "q4_dt_criterion", "Best decision tree per split criterion (grid: max\\_depth "
               "$\\times$ min\\_samples\\_leaf $\\times$ ccp\\_alpha, selected on validation macro-F1).")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    for i, crit in enumerate(["gini", "entropy"]):
        d = g[(g.criterion == crit) & (g.min_samples_leaf == 1) & (g.ccp_alpha == 0)].copy()
        x = np.arange(len(d))
        axes[0].plot(x, d.train_macro_f1, color=PALETTE[i], ls="--", marker="o", label=f"{crit} train")
        axes[0].plot(x, d.val_macro_f1, color=PALETTE[i], marker="o", label=f"{crit} val")
        axes[0].set_xticks(x, d.max_depth.astype(str))
    axes[0].set_xlabel("max_depth (min_samples_leaf=1, ccp=0)"); axes[0].set_ylabel("macro-F1")
    axes[0].legend(fontsize=7); axes[0].set_title("Depth: train vs validation")
    d = g[(g.criterion == bp["criterion"]) & (g.ccp_alpha == 0) & (g.max_depth == "None")]
    axes[1].plot(d.min_samples_leaf, d.train_macro_f1, color=PALETTE[0], ls="--", marker="o", label="train")
    axes[1].plot(d.min_samples_leaf, d.val_macro_f1, color=PALETTE[1], marker="o", label="validation")
    axes[1].set_xscale("log"); axes[1].set_xlabel("min_samples_leaf (depth=None)"); axes[1].legend()
    axes[1].set_title(f"Leaf size ({bp['criterion']})")
    d = g[(g.criterion == bp["criterion"]) & (g.min_samples_leaf == 1) & (g.max_depth == "None")]
    axes[2].plot(d.ccp_alpha.astype(str), d.train_macro_f1, color=PALETTE[0], ls="--", marker="o", label="train")
    axes[2].plot(d.ccp_alpha.astype(str), d.val_macro_f1, color=PALETTE[1], marker="o", label="validation")
    axes[2].set_xlabel("ccp_alpha (depth=None, leaf=1)"); axes[2].legend(); axes[2].set_title("Cost-complexity pruning")
    savefig(fig, "q4_dt_tuning")

    # small interpretable tree (depth 3) + decision paths with categories decoded
    small = build("DecisionTree", {"criterion": bp["criterion"], "max_depth": 3, "min_samples_leaf": 50}).fit(X_tr, y_tr)
    prep, clf = small.named_steps["prep"], small.named_steps["clf"]
    names = list(prep.get_feature_names_out())
    cats = dict(zip(CAT_COLS, prep.named_transformers_["cat"].named_steps["ord"].categories_))
    fig, ax = plt.subplots(figsize=(14, 5.5))
    plot_tree(clf, feature_names=names, class_names=["<=50K", ">50K"], filled=True, impurity=True,
              proportion=False, rounded=True, fontsize=7, ax=ax)
    savefig(fig, "q4_small_tree")

    t = clf.tree_
    paths = []

    def cond(f, thr, left):
        nm = names[f]
        if nm in cats:
            levels = list(cats[nm])
            chosen = [lv for k, lv in enumerate(levels) if (k <= thr) == left]
            txt = ", ".join(map(str, chosen))
            return f"{nm} in {{{txt[:60] + ('...' if len(txt) > 60 else '')}}}"
        return f"{nm} {'<=' if left else '>'} {thr:.1f}"

    def walk(node, rules):
        if t.children_left[node] == -1:
            v = t.value[node][0]
            v = v / v.sum()
            paths.append({"leaf": node, "rule": " AND ".join(rules), "n_train": int(t.n_node_samples[node]),
                          "P(>50K)": v[1], "predicted": ">50K" if v[1] > 0.5 else "<=50K"})
            return
        f, thr = t.feature[node], t.threshold[node]
        walk(t.children_left[node], rules + [cond(f, thr, True)])
        walk(t.children_right[node], rules + [cond(f, thr, False)])
    walk(0, [])
    pv = small.predict(X_va)
    save_table(pd.DataFrame(paths), "q4_tree_paths", "All decision paths of the depth-3 tree "
               f"(criterion={bp['criterion']}, min\\_samples\\_leaf=50; validation macro-F1 "
               f"{f1_score(y_va, pv, average='macro'):.3f}). Ordinal codes decoded back to category sets.",
               float_fmt="%.3f", col_fmt="rp{9.5cm}rrr")
    return bp


# ------------------------------------------------------------------ (c) random forest
def random_forest(X_tr, y_tr, X_va, y_va):
    rows = []
    for n, md, mf in itertools.product([50, 100, 200, 400], [8, 16, None], ["sqrt", 0.5, 1.0]):
        p = {"n_estimators": n, "max_depth": md, "max_features": mf}
        _, tr, va, tf, tp = fit_eval("RandomForest", p, X_tr, y_tr, X_va, y_va)
        rows.append({**p, "train_macro_f1": tr, "val_macro_f1": va, "fit_s": tf, "predict_s": tp})
        print("RF", p, round(va, 4))
    g = pd.DataFrame(rows)
    g["max_depth"] = g["max_depth"].astype(object).where(g["max_depth"].notna(), "None")
    g["max_features"] = g["max_features"].astype(str)
    g.to_csv(TAB / "q4_rf_grid.csv", index=False)
    b = g.loc[g.val_macro_f1.idxmax()]
    mf = b.max_features
    bp = {"n_estimators": int(b.n_estimators), "max_depth": None if b.max_depth == "None" else int(b.max_depth),
          "max_features": mf if mf == "sqrt" else float(mf)}
    piv = g.pivot_table(index=["max_depth", "max_features"], columns="n_estimators", values="val_macro_f1").reset_index()
    piv.columns = [str(c) for c in piv.columns]
    save_table(piv, "q4_rf_grid", "Random forest: validation macro-F1 over depth, max\\_features and number of trees.")
    gap = g.groupby("max_depth")[["train_macro_f1", "val_macro_f1"]].mean().reset_index()
    gap["gap"] = gap.train_macro_f1 - gap.val_macro_f1
    save_table(gap, "q4_rf_train_val", "Random forest: mean train vs validation macro-F1 by max\\_depth (averaged over the other settings).")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    for i, mfv in enumerate(["sqrt", "0.5", "1.0"]):
        d = g[(g.max_features == mfv) & (g.max_depth == "None")]
        axes[0].plot(d.n_estimators, d.val_macro_f1, color=PALETTE[i], marker="o", label=f"max_features={mfv} val")
        axes[0].plot(d.n_estimators, d.train_macro_f1, color=PALETTE[i], marker="o", ls="--", alpha=0.6)
    axes[0].set_xscale("log"); axes[0].set_xlabel("n_estimators (max_depth=None; dashed = train)")
    axes[0].set_ylabel("macro-F1"); axes[0].legend(fontsize=7); axes[0].set_title("RF: number of trees")
    for i, mfv in enumerate(["sqrt", "0.5", "1.0"]):
        d = g[(g.max_features == mfv) & (g.n_estimators == bp["n_estimators"])]
        axes[1].plot(d.max_depth.astype(str), d.val_macro_f1, color=PALETTE[i], marker="o", label=f"{mfv} val")
        axes[1].plot(d.max_depth.astype(str), d.train_macro_f1, color=PALETTE[i], marker="o", ls="--", alpha=0.6)
    axes[1].set_xlabel(f"max_depth (n_estimators={bp['n_estimators']}; dashed = train)"); axes[1].legend(fontsize=7)
    axes[1].set_title("RF: depth x max_features")
    savefig(fig, "q4_rf")

    # tree correlation / variance vs max_features (bagging = max_features 1.0)
    prep = prep_tree().fit(X_tr)
    Ztr, Zva = prep.transform(X_tr), prep.transform(X_va)
    corr_rows = []
    for mf_ in [1, 2, "sqrt", 0.5, 1.0]:
        rf = RandomForestClassifier(n_estimators=100, max_features=mf_, random_state=SEED, n_jobs=N_JOBS).fit(Ztr, y_tr)
        P = np.array([tr.predict_proba(Zva)[:, 1] for tr in rf.estimators_])
        C = np.corrcoef(P)
        iu = np.triu_indices_from(C, 1)
        single = np.mean([f1_score(y_va, (p > 0.5).astype(int), average="macro") for p in P])
        corr_rows.append({"max_features": str(mf_), "mean pairwise tree corr (val probs)": C[iu].mean(),
                          "mean across-tree variance": P.var(0).mean(),
                          "mean single-tree val macro-F1": single,
                          "forest val macro-F1": f1_score(y_va, rf.predict(Zva), average="macro")})
    save_table(pd.DataFrame(corr_rows), "q4_rf_correlation", "Effect of randomised feature selection "
               "(100 unpruned trees): pairwise correlation of tree outputs on validation, per-example "
               "variance across trees, single-tree vs forest macro-F1. max\\_features=1.0 is plain bagging.")
    return bp


# ------------------------------------------------------------------ (d) boosting
def boosting(X_tr, y_tr, X_va, y_va):
    prep = prep_tree().fit(X_tr)
    Ztr, Zva = prep.transform(X_tr), prep.transform(X_va)
    from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
    N = 500
    curves, rows = {}, []
    for lr in [0.05, 0.1, 0.5, 1.0, 1.5]:
        m = AdaBoostClassifier(n_estimators=N, learning_rate=lr, random_state=SEED).fit(Ztr, y_tr)
        va = [f1_score(y_va, p, average="macro") for p in m.staged_predict(Zva)]
        tr = [f1_score(y_tr, p, average="macro") for p in m.staged_predict(Ztr)]
        curves[("AdaBoost", lr, 1)] = (tr, va)
        k = int(np.argmax(va))
        rows.append({"model": "AdaBoost", "learning_rate": lr, "max_depth": 1, "best n_estimators": k + 1,
                     "val macro-F1 @best": va[k], "val macro-F1 @500": va[-1], "train macro-F1 @best": tr[k]})
        print("Ada", lr, k + 1, round(va[k], 4))
    for lr, md in itertools.product([0.03, 0.1, 0.3], [2, 3, 5]):
        m = GradientBoostingClassifier(n_estimators=N, learning_rate=lr, max_depth=md, random_state=SEED).fit(Ztr, y_tr)
        va = [f1_score(y_va, (p[:, 1] > 0.5).astype(int), average="macro") for p in m.staged_predict_proba(Zva)]
        tr = [f1_score(y_tr, (p[:, 1] > 0.5).astype(int), average="macro") for p in m.staged_predict_proba(Ztr)]
        ll = [log_loss(y_va, p[:, 1]) for p in m.staged_predict_proba(Zva)]
        curves[("GradBoost", lr, md)] = (tr, va, ll)
        k = int(np.argmax(va))
        rows.append({"model": "GradBoost", "learning_rate": lr, "max_depth": md, "best n_estimators": k + 1,
                     "val macro-F1 @best": va[k], "val macro-F1 @500": va[-1], "train macro-F1 @best": tr[k]})
        print("GB", lr, md, k + 1, round(va[k], 4))
    g = pd.DataFrame(rows)
    save_table(g, "q4_boosting_grid", "Boosting: learning rate (and base-tree depth for GB) vs. number of "
               "estimators. The best stage is chosen on validation macro-F1 from the staged predictions.")
    best = {}
    for fam in ["AdaBoost", "GradBoost"]:
        b = g[g.model == fam].sort_values("val macro-F1 @best", ascending=False).iloc[0]
        best[fam] = {"n_estimators": int(b["best n_estimators"]), "learning_rate": float(b.learning_rate)}
        if fam == "GradBoost":
            best[fam]["max_depth"] = int(b.max_depth)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
    x = np.arange(1, N + 1)
    for i, lr in enumerate([0.05, 0.1, 0.5, 1.0, 1.5]):
        tr, va = curves[("AdaBoost", lr, 1)]
        axes[0].plot(x, va, color=PALETTE[i], lw=1.5, label=f"lr={lr}")
        axes[0].plot(x, tr, color=PALETTE[i], lw=0.8, ls="--", alpha=0.6)
    axes[0].set_title("AdaBoost (stumps): val (solid) / train (dashed)"); axes[0].set_xlabel("n_estimators")
    axes[0].set_ylabel("macro-F1"); axes[0].legend(fontsize=7); axes[0].set_ylim(0.6, 0.85)
    md = best["GradBoost"]["max_depth"]
    for i, lr in enumerate([0.03, 0.1, 0.3]):
        tr, va, ll = curves[("GradBoost", lr, md)]
        axes[1].plot(x, va, color=PALETTE[i], lw=1.5, label=f"lr={lr}")
        axes[1].plot(x, tr, color=PALETTE[i], lw=0.8, ls="--", alpha=0.6)
        axes[2].plot(x, ll, color=PALETTE[i], lw=1.5, label=f"lr={lr}")
    axes[1].set_title(f"Gradient Boosting (depth {md}): val / train"); axes[1].set_xlabel("n_estimators")
    axes[1].legend(fontsize=7); axes[1].set_ylim(0.6, 0.9)
    axes[2].set_title(f"Gradient Boosting (depth {md}): validation log-loss"); axes[2].set_xlabel("n_estimators")
    axes[2].legend(fontsize=7)
    savefig(fig, "q4_boosting")
    return best


# ------------------------------------------------------------------ (e) comparison + importance
def compare(best, X_tr, y_tr, X_va, y_va):
    q2 = load_json("q2_best_params")
    q2_final = load_json("q2_finalized")["finalized_candidate"]
    cands = {"DecisionTree": best["DecisionTree"], "RandomForest": best["RandomForest"],
             "AdaBoost": best["AdaBoost"], "GradBoost": best["GradBoost"], q2_final: q2[q2_final]}
    rows, fitted = [], {}
    for fam, p in cands.items():
        m = build(fam, dict(p))
        with Timer() as tf:
            m.fit(X_tr, y_tr)
        with Timer() as tp:
            pred = m.predict(X_va)
        s = get_score(m, X_va)
        met = clf_metrics(y_va, pred, s)
        fitted[fam] = m
        rows.append({"model": fam + (" (Q2 reference)" if fam == q2_final else ""), "params": str(p),
                     "accuracy": met["accuracy"], "macro_f1": met["macro_f1"], "roc_auc": met["roc_auc"],
                     "pr_auc": met["pr_auc"], "train time (s)": tf.dt,
                     "inference (ms / 1k rows)": 1000 * tp.dt / (len(y_va) / 1000)})
    save_table(pd.DataFrame(rows), "q4_comparison", "Tree models and the strongest Q2 classifier on "
               "validation (all fitted on train). Times measured on the hardware in Section 4.",
               col_fmt="lp{4.2cm}rrrrrr")

    imp_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, fam in zip(axes, ["DecisionTree", "RandomForest", "GradBoost"]):
        m = fitted[fam]
        names = list(m.named_steps["prep"].get_feature_names_out())
        mdi = pd.Series(m.named_steps["clf"].feature_importances_, index=names)
        pi = permutation_importance(m, X_va, y_va, scoring="f1_macro", n_repeats=10, random_state=SEED, n_jobs=N_JOBS)
        perm = pd.Series(pi.importances_mean, index=X_va.columns)
        perm_sd = pd.Series(pi.importances_std, index=X_va.columns)
        order = perm.sort_values().index
        y = np.arange(len(order))
        ax.barh(y + 0.2, mdi[order] / mdi.sum(), 0.38, color=PALETTE[0], label="MDI (normalised, train)")
        ax.barh(y - 0.2, perm[order] / max(perm.clip(lower=0).sum(), 1e-12), 0.38, color=PALETTE[1],
                label="permutation (normalised, val)")
        ax.set_yticks(y, order); ax.set_title(fam)
        for f in FEATURES:
            imp_rows.append({"model": fam, "feature": f, "MDI": mdi[f], "perm. drop in val macro-F1": perm[f],
                             "perm. std": perm_sd[f]})
    axes[0].legend(fontsize=7, loc="lower right")
    savefig(fig, "q4_importance")
    imp = pd.DataFrame(imp_rows)
    piv = imp.pivot(index="feature", columns="model", values=["MDI", "perm. drop in val macro-F1"])
    piv.columns = [f"{a} {b}" for a, b in piv.columns]
    save_table(piv.reset_index(), "q4_importance", "Built-in (MDI, computed on train) vs permutation "
               "importance (mean drop in validation macro-F1 over 10 repeats).", float_fmt="%.3f")

    # Evidence for misleading importance: (1) random noise features, (2) correlated/redundant features
    rng = np.random.default_rng(SEED)
    prep = prep_tree().fit(X_tr)
    Ztr, Zva = prep.transform(X_tr), prep.transform(X_va)
    names = list(prep.get_feature_names_out()) + ["noise_continuous", "noise_cat_100"]
    Ztr2 = np.column_stack([Ztr, rng.standard_normal(len(Ztr)), rng.integers(0, 100, len(Ztr))])
    Zva2 = np.column_stack([Zva, rng.standard_normal(len(Zva)), rng.integers(0, 100, len(Zva))])
    rfp = dict(best["RandomForest"])
    rf = RandomForestClassifier(random_state=SEED, n_jobs=N_JOBS, **rfp).fit(Ztr2, y_tr)
    pi = permutation_importance(rf, Zva2, y_va, scoring="f1_macro", n_repeats=10, random_state=SEED, n_jobs=N_JOBS)
    noise = pd.DataFrame({"feature": names, "MDI": rf.feature_importances_, "MDI rank": pd.Series(-rf.feature_importances_).rank().values,
                          "perm. importance (val)": pi.importances_mean,
                          "perm. rank": pd.Series(-pi.importances_mean).rank().values})
    save_table(noise.sort_values("MDI", ascending=False), "q4_importance_noise",
               "Random forest refitted with two pure-noise columns (continuous, and 100-level integer). "
               "MDI rank vs. permutation rank.", float_fmt="%.4f")
    # redundancy: drop relationship (strongly tied to marital-status and sex)
    keep = [f for f in FEATURES if f != "relationship"]
    rfa = build("RandomForest", rfp).fit(X_tr, y_tr)
    pia = permutation_importance(rfa, X_va, y_va, scoring="f1_macro", n_repeats=10, random_state=SEED, n_jobs=N_JOBS)
    Xtr_d, Xva_d = X_tr.copy(), X_va.copy()
    Xtr_d["relationship"] = "dropped"; Xva_d["relationship"] = "dropped"   # constant -> carries no information
    rfb = build("RandomForest", rfp).fit(Xtr_d, y_tr)
    pib = permutation_importance(rfb, Xva_d, y_va, scoring="f1_macro", n_repeats=10, random_state=SEED, n_jobs=N_JOBS)
    red = pd.DataFrame({"feature": FEATURES, "perm. importance (all features)": pia.importances_mean,
                        "perm. importance (relationship removed)": pib.importances_mean})
    red.loc[len(red)] = ["[val macro-F1 of model]", f1_score(y_va, rfa.predict(X_va), average="macro"),
                         f1_score(y_va, rfb.predict(Xva_d), average="macro")]
    save_table(red, "q4_importance_redundancy", "Permutation importance of the random forest with and "
               "without the relationship feature (removed by replacing it with a constant).", float_fmt="%.4f")


def main():
    X_tr, X_va, X_te, y_tr, y_va, y_te = get_split()
    best = {"DecisionTree": decision_tree(X_tr, y_tr, X_va, y_va)}
    best["RandomForest"] = random_forest(X_tr, y_tr, X_va, y_va)
    best.update(boosting(X_tr, y_tr, X_va, y_va))
    save_json(best, "q4_best_params")
    compare(best, X_tr, y_tr, X_va, y_va)
    print(best, "\nQ4 done")


if __name__ == "__main__":
    main()
