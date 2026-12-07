"""Question 2 - Classification algorithms and error analysis (Adult).

Protocol: every candidate is fitted on the TRAIN partition and scored on the
VALIDATION partition; the configuration with the highest validation macro-F1
is selected per family. The test partition is not touched here.
"""
from __future__ import annotations

import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (f1_score, precision_recall_curve, roc_curve,
                             recall_score, confusion_matrix)

from common import (TAB, ART, CLASS_NAMES, FEATURES, PALETTE, SEED, TEXT2, Timer, clf_metrics,
                    get_score, get_split, plot_confusion, save_json, save_table, savefig)
from models import build

GRIDS = {
    "Dummy": [{}],
    "LogReg": [{"C": C, "class_weight": cw}
               for C, cw in itertools.product([0.001, 0.01, 0.1, 1, 10, 100], [None, "balanced"])],
    "NaiveBayes": ([{"representation": "gaussian", "var_smoothing": v}
                    for v in [1e-9, 1e-7, 1e-5, 1e-3, 1e-1]] +
                   [{"representation": "categorical", "n_bins": b, "alpha": a}
                    for b, a in itertools.product([5, 10, 20], [0.01, 0.1, 0.5, 1.0, 2.0, 5.0])]),
    "kNN": [{"n_neighbors": k, "weights": w}
            for k, w in itertools.product([1, 5, 15, 31, 51, 101], ["uniform", "distance"])],
}


def tune(X_tr, y_tr, X_va, y_va):
    rows, best = [], {}
    for fam, grid in GRIDS.items():
        for params in grid:
            m = build(fam, params)
            with Timer() as t_fit:
                m.fit(X_tr, y_tr)
            with Timer() as t_pred:
                pred = m.predict(X_va)
            score = get_score(m, X_va) if fam != "Dummy" else None
            met = clf_metrics(y_va, pred, score)
            rows.append({"family": fam, "params": str(params), **met,
                         "fit_s": t_fit.dt, "predict_s": t_pred.dt})
            if fam not in best or met["macro_f1"] > best[fam]["macro_f1"]:
                best[fam] = {"params": params, "macro_f1": met["macro_f1"]}
            print(fam, params, round(met["macro_f1"], 4))
    grid = pd.DataFrame(rows)
    return grid, best


def main():
    X_tr, X_va, X_te, y_tr, y_va, y_te = get_split()
    grid, best = tune(X_tr, y_tr, X_va, y_va)
    grid.to_csv(TAB / "q2_full_grid.csv", index=False)
    save_json({k: v["params"] for k, v in best.items()}, "q2_best_params")

    # --- grid summaries (two hyper-parameters per model) -----------------------
    lr = grid[grid.family == "LogReg"].copy()
    lr["C"] = [eval(p)["C"] for p in lr.params]
    lr["class_weight"] = [str(eval(p)["class_weight"]) for p in lr.params]
    piv = lr.pivot(index="C", columns="class_weight", values="macro_f1").reset_index()
    save_table(piv, "q2_grid_logreg", "Logistic Regression: validation macro-F1 over "
               "regularisation strength $C$ and class weighting.")
    nb = grid[grid.family == "NaiveBayes"].copy()
    nb["setting"] = [", ".join(f"{k}={v}" for k, v in eval(p).items()) for p in nb.params]
    save_table(nb[["setting", "accuracy", "macro_f1", "roc_auc"]], "q2_grid_nb",
               "Naive Bayes: representation (Gaussian on one-hot+scaled vs. Categorical on "
               "quantile-binned) and smoothing; validation metrics.")
    kn = grid[grid.family == "kNN"].copy()
    kn["k"] = [eval(p)["n_neighbors"] for p in kn.params]
    kn["weights"] = [eval(p)["weights"] for p in kn.params]
    save_table(kn.pivot(index="k", columns="weights", values="macro_f1").reset_index(),
               "q2_grid_knn", "k-NN: validation macro-F1 over neighbourhood size and distance weighting.")

    fig, axes = plt.subplots(1, 3, figsize=(11, 2.8))
    for i, cw in enumerate(["None", "balanced"]):
        d = lr[lr.class_weight == cw]
        axes[0].plot(d.C, d.macro_f1, marker="o", color=PALETTE[i], label=f"class_weight={cw}")
    axes[0].set_xscale("log"); axes[0].set_xlabel("C"); axes[0].set_title("LogReg")
    axes[0].set_ylabel("validation macro-F1"); axes[0].legend()
    nbc = nb[nb.params.str.contains("categorical")].copy()
    nbc["bins"] = [eval(p)["n_bins"] for p in nbc.params]
    nbc["alpha"] = [eval(p)["alpha"] for p in nbc.params]
    for i, b in enumerate([5, 10, 20]):
        d = nbc[nbc.bins == b]
        axes[1].plot(d.alpha, d.macro_f1, marker="o", color=PALETTE[i], label=f"Categorical, {b} bins")
    g = nb[nb.params.str.contains("gaussian")]
    axes[1].axhline(g.macro_f1.max(), color=PALETTE[3], ls="--", lw=1.5, label="best Gaussian NB")
    axes[1].set_xscale("log"); axes[1].set_xlabel("alpha (smoothing)"); axes[1].set_title("Naive Bayes")
    axes[1].legend(fontsize=7)
    for i, w in enumerate(["uniform", "distance"]):
        d = kn[kn.weights == w]
        axes[2].plot(d.k, d.macro_f1, marker="o", color=PALETTE[i], label=w)
    axes[2].set_xscale("log"); axes[2].set_xlabel("k"); axes[2].set_title("k-NN"); axes[2].legend()
    savefig(fig, "q2_tuning")

    # --- (c) final metrics for the selected configuration of each family -------
    final_rows, preds, scores, models = [], {}, {}, {}
    for fam, b in best.items():
        m = build(fam, b["params"]).fit(X_tr, y_tr)
        models[fam] = m
        preds[fam] = m.predict(X_va)
        scores[fam] = get_score(m, X_va) if fam != "Dummy" else None
        met = clf_metrics(y_va, preds[fam], scores[fam])
        final_rows.append({"model": fam, "selected params": str(b["params"]), **met})
    fin = pd.DataFrame(final_rows)
    save_table(fin[["model", "selected params", "accuracy", "macro_f1", "roc_auc", "pr_auc"]],
               "q2_final_val", "Selected configuration per family: validation metrics "
               "(ROC-AUC/PR-AUC from predicted probabilities; undefined for the constant dummy).",
               col_fmt="lp{5.5cm}rrrr")
    per = fin[["model", "prec_neg", "rec_neg", "f1_neg", "prec_pos", "rec_pos", "f1_pos"]].copy()
    per.columns = ["model", "P(<=50K)", "R(<=50K)", "F1(<=50K)", "P(>50K)", "R(>50K)", "F1(>50K)"]
    save_table(per, "q2_perclass_val", "Per-class precision, recall and F1 on validation.")
    np.save(ART / "q2_val_preds.npy", np.vstack([preds[f] for f in best]))

    fig, axes = plt.subplots(1, 4, figsize=(12, 2.9))
    for ax, fam in zip(axes, best):
        plot_confusion(ax, y_va, preds[fam], fam)
    savefig(fig, "q2_confusion")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for i, fam in enumerate([f for f in best if f != "Dummy"]):
        fpr, tpr, _ = roc_curve(y_va, scores[fam])
        pr, rc, _ = precision_recall_curve(y_va, scores[fam])
        r = fin.set_index("model").loc[fam]
        axes[0].plot(fpr, tpr, color=PALETTE[i], label=f"{fam} (AUC {r.roc_auc:.3f})")
        axes[1].plot(rc, pr, color=PALETTE[i], label=f"{fam} (AP {r.pr_auc:.3f})")
    axes[0].plot([0, 1], [0, 1], color=TEXT2, ls=":", lw=1)
    axes[1].axhline(y_va.mean(), color=TEXT2, ls=":", lw=1, label=f"prevalence {y_va.mean():.3f}")
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate"); axes[0].set_title("ROC (validation)")
    axes[1].set_xlabel("Recall (>50K)"); axes[1].set_ylabel("Precision (>50K)"); axes[1].set_title("Precision-Recall (validation)")
    for ax in axes:
        ax.legend(fontsize=7)
    savefig(fig, "q2_roc_pr")

    # --- (d) class imbalance: class-wise errors + controlled interventions -------
    rows = []

    def add(name, y_pred):
        tn, fp, fn, tp = confusion_matrix(y_va, y_pred).ravel()
        rows.append({"setting": name, "accuracy": (tp + tn) / len(y_va),
                     "macro_f1": f1_score(y_va, y_pred, average="macro"),
                     "recall <=50K": tn / (tn + fp), "recall >50K": tp / (tp + fn),
                     "FP": fp, "FN": fn})
    add("Dummy (majority)", preds["Dummy"])
    C = best["LogReg"]["params"]["C"]
    for cw in [None, "balanced"]:
        m = build("LogReg", {"C": C, "class_weight": cw}).fit(X_tr, y_tr)
        add(f"LogReg C={C}, class_weight={cw}", m.predict(X_va))
    kp = dict(best["kNN"]["params"])
    m = build("kNN", kp).fit(X_tr, y_tr)
    add(f"kNN {kp}, no resampling", m.predict(X_va))
    # training-only random oversampling of the minority class
    rng = np.random.default_rng(SEED)
    pos = np.where(y_tr == 1)[0]
    extra = rng.choice(pos, (y_tr == 0).sum() - len(pos), replace=True)
    idx = np.concatenate([np.arange(len(y_tr)), extra])
    m = build("kNN", kp).fit(X_tr.iloc[idx], y_tr[idx])
    add(f"kNN {kp}, train-only oversampling", m.predict(X_va))
    nbp = dict(best["NaiveBayes"]["params"])
    m = build("NaiveBayes", dict(nbp)).fit(X_tr, y_tr)
    add(f"NaiveBayes {nbp}", m.predict(X_va))
    m = build("NaiveBayes", dict(nbp)).fit(X_tr.iloc[idx], y_tr[idx])
    add(f"NaiveBayes, train-only oversampling", m.predict(X_va))
    save_table(pd.DataFrame(rows), "q2_imbalance", "Class-wise errors on validation and "
               "controlled imbalance interventions (class weights for LogReg; random "
               "oversampling of the training partition only for k-NN and NB).",
               col_fmt="p{5.6cm}rrrrrr")

    # threshold sweep for the logistic regression scores
    s = scores["LogReg"]
    ths = np.linspace(0.05, 0.95, 91)
    mf1 = [f1_score(y_va, (s >= t).astype(int), average="macro") for t in ths]
    rpos = [recall_score(y_va, (s >= t).astype(int)) for t in ths]
    rneg = [recall_score(y_va, (s >= t).astype(int), pos_label=0) for t in ths]
    acc = [((s >= t).astype(int) == y_va).mean() for t in ths]
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(ths, mf1, color=PALETTE[0], label="macro-F1")
    ax.plot(ths, acc, color=PALETTE[1], label="accuracy")
    ax.plot(ths, rpos, color=PALETTE[2], label="recall >50K")
    ax.plot(ths, rneg, color=PALETTE[3], label="recall <=50K")
    ax.axvline(0.5, color=TEXT2, ls=":", lw=1)
    ax.set_xlabel("decision threshold on P(>50K)  (selected LogReg)")
    ax.set_ylabel("validation score"); ax.legend(fontsize=7, ncol=2)
    savefig(fig, "q2_threshold")
    save_json({"best_threshold_macro_f1": float(ths[int(np.argmax(mf1))]),
               "macro_f1_at_best_threshold": float(max(mf1)),
               "macro_f1_at_0.5": float(f1_score(y_va, (s >= 0.5).astype(int), average="macro"))},
              "q2_threshold")

    # --- (e) error analysis on validation for the finalized candidate ----------
    fam_best = fin[fin.model != "Dummy"].sort_values("macro_f1", ascending=False).iloc[0].model
    p = scores[fam_best]
    yhat = preds[fam_best]
    err = X_va.copy()
    err["true"] = np.where(y_va == 1, ">50K", "<=50K")
    err["pred"] = np.where(yhat == 1, ">50K", "<=50K")
    err["P(>50K)"] = p
    err["type"] = np.where((yhat == 1) & (y_va == 0), "FP", np.where((yhat == 0) & (y_va == 1), "FN", "ok"))
    wrong = err[err.type != "ok"].copy()
    wrong["confidence"] = np.where((wrong["P(>50K)"] - 0.5).abs() >= 0.3, "confident", "borderline")
    # 6 most confident + 2 borderline for each error type = 16 cases (deterministic)
    pick = []
    for t, asc in [("FN", True), ("FP", False)]:
        w = wrong[wrong.type == t].sort_values("P(>50K)", ascending=asc)
        pick.append(w.head(6))
        pick.append(w[w.confidence == "borderline"].sample(2, random_state=SEED))
    cases = pd.concat(pick)
    cols = ["type", "confidence", "P(>50K)", "age", "education-num", "marital-status", "occupation",
            "relationship", "sex", "capital-gain", "capital-loss", "hours-per-week", "workclass"]
    cases = cases[cols].reset_index(names="row_id")
    save_table(cases, "q2_error_cases", f"Sixteen misclassified validation examples of the "
               f"finalized candidate ({fam_best}); 6 most confident and 2 borderline cases per error type.",
               float_fmt="%.3f")

    summ = wrong.groupby(["type", "confidence"]).size().unstack(fill_value=0)
    summ["total"] = summ.sum(axis=1)
    save_table(summ.reset_index(), "q2_error_types", f"Error counts of {fam_best} on validation "
               "by type and confidence (|P-0.5|>=0.3 = confident).")

    # error rates by input characteristics
    prof = err.copy()
    prof["capital-gain>0"] = (prof["capital-gain"] > 0).map({True: "yes", False: "no"})
    prof["married-civ-spouse"] = (prof["marital-status"] == "Married-civ-spouse").map({True: "yes", False: "no"})
    prof["education-num band"] = pd.cut(prof["education-num"], [0, 8, 9, 10, 12, 13, 16],
                                        labels=["<=8", "9 (HS)", "10 (some coll.)", "11-12 (assoc)", "13 (BSc)", "14-16 (grad)"])
    prof["hours band"] = pd.cut(prof["hours-per-week"], [0, 34, 40, 49, 99], labels=["<35", "35-40", "41-49", ">=50"])
    prof["age band"] = pd.cut(prof["age"], [0, 25, 35, 45, 55, 100], labels=["<=25", "26-35", "36-45", "46-55", ">55"])
    out = []
    for c in ["married-civ-spouse", "capital-gain>0", "education-num band", "hours band", "age band", "sex"]:
        for lvl, g in prof.groupby(c, observed=True):
            out.append({"feature": c, "level": str(lvl), "n": len(g), "pos_rate": (g.true == ">50K").mean(),
                        "error_rate": (g.type != "ok").mean(), "FP": (g.type == "FP").sum(),
                        "FN": (g.type == "FN").sum()})
    save_table(pd.DataFrame(out), "q2_error_profile", f"Validation error profile of {fam_best} by input characteristics.",
               float_fmt="%.3f")
    save_json({"finalized_candidate": fam_best}, "q2_finalized")
    print("Q2 done; best", fam_best)


if __name__ == "__main__":
    main()
