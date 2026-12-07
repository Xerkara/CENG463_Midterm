"""Question 3 - Numerical regression, regularisation and generalisation
(California Housing). Target MedHouseVal is in units of USD 100,000."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge, lasso_path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import (TAB, ART, N_JOBS, PALETTE, REG_TARGET, SEED, TEXT2, Timer, load_california,
                    save_json, save_table, savefig)

UNIT = 100_000  # 1 target unit = USD 100k
CV = KFold(5, shuffle=True, random_state=SEED)
ALPHAS_RIDGE = np.logspace(-3, 4, 36)
ALPHAS_LASSO = np.logspace(-5, 0, 36)


def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p)}


def lin(model, degree=1):
    steps = [("impute", SimpleImputer(strategy="median"))]
    if degree > 1:
        steps.append(("poly", PolynomialFeatures(degree, include_bias=False)))
    steps += [("scale", StandardScaler()), ("model", model)]
    return Pipeline(steps)


def main():
    df = load_california()
    feats = [c for c in df.columns if c != REG_TARGET]
    X, y = df[feats], df[REG_TARGET].values

    # ---------------- (a) audit ----------------
    aud = []
    for c in df.columns:
        s = df[c]
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        aud.append({"column": c, "missing": int(s.isna().sum()), "min": s.min(), "median": s.median(),
                    "max": s.max(), "skew": s.skew(),
                    "IQR outliers (3xIQR)": int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum())})
    n_cap = int((df[REG_TARGET] >= 5.0).sum())
    save_table(pd.DataFrame(aud), "q3_audit", f"California Housing audit ($n={len(df)}$, "
               f"{df.duplicated().sum()} duplicate rows). Target in USD 100k; {n_cap} rows sit at the "
               "censoring cap of 5.0.", float_fmt="%.3f")
    corr = df.corr()
    pairs = []
    for i, a in enumerate(df.columns):
        for b in df.columns[i + 1:]:
            if abs(corr.loc[a, b]) >= 0.5:
                pairs.append({"feature A": a, "feature B": b, "Pearson r": corr.loc[a, b]})
    save_table(pd.DataFrame(pairs).sort_values("Pearson r", key=np.abs, ascending=False),
               "q3_corr_pairs", "Pairs with $|r|\\geq 0.5$ (full data, descriptive only).", float_fmt="%.3f")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    axes[0].hist(y, bins=60, color=PALETTE[0])
    axes[0].set_title("Target MedHouseVal (USD 100k)")
    axes[0].annotate(f"{n_cap} capped at 5.0", (5.0, (y >= 5).sum()), (3.2, (y >= 5).sum() * 0.9),
                     arrowprops=dict(arrowstyle="->", color=TEXT2), fontsize=7)
    axes[1].boxplot([np.log10(df[c]) if df[c].min() > 0 else df[c] for c in ["AveRooms", "AveBedrms", "AveOccup", "Population"]],
                    tick_labels=["AveRooms", "AveBedrms", "AveOccup", "Population"])
    axes[1].set_title("Heavy-tailed predictors (log10)")
    axes[1].tick_params(axis="x", labelsize=7)
    im = axes[2].imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[2].set_xticks(range(len(corr)), corr.columns, rotation=60, fontsize=7)
    axes[2].set_yticks(range(len(corr)), corr.columns, fontsize=7)
    for i in range(len(corr)):
        for j in range(len(corr)):
            axes[2].text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=5.5)
    axes[2].grid(False); axes[2].set_title("Pearson correlation")
    fig.colorbar(im, ax=axes[2], fraction=0.04)
    savefig(fig, "q3_audit")

    # partitions: 60/20/20, stratified on target quintiles to keep the (capped) distribution
    bins = pd.qcut(y, 5, labels=False)
    X_tmp, X_te, y_tmp, y_te, b_tmp, _ = train_test_split(X, y, bins, test_size=0.2, random_state=SEED, stratify=bins)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.25, random_state=SEED, stratify=b_tmp)
    save_table(pd.DataFrame({"partition": ["train", "validation", "test"],
                             "n": [len(y_tr), len(y_va), len(y_te)],
                             "target mean": [y_tr.mean(), y_va.mean(), y_te.mean()],
                             "target std": [y_tr.std(), y_va.std(), y_te.std()]}),
               "q3_split", "Regression partitions (seed 42, stratified on target quintiles).")

    # ---------------- (b)+(d) models and tuning (5-fold CV on TRAIN) ----------------
    ridge_gs = GridSearchCV(lin(Ridge()), {"model__alpha": ALPHAS_RIDGE}, cv=CV,
                            scoring="neg_root_mean_squared_error", return_train_score=True).fit(X_tr, y_tr)
    lasso_gs = GridSearchCV(lin(Lasso(max_iter=50000)), {"model__alpha": ALPHAS_LASSO}, cv=CV,
                            scoring="neg_root_mean_squared_error", return_train_score=True).fit(X_tr, y_tr)
    tree_gs = GridSearchCV(Pipeline([("impute", SimpleImputer(strategy="median")),
                                     ("model", DecisionTreeRegressor(random_state=SEED))]),
                           {"model__max_depth": [4, 6, 8, 10, 12, 15, None],
                            "model__min_samples_leaf": [1, 5, 20, 50]},
                           cv=CV, scoring="neg_root_mean_squared_error", n_jobs=N_JOBS).fit(X_tr, y_tr)
    rf_gs = GridSearchCV(Pipeline([("impute", SimpleImputer(strategy="median")),
                                   ("model", RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=N_JOBS))]),
                         {"model__max_features": [0.33, 0.5, 1.0], "model__min_samples_leaf": [1, 3, 10]},
                         cv=CV, scoring="neg_root_mean_squared_error").fit(X_tr, y_tr)
    poly_gs = GridSearchCV(lin(Ridge(), degree=2), {"model__alpha": ALPHAS_RIDGE}, cv=CV,
                           scoring="neg_root_mean_squared_error").fit(X_tr, y_tr)
    tuned = {
        "Ridge": ridge_gs.best_params_, "Lasso": lasso_gs.best_params_,
        "DecisionTree": tree_gs.best_params_, "RandomForest": rf_gs.best_params_,
        "Poly2+Ridge": poly_gs.best_params_,
    }
    save_json(tuned, "q3_best_params")
    models = {
        "Dummy (mean)": Pipeline([("model", DummyRegressor(strategy="mean"))]),
        "OLS": lin(LinearRegression()),
        "Ridge": ridge_gs.best_estimator_,
        "Lasso": lasso_gs.best_estimator_,
        "Poly2+Ridge": poly_gs.best_estimator_,
        "DecisionTree": tree_gs.best_estimator_,
        "RandomForest": rf_gs.best_estimator_,
    }
    space = pd.DataFrame([
        ["Dummy (mean)", "--", "--"],
        ["OLS", "--", "--"],
        ["Ridge", "alpha in logspace(-3,4,36)", str(tuned["Ridge"])],
        ["Lasso", "alpha in logspace(-5,0,36)", str(tuned["Lasso"])],
        ["Poly2+Ridge", "degree 2; alpha in logspace(-3,4,36)", str(tuned["Poly2+Ridge"])],
        ["DecisionTree", "max_depth {4,6,8,10,12,15,None} x min_samples_leaf {1,5,20,50}", str(tuned["DecisionTree"])],
        ["RandomForest", "300 trees; max_features {0.33,0.5,1.0} x min_samples_leaf {1,3,10}", str(tuned["RandomForest"])],
    ], columns=["model", "search space (5-fold CV on train, RMSE)", "selected"])
    save_table(space, "q3_search_space", "Regression search spaces and selected values.",
               col_fmt="lp{6.5cm}p{5cm}")

    rows, val_pred = [], {}
    for name, m in models.items():
        with Timer() as t:
            m.fit(X_tr, y_tr)
        p_tr, p_va = m.predict(X_tr), m.predict(X_va)
        val_pred[name] = p_va
        mt, mv = metrics(y_tr, p_tr), metrics(y_va, p_va)
        rows.append({"model": name, "train RMSE": mt["RMSE"], "val MAE": mv["MAE"], "val RMSE": mv["RMSE"],
                     "val R2": mv["R2"], "val MAE (USD)": mv["MAE"] * UNIT, "val RMSE (USD)": mv["RMSE"] * UNIT,
                     "fit_s": t.dt})
    res = pd.DataFrame(rows)
    save_table(res, "q3_val_results", "Regression results on the validation partition. MAE/RMSE "
               "in target units (USD 100k) and in USD.", float_fmt="%.3f")

    # ---------------- (c) complexity curves ----------------
    deg_rows = []
    for d in [1, 2, 3, 4, 5]:
        for name, est in [("OLS", LinearRegression()), ("Ridge(alpha=10)", Ridge(alpha=10))]:
            m = lin(est, degree=d).fit(X_tr, y_tr)
            deg_rows.append({"degree": d, "model": name,
                             "train RMSE": np.sqrt(mean_squared_error(y_tr, m.predict(X_tr))),
                             "val RMSE": np.sqrt(mean_squared_error(y_va, m.predict(X_va)))})
    deg = pd.DataFrame(deg_rows)
    save_table(deg, "q3_poly_degree", "Polynomial degree vs. train/validation RMSE.", float_fmt="%.3f")
    dep_rows = []
    for depth in list(range(1, 21)) + [25, 30]:
        m = DecisionTreeRegressor(max_depth=depth, random_state=SEED).fit(X_tr, y_tr)
        dep_rows.append({"depth": depth, "train RMSE": np.sqrt(mean_squared_error(y_tr, m.predict(X_tr))),
                         "val RMSE": np.sqrt(mean_squared_error(y_va, m.predict(X_va)))})
    dep = pd.DataFrame(dep_rows)
    dep.to_csv(TAB / "q3_tree_depth.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for i, name in enumerate(["OLS", "Ridge(alpha=10)"]):
        d = deg[deg.model == name]
        axes[0].plot(d.degree, d["train RMSE"], color=PALETTE[i], ls="--", marker="o", label=f"{name} train")
        axes[0].plot(d.degree, d["val RMSE"], color=PALETTE[i], marker="o", label=f"{name} validation")
    axes[0].set_yscale("log"); axes[0].set_xlabel("polynomial degree"); axes[0].set_ylabel("RMSE (USD 100k, log)")
    axes[0].set_title("Complexity: polynomial degree"); axes[0].legend(fontsize=6.5)
    axes[1].plot(dep.depth, dep["train RMSE"], color=PALETTE[0], ls="--", marker="o", ms=3, label="train")
    axes[1].plot(dep.depth, dep["val RMSE"], color=PALETTE[1], marker="o", ms=3, label="validation")
    best_d = dep.loc[dep["val RMSE"].idxmin(), "depth"]
    axes[1].axvline(best_d, color=TEXT2, ls=":", lw=1)
    axes[1].set_xlabel("max_depth"); axes[1].set_title("Complexity: tree depth"); axes[1].legend()
    for i, (name, est) in enumerate([("OLS", lin(LinearRegression())),
                                     ("RandomForest", models["RandomForest"])]):
        sz, tr, va = learning_curve(est, X_tr, y_tr, cv=CV, train_sizes=np.linspace(0.1, 1, 6),
                                    scoring="neg_root_mean_squared_error", n_jobs=1 if name == "RandomForest" else N_JOBS)
        axes[2].plot(sz, -tr.mean(1), color=PALETTE[i], ls="--", marker="o", ms=3, label=f"{name} train")
        axes[2].plot(sz, -va.mean(1), color=PALETTE[i], marker="o", ms=3, label=f"{name} CV")
    axes[2].set_xlabel("training examples"); axes[2].set_title("Learning curves (5-fold CV on train)")
    axes[2].legend(fontsize=6.5)
    savefig(fig, "q3_complexity")

    # ---------------- (d) regularisation: CV curves, paths, shrinkage vs sparsity ----------------
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for i, (gs, al, nm) in enumerate([(ridge_gs, ALPHAS_RIDGE, "Ridge"), (lasso_gs, ALPHAS_LASSO, "Lasso")]):
        r = gs.cv_results_
        axes[0].plot(al, -r["mean_test_score"], color=PALETTE[i], marker="o", ms=3, label=f"{nm} CV")
        axes[0].fill_between(al, -r["mean_test_score"] - r["std_test_score"],
                             -r["mean_test_score"] + r["std_test_score"], color=PALETTE[i], alpha=0.15)
        axes[0].axvline(gs.best_params_["model__alpha"], color=PALETTE[i], ls=":", lw=1)
    axes[0].set_xscale("log"); axes[0].set_xlabel("alpha"); axes[0].set_ylabel("CV RMSE"); axes[0].legend()
    axes[0].set_title("5-fold CV error vs. alpha")
    sc = Pipeline([("i", SimpleImputer()), ("s", StandardScaler())]).fit(X_tr)
    Z = sc.transform(X_tr)
    coefs_r = np.array([Ridge(alpha=a).fit(Z, y_tr).coef_ for a in ALPHAS_RIDGE])
    al_l, coefs_l, _ = lasso_path(Z, y_tr - y_tr.mean(), alphas=ALPHAS_LASSO[::-1])
    for j, f in enumerate(feats):
        c = PALETTE[j % 8]
        axes[1].plot(ALPHAS_RIDGE, coefs_r[:, j], color=c, label=f)
        axes[2].plot(al_l, coefs_l[j], color=c, label=f)
    axes[1].set_xscale("log"); axes[1].set_title("Ridge coefficient path"); axes[1].set_xlabel("alpha")
    axes[2].set_xscale("log"); axes[2].set_title("Lasso coefficient path"); axes[2].set_xlabel("alpha")
    axes[1].set_ylabel("standardised coefficient")
    axes[2].legend(fontsize=6.5, loc="upper right")
    savefig(fig, "q3_regularisation")

    ols = LinearRegression().fit(Z, y_tr)
    a_r = ridge_gs.best_params_["model__alpha"]
    a_l = lasso_gs.best_params_["model__alpha"]
    coef = pd.DataFrame({"feature": feats, "OLS": ols.coef_,
                         f"Ridge (CV, a={a_r:.3g})": Ridge(alpha=a_r).fit(Z, y_tr).coef_,
                         "Ridge (a=1000)": Ridge(alpha=1000).fit(Z, y_tr).coef_,
                         f"Lasso (CV, a={a_l:.3g})": Lasso(alpha=a_l, max_iter=50000).fit(Z, y_tr).coef_,
                         "Lasso (a=0.05)": Lasso(alpha=0.05, max_iter=50000).fit(Z, y_tr).coef_})
    save_table(coef, "q3_coefficients", "Standardised coefficients (training partition).", float_fmt="%.4f")
    nz = pd.DataFrame({"alpha": al_l, "non-zero coefficients": (np.abs(coefs_l) > 1e-10).sum(0)})
    nz.to_csv(TAB / "q3_lasso_sparsity.csv", index=False)

    # bootstrap stability of coefficients for correlated pairs
    rng = np.random.default_rng(SEED)
    B = 200
    boots = {"OLS": [], f"Ridge a={a_r:.3g}": [], "Ridge a=1000": [], "Lasso a=0.05": []}
    for _ in range(B):
        idx = rng.integers(0, len(y_tr), len(y_tr))
        Zb, yb = Z[idx], y_tr[idx]
        boots["OLS"].append(LinearRegression().fit(Zb, yb).coef_)
        boots[f"Ridge a={a_r:.3g}"].append(Ridge(alpha=a_r).fit(Zb, yb).coef_)
        boots["Ridge a=1000"].append(Ridge(alpha=1000).fit(Zb, yb).coef_)
        boots["Lasso a=0.05"].append(Lasso(alpha=0.05, max_iter=50000).fit(Zb, yb).coef_)
    st = []
    for nm, arr in boots.items():
        arr = np.array(arr)
        for f in ["AveRooms", "AveBedrms", "Latitude", "Longitude", "MedInc"]:
            j = feats.index(f)
            st.append({"model": nm, "feature": f, "mean coef": arr[:, j].mean(), "bootstrap std": arr[:, j].std(),
                       "P(coef=0)": (np.abs(arr[:, j]) < 1e-10).mean()})
    save_table(pd.DataFrame(st), "q3_coef_stability", f"Bootstrap ({B} resamples of the training "
               "partition) mean and standard deviation of standardised coefficients for correlated predictors.",
               float_fmt="%.4f")

    # ---------------- (e) residual analysis on validation ----------------
    best = res[res.model != "Dummy (mean)"].sort_values("val RMSE").iloc[0].model
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for r_, name in enumerate(["OLS", best]):
        p = val_pred[name]
        axes[r_, 0].scatter(y_va, p, s=4, alpha=0.35, color=PALETTE[r_])
        axes[r_, 0].plot([0, 5.2], [0, 5.2], color=TEXT2, ls=":")
        axes[r_, 0].set_xlabel("actual (USD 100k)"); axes[r_, 0].set_ylabel("predicted")
        axes[r_, 0].set_title(f"{name}: predicted vs actual (validation)")
        axes[r_, 1].scatter(p, y_va - p, s=4, alpha=0.35, color=PALETTE[r_])
        axes[r_, 1].axhline(0, color=TEXT2, ls=":")
        axes[r_, 1].set_xlabel("predicted (USD 100k)"); axes[r_, 1].set_ylabel("residual = actual - predicted")
        axes[r_, 1].set_title(f"{name}: residuals vs predicted")
    savefig(fig, "q3_residuals")

    p = val_pred[best]
    rv = X_va.copy()
    rv["actual"], rv["predicted"] = y_va, p
    rv["residual"] = y_va - p
    top = rv.reindex(rv["residual"].abs().sort_values(ascending=False).index).head(10)
    save_table(top.reset_index(names="row_id"), f"q3_top_residuals",
               f"Ten largest absolute validation residuals of {best} (target units USD 100k).",
               float_fmt="%.3f")
    capped = y_va >= 5.0
    grp = pd.DataFrame([
        {"group": "target capped (>=5.0)", "n": int(capped.sum()), "mean residual": rv.residual[capped].mean(),
         "MAE": rv.residual[capped].abs().mean()},
        {"group": "target < 5.0", "n": int((~capped).sum()), "mean residual": rv.residual[~capped].mean(),
         "MAE": rv.residual[~capped].abs().mean()}])
    for q, lo, hi in [("pred < 1.5", 0, 1.5), ("1.5 <= pred < 3", 1.5, 3), ("pred >= 3", 3, 99)]:
        mk = (p >= lo) & (p < hi)
        grp.loc[len(grp)] = {"group": q, "n": int(mk.sum()), "mean residual": rv.residual[mk].mean(),
                             "MAE": rv.residual[mk].abs().mean()}
    save_table(grp, "q3_residual_groups", f"Residual summary of {best} on validation by group.", float_fmt="%.3f")

    # ---------------- frozen final evaluation on the regression test set ----------------
    fin = []
    for name, m in models.items():
        m.fit(pd.concat([X_tr, X_va]), np.concatenate([y_tr, y_va]))
        fin.append({"model": name, **metrics(y_te, m.predict(X_te))})
    fin = pd.DataFrame(fin)
    fin["MAE (USD)"] = fin.MAE * UNIT
    fin["RMSE (USD)"] = fin.RMSE * UNIT
    save_table(fin, "q3_test_results", f"Frozen regressors refitted on train+validation and evaluated "
               f"once on the regression test set (selected by validation RMSE: {best}).", float_fmt="%.3f")
    save_json({"selected_by_validation": best, "best_tree_depth_val": int(best_d)}, "q3_summary")
    print(res.round(4)); print(fin.round(4)); print("Q3 done")


if __name__ == "__main__":
    main()
