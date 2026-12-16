#!/usr/bin/env python3
"""
Do Feature Attributions Stay Stable?
Seed-Level and Time-Level Instability of SHAP Explanations in Credit-Risk Models

Usage examples:
  python attribution_stability.py --data demo --seeds 3
  python attribution_stability.py --data german --seeds 30
  python attribution_stability.py --data givemecredit --path cs-training.csv --seeds 30
  python attribution_stability.py --data lendingclub --path accepted_2007_to_2018Q4.csv --seeds 30

Experiments (RQ = research question):
  RQ1  Seed-level stability: same data/split, only the model's random seed changes.
  RQ2  Correlated features: does feature correlation predict rank instability?
  RQ3  Time-level stability: retrain on different periods and compare SHAP rankings
       (real years for Lending Club; "pseudo-time" chunks, a control, for the other datasets).
  RQ4  Accuracy vs stability: sweep model complexity, relate AUC to stability.
All outputs (csv / png / txt) go to results/<dataset>/.
"""
import argparse
import itertools
import json
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

import shap
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------
# Data loaders: each returns (X DataFrame of floats, y array 0/1, periods array or None)
# y = 1 means default / bad credit.
# ----------------------------------------------------------------------------
def load_demo(seed=123, n=6000):
    """Synthetic data with correlated features, for smoke tests."""
    rng = np.random.RandomState(seed)
    income = rng.lognormal(10, 0.5, n)
    income_alt = income * rng.normal(1, 0.05, n)  # nearly a duplicate of income
    age = rng.randint(20, 70, n).astype(float)
    late = rng.poisson(0.5, n).astype(float)
    debt = rng.beta(2, 5, n)
    util = np.clip(debt + rng.normal(0, 0.1, n), 0, 1.5)  # correlated with debt
    noise = rng.normal(size=n)
    z = -2.5 - 0.00003 * income + 0.6 * late + 2.0 * debt - 0.015 * (age - 40)
    y = (rng.rand(n) < 1 / (1 + np.exp(-z))).astype(int)
    X = pd.DataFrame(dict(income=income, income_alt=income_alt, age=age,
                          late=late, debt=debt, util=util, noise=noise))
    X.loc[rng.rand(n) < 0.1, "income"] = np.nan
    return X, y, None


def load_german():
    try:
        from sklearn.datasets import fetch_openml
        d = fetch_openml("credit-g", version=1, as_frame=True)
        X = d.data.copy().reset_index(drop=True)
        y = (d.target.values == "bad").astype(int)
    except Exception as e:
        log("openml failed (%s), trying UCI..." % e)
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
        df = pd.read_csv(url, sep=" ", header=None)
        y = (df.iloc[:, -1].values == 2).astype(int)
        X = df.iloc[:, :-1].copy()
        X.columns = ["attr%d" % (i + 1) for i in range(X.shape[1])]
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]) or str(X[c].dtype) == "category":
            X[c] = X[c].astype("category").cat.codes
    return X.astype(float), y, None


def load_gmsc(path):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    y = df.pop("SeriousDlqin2yrs").values.astype(int)
    return df.astype(float), y, None


LC_COLS = ["loan_status", "issue_d", "loan_amnt", "term", "int_rate", "installment",
           "grade", "emp_length", "home_ownership", "annual_inc", "verification_status",
           "purpose", "dti", "delinq_2yrs", "fico_range_low", "fico_range_high",
           "inq_last_6mths", "open_acc", "pub_rec", "revol_bal", "revol_util",
           "total_acc", "mort_acc", "pub_rec_bankruptcies"]


def load_lendingclub(path, year_min, year_max, max_per_year, seed=0):
    header = pd.read_csv(path, nrows=0).columns
    use = [c for c in LC_COLS if c in header]
    df = pd.read_csv(path, usecols=use, low_memory=False)
    df = df[df["loan_status"].isin(["Fully Paid", "Charged Off", "Default"])].copy()
    df["year"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce").dt.year
    df = df.dropna(subset=["year"])
    df = df[(df["year"] >= year_min) & (df["year"] <= year_max)]
    # cap rows per year for speed (random sample)
    parts = [g.sample(min(len(g), max_per_year), random_state=seed)
             for _, g in df.groupby("year")]
    df = pd.concat(parts).reset_index(drop=True)
    y = (df["loan_status"] != "Fully Paid").astype(int).values
    periods = df["year"].astype(int).values
    df = df.drop(columns=["loan_status", "issue_d", "year"])
    if "term" in df:
        df["term"] = df["term"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    if "emp_length" in df:
        s = df["emp_length"].astype(str)
        e = s.str.extract(r"(\d+)")[0].astype(float)
        e[s.str.contains("<")] = 0
        df["emp_length"] = e
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("category").cat.codes.replace(-1, np.nan)
    return df.astype(float), y, periods


# ----------------------------------------------------------------------------
# Models and SHAP
# ----------------------------------------------------------------------------
def make_model(name, seed, depth=4, leaves=15):
    if name == "xgb":
        return xgb.XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=depth, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", random_state=seed, n_jobs=-1,
            eval_metric="auc", verbosity=0)
    if name == "lgbm":
        return lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=leaves, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, random_state=seed, n_jobs=-1,
            verbose=-1)
    raise ValueError(name)


def shap_importance(model, Xs):
    """Normalised global importance = mean |SHAP| per feature (sums to 1)."""
    sv = shap.TreeExplainer(model).shap_values(Xs)
    if isinstance(sv, list):
        sv = sv[-1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[..., -1]
    imp = np.abs(sv).mean(0)
    return imp / imp.sum()


def sample_rows(Xte, n, seed=0):
    if len(Xte) <= n:
        return Xte
    idx = np.random.RandomState(seed).choice(len(Xte), n, replace=False)
    return Xte[idx]


def split(X, y, seed):
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)


# ----------------------------------------------------------------------------
# Stability metrics
# ----------------------------------------------------------------------------
def stability_metrics(I, k=3):
    """I: (n_runs, n_features) importance matrix."""
    n, f = I.shape
    k = min(k, f)
    rhos, jac = [], []
    for i, j in itertools.combinations(range(n), 2):
        rhos.append(spearmanr(I[i], I[j]).correlation)
        a, b = set(np.argsort(-I[i])[:k]), set(np.argsort(-I[j])[:k])
        jac.append(len(a & b) / len(a | b))
    top1 = np.argmax(I, 1)
    _, counts = np.unique(top1, return_counts=True)
    return dict(
        n_runs=n,
        mean_spearman=float(np.nanmean(rhos)) if rhos else np.nan,
        min_spearman=float(np.nanmin(rhos)) if rhos else np.nan,
        std_spearman=float(np.nanstd(rhos)) if rhos else np.nan,
        mean_topk_jaccard=float(np.mean(jac)) if jac else np.nan,
        top1_agreement=float(counts.max() / n),
        n_distinct_top1=int(len(counts)),
    )


def feature_instability(I, feats):
    ranks = np.apply_along_axis(lambda r: pd.Series(r).rank(ascending=False).values, 1, I)
    mean_imp, std_imp = I.mean(0), I.std(0)
    return pd.DataFrame(dict(
        feature=feats, mean_importance=mean_imp, std_importance=std_imp,
        cv_importance=std_imp / np.maximum(mean_imp, 1e-12),
        mean_rank=ranks.mean(0), rank_std=ranks.std(0),
        rank_min=ranks.min(0), rank_max=ranks.max(0),
    )).sort_values("mean_importance", ascending=False)


# ----------------------------------------------------------------------------
# RQ1: seed-level
# ----------------------------------------------------------------------------
def seed_experiment(model_name, Xv, y, seeds, vary_split, n_shap, depth=4, leaves=15):
    Xtr, Xte, ytr, yte = split(Xv, y, 0)
    Xs = sample_rows(Xte, n_shap, 0)
    I, aucs = [], []
    for s in range(seeds):
        if vary_split:
            Xtr, Xte, ytr, yte = split(Xv, y, s)
            Xs = sample_rows(Xte, n_shap, s)
        m = make_model(model_name, s, depth, leaves)
        m.fit(Xtr, ytr)
        aucs.append(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]))
        I.append(shap_importance(m, Xs))
        if (s + 1) % 5 == 0 or s == seeds - 1:
            log("   %s seed %d/%d" % (model_name, s + 1, seeds))
    return np.array(I), np.array(aucs)


# ----------------------------------------------------------------------------
# RQ3: time-level
# ----------------------------------------------------------------------------
def temporal_experiment(model_name, Xv, y, periods, n_seeds, n_shap):
    labels = sorted(pd.unique(periods))
    imps, rows_auc = {}, []
    first_model = None
    data = {}
    for p in labels:
        idx = np.where(periods == p)[0]
        Xtr, Xte, ytr, yte = split(Xv[idx], y[idx], 0)
        data[p] = (Xte, yte)
        Xs = sample_rows(Xte, n_shap, 0)
        I, aucs = [], []
        for s in range(n_seeds):
            m = make_model(model_name, s)
            m.fit(Xtr, ytr)
            aucs.append(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]))
            I.append(shap_importance(m, Xs))
            if p == labels[0] and s == 0:
                first_model = m
        imps[p] = np.array(I)
        rows_auc.append(dict(period=p, n=len(idx), default_rate=float(y[idx].mean()),
                             auc_trained_in_period=float(np.mean(aucs))))
    for r in rows_auc:
        Xte, yte = data[r["period"]]
        r["auc_trained_on_first_period"] = float(
            roc_auc_score(yte, first_model.predict_proba(Xte)[:, 1]))
    P = len(labels)
    M = np.full((P, P), np.nan)
    for a, b in itertools.combinations(range(P), 2):
        v = [spearmanr(imps[labels[a]][s], imps[labels[b]][s]).correlation
             for s in range(n_seeds)]
        M[a, b] = M[b, a] = np.nanmean(v)
    for a in range(P):
        M[a, a] = stability_metrics(imps[labels[a]])["mean_spearman"]
    off = M[~np.eye(P, dtype=bool)]
    consec = [M[i, i + 1] for i in range(P - 1)]
    summ = dict(n_periods=P, seed_baseline_within_period=float(np.nanmean(np.diag(M))),
                mean_between_period=float(np.nanmean(off)),
                mean_consecutive_period=float(np.nanmean(consec)),
                min_between_period=float(np.nanmin(off)))
    return labels, imps, M, pd.DataFrame(rows_auc), summ


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def plot_seed_boxplots(Idict, feats, out):
    fig, axes = plt.subplots(1, len(Idict), figsize=(6 * len(Idict), max(4, 0.35 * len(feats) + 1.5)),
                             squeeze=False)
    for ax, (name, I) in zip(axes[0], Idict.items()):
        order = np.argsort(I.mean(0))
        ax.boxplot([I[:, j] for j in order], vert=False)
        ax.set_yticklabels([feats[j] for j in order])
        ax.set_title("%s: SHAP importance across seeds (n=%d)" % (name, I.shape[0]))
        ax.set_xlabel("normalised mean |SHAP|")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_corr(df, out, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(df["max_abs_corr"], df["rank_std"], c="tab:blue")
    for _, r in df.iterrows():
        ax.annotate(r["feature"], (r["max_abs_corr"], r["rank_std"]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("max |Spearman corr| with another feature")
    ax.set_ylabel("std of feature rank across seeds")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_acc_stab(df, out):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, g in df.groupby("model"):
        ax.scatter(g["mean_auc"], g["mean_spearman"], label=name)
        for _, r in g.iterrows():
            ax.annotate(str(r["config"]), (r["mean_auc"], r["mean_spearman"]), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("test AUC (mean over seeds)")
    ax.set_ylabel("rank stability (mean pairwise Spearman across seeds)")
    ax.legend()
    ax.set_title("Accuracy vs explanation stability")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_temporal(res, out):
    fig, axes = plt.subplots(1, len(res), figsize=(6 * len(res), 5), squeeze=False)
    for ax, (name, (labels, M)) in zip(axes[0], res.items()):
        im = ax.imshow(M, vmin=min(0, np.nanmin(M)), vmax=1, cmap="viridis")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, "%.2f" % M[i, j], ha="center", va="center", color="w", fontsize=8)
        ax.set_title("%s: rank Spearman between periods\n(diagonal = seed-only baseline)" % name)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["demo", "german", "givemecredit", "lendingclub"])
    ap.add_argument("--path", default=None, help="CSV path (givemecredit / lendingclub)")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--grid-seeds", type=int, default=10, help="seeds per config in the accuracy/stability sweep")
    ap.add_argument("--temporal-seeds", type=int, default=5)
    ap.add_argument("--n-shap", type=int, default=2000, help="test rows used to compute SHAP")
    ap.add_argument("--vary-split", action="store_true", help="also change the train/test split with the seed")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--year-min", type=int, default=2009)
    ap.add_argument("--year-max", type=int, default=2015)
    ap.add_argument("--max-per-year", type=int, default=20000)
    ap.add_argument("--skip-grid", action="store_true")
    args = ap.parse_args()

    out = os.path.join(args.outdir, args.data)
    os.makedirs(out, exist_ok=True)
    seeds = max(args.seeds, 2)
    T_seeds = max(min(args.temporal_seeds, seeds), 2)
    grid_seeds = max(min(args.grid_seeds, seeds), 2)

    log("== Loading data: %s" % args.data)
    if args.data == "demo":
        X, y, periods = load_demo()
    elif args.data == "german":
        X, y, periods = load_german()
    elif args.data == "givemecredit":
        assert args.path, "--path is required"
        X, y, periods = load_gmsc(args.path)
    else:
        assert args.path, "--path is required"
        X, y, periods = load_lendingclub(args.path, args.year_min, args.year_max, args.max_per_year)
    feats = list(X.columns)
    Xv = X.values.astype(float)
    log("   rows=%d features=%d default_rate=%.3f" % (len(y), len(feats), y.mean()))

    # pseudo-time control when no real time column exists
    real_time = periods is not None
    if not real_time:
        K = 3 if len(y) < 3000 else 5
        periods = np.minimum((np.arange(len(y)) * K) // len(y), K - 1)
        log("   no time column -> using %d contiguous row-order chunks as PSEUDO-TIME (control)" % K)

    json.dump(dict(vars(args), n_rows=int(len(y)), n_features=len(feats), real_time=bool(real_time),
                   versions=dict(shap=shap.__version__, xgboost=xgb.__version__,
                                 lightgbm=lgb.__version__)),
              open(os.path.join(out, "run_info.json"), "w"), indent=2)

    summary_lines = ["Dataset: %s | rows=%d | features=%d | default rate=%.3f"
                     % (args.data, len(y), len(feats), y.mean())]

    # ---- RQ1 ---------------------------------------------------------------
    log("== RQ1: seed-level stability (%d seeds)" % seeds)
    Idict, rows = {}, []
    for name in ["xgb", "lgbm"]:
        I, aucs = seed_experiment(name, Xv, y, seeds, args.vary_split, args.n_shap)
        Idict[name] = I
        d = pd.DataFrame(I, columns=feats)
        d.insert(0, "auc", aucs)
        d.insert(0, "seed", range(seeds))
        d.to_csv(os.path.join(out, "seed_importance_%s.csv" % name), index=False)
        fi = feature_instability(I, feats)
        fi.to_csv(os.path.join(out, "feature_instability_%s.csv" % name), index=False)
        m = stability_metrics(I)
        m.update(model=name, mean_auc=float(aucs.mean()), std_auc=float(aucs.std()),
                 top1_modal_feature=feats[int(pd.Series(np.argmax(I, 1)).mode()[0])])
        rows.append(m)
        summary_lines.append(
            "[RQ1] %s: AUC=%.4f | mean Spearman=%.3f (min %.3f) | top-3 Jaccard=%.3f | "
            "top-1 agreement=%.2f (%d distinct top-1 features)"
            % (name, aucs.mean(), m["mean_spearman"], m["min_spearman"],
               m["mean_topk_jaccard"], m["top1_agreement"], m["n_distinct_top1"]))
    pd.DataFrame(rows).to_csv(os.path.join(out, "seed_stability_summary.csv"), index=False)
    plot_seed_boxplots(Idict, feats, os.path.join(out, "fig1_seed_importance_boxplot.png"))

    # ---- RQ2 ---------------------------------------------------------------
    log("== RQ2: correlated features vs instability")
    corr = X.corr(method="spearman").abs().values.copy()
    np.fill_diagonal(corr, 0)
    corr_df_all = []
    for name, I in Idict.items():
        fi = feature_instability(I, feats).set_index("feature").loc[feats].reset_index()
        fi["max_abs_corr"] = np.nan_to_num(corr.max(1))
        fi["n_partners_corr_gt_0.6"] = (np.nan_to_num(corr) > 0.6).sum(1)
        fi["model"] = name
        r1 = spearmanr(fi["max_abs_corr"], fi["rank_std"])
        r2 = spearmanr(fi["max_abs_corr"], fi["cv_importance"])
        summary_lines.append(
            "[RQ2] %s: Spearman(max|corr|, rank_std)=%.3f (p=%.3f) | "
            "Spearman(max|corr|, CV)=%.3f (p=%.3f) | n_features=%d"
            % (name, r1.correlation, r1.pvalue, r2.correlation, r2.pvalue, len(feats)))
        fi["rho_rankstd"], fi["p_rankstd"] = r1.correlation, r1.pvalue
        fi["rho_cv"], fi["p_cv"] = r2.correlation, r2.pvalue
        corr_df_all.append(fi)
        plot_corr(fi, os.path.join(out, "fig2_corr_vs_instability_%s.png" % name),
                  "%s: correlation vs rank instability" % name)
    pd.concat(corr_df_all).to_csv(os.path.join(out, "correlation_vs_instability.csv"), index=False)
    pd.DataFrame(X.corr(method="spearman").values, index=feats, columns=feats).to_csv(
        os.path.join(out, "feature_correlation_matrix.csv"))

    # ---- RQ3 ---------------------------------------------------------------
    log("== RQ3: time-level stability (%s)" % ("real years" if real_time else "pseudo-time control"))
    tres, t_rows, imp_rows, auc_rows = {}, [], [], []
    for name in ["xgb", "lgbm"]:
        labels, imps, M, auc_df, summ = temporal_experiment(
            name, Xv, y, periods, T_seeds, args.n_shap)
        tres[name] = (labels, M)
        summ["model"] = name
        summ["real_time"] = bool(real_time)
        t_rows.append(summ)
        auc_df["model"] = name
        auc_rows.append(auc_df)
        pd.DataFrame(M, index=labels, columns=labels).to_csv(
            os.path.join(out, "temporal_spearman_matrix_%s.csv" % name))
        for p in labels:
            mi = imps[p].mean(0)
            rk = pd.Series(mi).rank(ascending=False).values
            for j, f in enumerate(feats):
                imp_rows.append(dict(model=name, period=p, feature=f,
                                     mean_importance=mi[j], rank=rk[j]))
        summary_lines.append(
            "[RQ3] %s (%s): seed-only baseline=%.3f | between-period=%.3f | consecutive=%.3f | min=%.3f"
            % (name, "real" if real_time else "pseudo", summ["seed_baseline_within_period"],
               summ["mean_between_period"], summ["mean_consecutive_period"], summ["min_between_period"]))
    pd.DataFrame(t_rows).to_csv(os.path.join(out, "temporal_summary.csv"), index=False)
    pd.concat(auc_rows).to_csv(os.path.join(out, "temporal_auc.csv"), index=False)
    pd.DataFrame(imp_rows).to_csv(os.path.join(out, "temporal_importance.csv"), index=False)
    plot_temporal(tres, os.path.join(out, "fig3_temporal_stability.png"))

    # ---- RQ4 ---------------------------------------------------------------
    if not args.skip_grid:
        log("== RQ4: accuracy vs stability sweep (%d seeds per config)" % grid_seeds)
        grid = ([("xgb", dict(depth=d), "depth=%d" % d) for d in [1, 2, 3, 4, 6, 8]] +
                [("lgbm", dict(leaves=l), "leaves=%d" % l) for l in [2, 4, 8, 16, 31, 64]])
        g_rows = []
        for name, kw, cfg in grid:
            I, aucs = seed_experiment(name, Xv, y, grid_seeds, args.vary_split, args.n_shap, **kw)
            m = stability_metrics(I)
            g_rows.append(dict(model=name, config=cfg, mean_auc=float(aucs.mean()),
                               std_auc=float(aucs.std()), mean_spearman=m["mean_spearman"],
                               mean_topk_jaccard=m["mean_topk_jaccard"],
                               top1_agreement=m["top1_agreement"]))
            log("   %s %s: AUC=%.4f Spearman=%.3f" % (name, cfg, aucs.mean(), m["mean_spearman"]))
        gdf = pd.DataFrame(g_rows)
        gdf.to_csv(os.path.join(out, "accuracy_vs_stability.csv"), index=False)
        plot_acc_stab(gdf, os.path.join(out, "fig4_accuracy_vs_stability.png"))
        r = spearmanr(gdf["mean_auc"], gdf["mean_spearman"])
        summary_lines.append("[RQ4] Spearman(AUC, rank stability) across %d configs = %.3f (p=%.3f)"
                             % (len(gdf), r.correlation, r.pvalue))
        for name, g in gdf.groupby("model"):
            if len(g) > 2:
                rr = spearmanr(g["mean_auc"], g["mean_spearman"])
                summary_lines.append("[RQ4] within %s: rho=%.3f (p=%.3f)" % (name, rr.correlation, rr.pvalue))

    txt = "\n".join(summary_lines)
    open(os.path.join(out, "summary.txt"), "w").write(txt + "\n")
    log("\n==================== SUMMARY ====================")
    log(txt)
    log("\nDone. Files saved in: %s" % out)


if __name__ == "__main__":
    main()
