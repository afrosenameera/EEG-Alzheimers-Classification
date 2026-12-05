"""
Extra figures and numbers used in the final report that the other scripts do not make.

Uses only final_results/features.csv (made by run_final.py), so it does NOT reload the EEG.
Same 52/13 split, folds and seeds as run_final.py and compare_models.py.

Usage (next to run_final.py):
  python3 report_figures.py --features final_results/features.csv --out report_figures

Makes:
  eda_corr.png           correlation matrix of the 228 features (EDA figure, right panel)
  confusion_l1_l2.png    out-of-fold confusion matrices for L2 and L1 (one 5-fold pass, 52 people)
  coef_l1_l2.png         10 largest standardized coefficients: L1 (C tuned by inner CV) and L2 (C = 0.03)
  report_numbers.txt     epoch counts, group means, Mann-Whitney p-values, correlation summary,
                         L1/L2 error counts, number of non-zero L1 features, Wilson interval for the held-out test
"""
import argparse
import os
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

import run_final as rf

SEED = 0
META = ["participant_id", "label", "age", "n_chunks", "n_rejected", "band_coverage"]
ORANGE, BLUE = "#e07b39", "#2a6fdb"     # orange = toward AD, blue = toward CN
LOG = []


def say(s=""):
    print(s)
    LOG.append(s)


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name + ".png"), dpi=300, facecolor="white")
    plt.close(fig)


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def chan_mean(X, suffix):
    return X[[c for c in X.columns if c.endswith(suffix)]].mean(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="final_results/features.csv")
    ap.add_argument("--out", default="report_figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(a.features)
    X, y = df.drop(columns=[c for c in META if c in df.columns]), df["label"].values
    dev, test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
    Xd, yd = X.iloc[dev], y[dev]

    # ---- 1. data summary
    say("=== Data ===")
    say(f"Participants: {len(y)} ({int(y.sum())} AD, {int((1 - y).sum())} CN); features: {X.shape[1]}")
    say(f"Missing values: {int(X.isna().sum().sum())}; zero-variance features: {int((X.std() == 0).sum())}")
    if {"n_chunks", "n_rejected"} <= set(df.columns):
        tot, rej = int(df["n_chunks"].sum()), int(df["n_rejected"].sum())
        say(f"Epochs: {tot:,} total, {rej:,} rejected ({100 * rej / tot:.2f}%), "
            f"mean {df['n_chunks'].mean():.0f} per participant")

    # ---- 2. group means + Mann-Whitney (descriptive only, uncorrected)
    say("\n=== Channel-averaged group means (CN vs AD) and Mann-Whitney p ===")
    for label, suffix in [("relative delta", "_delta_rel"), ("relative theta", "_theta_rel"),
                          ("relative alpha", "_alpha_rel"), ("theta/alpha ratio", "_theta_alpha")]:
        v = chan_mean(X, suffix)
        cn, ad = v[y == 0], v[y == 1]
        p = mannwhitneyu(cn, ad, alternative="two-sided").pvalue
        say(f"{label:18s} CN {cn.mean():.3f}  AD {ad.mean():.3f}  p = {p:.2g}")

    # ---- 3. correlation matrix
    r = np.corrcoef(X.values, rowvar=False)
    upper = np.abs(r[np.triu_indices_from(r, k=1)])
    say("\n=== Feature correlation ===")
    say(f"Median |r| = {np.median(upper):.2f}; pairs with |r| > 0.8: {100 * (upper > 0.8).mean():.1f}%")
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(r, cmap="RdBu_r", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(f"Correlation of the {X.shape[1]} features", fontsize=10)
    ax.set_xlabel("feature index"); ax.set_ylabel("feature index")
    save(fig, a.out, "eda_corr")

    # ---- 4. out-of-fold confusion matrices, L2 and L1 (same single 5-fold pass as compare_models.py)
    zoo = rf.model_zoo()
    once = StratifiedKFold(5, shuffle=True, random_state=SEED)
    say("\n=== Out-of-fold errors, one 5-fold pass on 52 development people ===")
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.0))
    for ax, name in zip(axs, ["LogReg L2", "LogReg L1"]):
        pred = cross_val_predict(rf.tuned(*zoo[name]), Xd, yd, cv=once, n_jobs=-1)
        cm = confusion_matrix(yd, pred, labels=[0, 1])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=13,
                        color="white" if cm[i, j] > cm.max() / 2 else "#1a1a1a")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["CN", "AD"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["CN", "AD"])
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(name[-2:], fontsize=11)
        say(f"{name}: {cm[1, 0] + cm[0, 1]} errors ({cm[1, 0]} AD called CN, {cm[0, 1]} CN called AD)")
    save(fig, a.out, "confusion_l1_l2")

    # ---- 5. coefficients of models refit on the 52 development people (interpretation only)
    say("\n=== Coefficients refit on 52 development people ===")
    l1 = rf.tuned(*zoo["LogReg L1"]).fit(Xd, yd)
    c1 = pd.Series(l1.best_estimator_["clf"].coef_[0], index=X.columns)
    l2 = rf.scaled(LogisticRegression(penalty="l2", C=0.03, solver="liblinear",
                                      class_weight="balanced", max_iter=5000)).fit(Xd, yd)
    c2 = pd.Series(l2["clf"].coef_[0], index=X.columns)
    say(f"L1: best C = {l1.best_params_['clf__C']:.3g}, non-zero features = {int((c1 != 0).sum())} of {len(c1)}")
    say(f"L2: C = 0.03, non-zero features = {int((c2 != 0).sum())} of {len(c2)}")
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, coef, title in [
            (axs[0], c1, f"L1 (C tuned by inner CV; {int((c1 != 0).sum())} non-zero of {len(c1)})"),
            (axs[1], c2, f"L2 (C = 0.03; all {len(c2)} non-zero)")]:
        top = coef.reindex(coef.abs().sort_values().index)[-10:]
        ax.barh(top.index, top.values, color=[ORANGE if v > 0 else BLUE for v in top.values], height=0.6)
        ax.axvline(0, color="#555", lw=0.8)
        ax.set_title(title + "\n10 largest by magnitude", fontsize=10)
        ax.set_xlabel("standardized coefficient\n(orange: toward AD, blue: toward CN)")
        say(f"  {title.split(' (')[0]} top 3: " + ", ".join(f"{i} ({coef[i]:+.3f})" for i in top.index[::-1][:3]))
    save(fig, a.out, "coef_l1_l2")

    # ---- 6. Wilson interval for the held-out result (11 of 13 correct)
    lo, hi = wilson(11, 13)
    say(f"\n=== Held-out ===\n95% Wilson interval for 11/13 correct: {lo:.2f}-{hi:.2f}")

    with open(os.path.join(a.out, "report_numbers.txt"), "w") as fh:
        fh.write("\n".join(LOG) + "\n")
    print(f"\nAll outputs written to: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
