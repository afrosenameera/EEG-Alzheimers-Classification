"""
External validation for ALL models.

Each model is trained only on our 65 ds004504 participants (7 electrode-averaged features),
then tested once, frozen, on the 159 participants from the second hospital.
Uses the files the earlier scripts already wrote, so nothing is reloaded:
  final_results/features.csv          (from run_final.py)
  external_results/external_features.csv  (from external_test.py)

Usage (from the Desktop, next to run_final.py and external_test.py):
  python3 external_compare.py --out external_compare_results
  (add --repeats 3 for a faster internal check)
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
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier

import run_final as rf
import external_test as et

SEED = 0


def models():
    z = rf.model_zoo()
    z["Neural Net (MLP)"] = (
        rf.scaled(MLPClassifier(max_iter=3000, random_state=SEED)),
        {"clf__hidden_layer_sizes": [(8,), (16,), (32,)], "clf__alpha": [0.1, 1.0, 10.0]})
    return z


def score(est, X):
    return est.decision_function(X) if hasattr(est, "decision_function") else est.predict_proba(X)[:, 1]


def metrics(est, X, y):
    s, p = score(est, X), est.predict(X)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return roc_auc_score(y, s), accuracy_score(y, p), tp / (tp + fn), tn / (tn + fp), s


def boot_ci(y, s, n=2000):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            vals.append(roc_auc_score(y[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="final_results/features.csv")
    ap.add_argument("--external", default="external_results/external_features.csv")
    ap.add_argument("--out", default="external_compare_results")
    ap.add_argument("--repeats", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    tr = et.summarize_ds004504(a.features)
    Xtr, ytr = tr[et.FEATS], tr["label"].values
    ex = pd.read_csv(a.external).dropna(subset=et.FEATS)
    Xex, yex = ex[et.FEATS], ex["label"].values
    # site re-centering: uses the external set's own mean/SD only (never its labels)
    Zex = (Xex - Xex.mean()) / Xex.std() * Xtr.std() + Xtr.mean()
    same_fs = (ex["fs"] == 128).values
    print(f"Training: {len(ytr)} people (ours)   External test: {len(yex)} people "
          f"(AD={yex.sum()}, CN={(1 - yex).sum()})   Features: {len(et.FEATS)}\n")

    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=a.repeats, random_state=SEED)
    rows = []
    for name, (est, grid) in models().items():
        internal = cross_val_score(rf.tuned(est, grid), Xtr, ytr, cv=outer, scoring="roc_auc", n_jobs=-1)
        fitted = rf.tuned(est, grid).fit(Xtr, ytr).best_estimator_
        auc_raw, acc_raw, _, _, _ = metrics(fitted, Xex, yex)
        auc, acc, sens, spec, s = metrics(fitted, Zex, yex)
        lo, hi = boot_ci(yex, s)
        auc128 = roc_auc_score(yex[same_fs], s[same_fs]) if len(set(yex[same_fs])) == 2 else np.nan
        rows.append({"model": name, "internal_auc": internal.mean(), "internal_sd": internal.std(),
                     "external_auc_as_is": auc_raw, "external_acc_as_is": acc_raw,
                     "external_auc": auc, "external_auc_ci_low": lo, "external_auc_ci_high": hi,
                     "external_acc": acc, "sensitivity": sens, "specificity": spec,
                     "external_auc_128Hz_only": auc128, "drop": internal.mean() - auc})
        print(f"{name:20s} internal AUC {internal.mean():.3f}   external AUC {auc:.3f} "
              f"[{lo:.2f}-{hi:.2f}]   acc {acc:.3f}   128Hz-only AUC {auc128:.3f}", flush=True)
    res = pd.DataFrame(rows).sort_values("external_auc", ascending=False)
    res.round(3).to_csv(os.path.join(a.out, "external_all_models.csv"), index=False)
    print(f"\nAlways-AD baseline on external: AUC 0.500, accuracy {yex.mean():.3f}")
    print("\nSorted by external AUC (site re-centered):")
    print(res[["model", "internal_auc", "external_auc", "external_auc_ci_low", "external_auc_ci_high",
               "external_acc", "sensitivity", "specificity", "drop"]].round(3).to_string(index=False))

    # ---- dumbbell chart: our hospital vs new hospital, per model
    res = res.sort_values("external_auc")
    yy = np.arange(len(res))
    fig, ax = plt.subplots(figsize=(6.6, 0.45 * len(res) + 1.6))
    for i, (_, r) in enumerate(res.iterrows()):
        ax.plot([r["external_auc"], r["internal_auc"]], [i, i], color="#c9ccd1", lw=2, zorder=1)
    ax.errorbar(res["external_auc"], yy, xerr=[res["external_auc"] - res["external_auc_ci_low"],
                res["external_auc_ci_high"] - res["external_auc"]], fmt="none", ecolor="#f47230",
                elinewidth=1, capsize=3, zorder=2)
    ax.scatter(res["internal_auc"], yy, s=70, color="#257de0", zorder=3, label="Our hospital (cross-validation)")
    ax.scatter(res["external_auc"], yy, s=70, color="#f47230", marker="D", zorder=3,
               label="New hospital (frozen model, 95% CI)")
    for i, (_, r) in enumerate(res.iterrows()):
        # put each number on the outer side of its marker so the two never overlap
        ext_right = r["external_auc"] > r["internal_auc"]
        ext_x = (r["external_auc_ci_high"] + 0.012) if ext_right else (r["external_auc_ci_low"] - 0.012)
        int_x = (r["internal_auc"] - 0.015) if ext_right else (r["internal_auc"] + 0.015)
        ax.text(int_x, i + 0.28, f"{r['internal_auc']:.2f}", va="center", ha="center", fontsize=8, color="#1a1a1a")
        ax.text(ext_x, i, f"{r['external_auc']:.2f}", va="center", ha="left" if ext_right else "right",
                fontsize=8, color="#1a1a1a")
    ax.axvline(0.5, color="#555", lw=0.8, ls="--")
    ax.set_yticks(yy); ax.set_yticklabels(res["model"])
    ax.set_xlim(0.3, 1.02); ax.set_xlabel("ROC-AUC (0.5 = chance)")
    ax.grid(axis="x", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, 1.0 + 0.9 / len(res)), ncol=2)
    rf.save(fig, a.out, "external_all_models")
    print(f"\nAll outputs written to: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
