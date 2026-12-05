"""
Model comparison graphs, including a small neural network (MLP).

Uses the feature table that run_final.py already made, so it does NOT reload the EEG.
Same 52/13 split and same seeds as run_final.py, so the numbers match it.

Usage (from the Desktop, next to run_final.py):
  python3 compare_models.py --features final_results/features.csv --out comparison_results
  (add --repeats 3 for a faster run)

Outputs (all PNGs are 300 dpi):
  model_comparison_auc.png       all models + baselines, AUC with spread
  model_comparison_accuracy.png  same, accuracy
  roc_curves.png                 ROC curves of the main models on the 52 development people
  confusion_matrices_all.png     one confusion matrix per model (out-of-fold, 52 people)
  cv_metrics_all_models.csv      accuracy, precision, recall, F1, AUC (mean +/- SD) for every model
  heldout_all_models.csv         every model tested once on the 13 held-out people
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
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.neural_network import MLPClassifier

import run_final as rf

SEED = 0
META = ["participant_id", "label", "age", "n_chunks", "n_rejected", "band_coverage"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # validated categorical palette
STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]                   # second cue besides color


def zoo():
    z = rf.model_zoo()
    z["Neural Net (MLP)"] = (
        rf.scaled(MLPClassifier(max_iter=3000, random_state=SEED)),
        {"clf__hidden_layer_sizes": [(8,), (16,), (32,)], "clf__alpha": [0.1, 1.0, 10.0]})
    return z


def scores(est, X):
    return est.decision_function(X) if hasattr(est, "decision_function") else est.predict_proba(X)[:, 1]


def bar_chart(rows, metric, label, out, fname, n_dev, repeats):
    names = [r["model"] for r in rows]
    m = np.array([r[metric][0] for r in rows]); s = np.array([r[metric][1] for r in rows])
    order = np.argsort(m)
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(rows) + 1.3))
    ax.barh([names[i] for i in order], m[order], xerr=s[order], height=0.6,
            color=["#9aa0a6" if "baseline" in names[i] else "#257de0" for i in order],
            error_kw={"ecolor": "#444", "lw": 1, "capsize": 3})
    if metric == "roc_auc":
        ax.axvline(0.5, color="#555", lw=0.8, ls="--")
        ax.text(0.51, len(rows) - 0.45, "chance (0.5)", fontsize=9, color="#555")
    for i, k in enumerate(order):
        ax.text(min(m[k] + s[k], 1.0) + 0.01, i, f"{m[k]:.2f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel(f"{label} (mean ± SD, 5-fold × {repeats} repeats, {n_dev} people)")
    ax.grid(axis="x", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
    rf.save(fig, out, fname)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="final_results/features.csv")
    ap.add_argument("--out", default="comparison_results")
    ap.add_argument("--repeats", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(a.features)
    X, y = df.drop(columns=META), df["label"].values
    dev, test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
    Xd, yd, Xt, yt = X.iloc[dev], y[dev], X.iloc[test], y[test]
    print(f"Development: {len(dev)} people   Held-out: {len(test)} people")

    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=a.repeats, random_state=SEED)
    once = StratifiedKFold(5, shuffle=True, random_state=SEED)
    models = zoo()

    # ---- 1. repeated nested CV for every model + baselines
    rows, oof = [], {}
    base = {"Always AD (baseline)": (DummyClassifier(strategy="constant", constant=1), X),
            "Age only (baseline)": (rf.scaled(LogisticRegression(class_weight="balanced")), df[["age"]])}
    for name, (est, XX) in base.items():
        res = cross_validate(est, XX.iloc[dev], yd, cv=outer, scoring=rf.SCORING, n_jobs=-1)
        rows.append({"model": name, **rf.summarize(res)})
    for name, (est, grid) in models.items():
        t = rf.tuned(est, grid)
        res = cross_validate(t, Xd, yd, cv=outer, scoring=rf.SCORING, n_jobs=-1)
        rows.append({"model": name, **rf.summarize(res)})
        # one out-of-fold pass for ROC curves and confusion matrices
        method = "decision_function" if name.startswith("SVM") else "predict_proba"
        sc = cross_val_predict(t, Xd, yd, cv=once, method=method, n_jobs=-1)
        sc = sc[:, 1] if sc.ndim == 2 else sc
        pred = cross_val_predict(t, Xd, yd, cv=once, n_jobs=-1)
        oof[name] = (sc, pred)
        r = rows[-1]
        print(f"{name:20s} AUC {r['roc_auc'][0]:.3f} +/- {r['roc_auc'][1]:.3f}   "
              f"acc {r['accuracy'][0]:.3f}   F1 {r['f1'][0]:.3f}", flush=True)

    pd.DataFrame([{"model": r["model"], **{s: f"{r[s][0]:.3f} +/- {r[s][1]:.3f}" for s in rf.SCORING}}
                  for r in rows]).to_csv(os.path.join(a.out, "cv_metrics_all_models.csv"), index=False)
    bar_chart(rows, "roc_auc", "ROC-AUC", a.out, "model_comparison_auc", len(dev), a.repeats)
    bar_chart(rows, "accuracy", "Accuracy", a.out, "model_comparison_accuracy", len(dev), a.repeats)

    # ---- 2. ROC curves: 5 main models, one per model family
    main = ["LogReg L1", "SVM RBF", "Random Forest", "Gradient Boosting", "Neural Net (MLP)"]
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color="#9aa0a6", lw=1, ls="--", label="Chance (AUC 0.50)")
    for name, col, ls in zip(main, COLORS, STYLES):
        sc, _ = oof[name]
        fpr, tpr, _ = roc_curve(yd, sc)
        ax.plot(fpr, tpr, color=col, ls=ls, lw=2, label=f"{name} (AUC {roc_auc_score(yd, sc):.2f})")
    ax.set_xlabel("False positive rate (healthy called AD)")
    ax.set_ylabel("True positive rate (AD caught)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_aspect("equal")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title(f"ROC curves, out-of-fold, {len(dev)} people", fontsize=11)
    rf.save(fig, a.out, "roc_curves")

    # ---- 3. confusion matrix for every model (out-of-fold)
    names = list(models)
    cols = 3
    fig, axs = plt.subplots(int(np.ceil(len(names) / cols)), cols, figsize=(8.4, 2.6 * np.ceil(len(names) / cols)))
    for ax, name in zip(axs.flat, names):
        cm = confusion_matrix(yd, oof[name][1], labels=[0, 1])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum() / 2)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                        color="white" if cm[i, j] > cm.sum() / 3 else "#1a1a1a")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["CN", "AD"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["CN", "AD"])
        ax.set_title(f"{name}\naccuracy {np.trace(cm) / cm.sum():.0%}", fontsize=9)
        ax.set_xlabel("predicted", fontsize=8); ax.set_ylabel("true", fontsize=8)
    for ax in list(axs.flat)[len(names):]:
        ax.axis("off")
    rf.save(fig, a.out, "confusion_matrices_all")

    # ---- 4. every model tested ONCE on the 13 held-out people
    hold = []
    for name, (est, grid) in models.items():
        g = rf.tuned(est, grid).fit(Xd, yd)
        p = g.predict(Xt)
        hold.append({"model": name, "accuracy": accuracy_score(yt, p),
                     "precision": precision_score(yt, p, zero_division=0), "recall": recall_score(yt, p),
                     "f1": f1_score(yt, p), "roc_auc": roc_auc_score(yt, scores(g, Xt)),
                     "correct": f"{int((p == yt).sum())}/{len(yt)}"})
    hold = pd.DataFrame(hold).round(3)
    hold.to_csv(os.path.join(a.out, "heldout_all_models.csv"), index=False)
    print("\nHeld-out test (13 people, one person = about 8%):"); print(hold.to_string(index=False))
    print(f"\nAll outputs written to: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
