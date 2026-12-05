"""
Model-specific visuals for: Logistic Regression (L1/L2), SVM, Random Forest, Neural Network.

Usage (Desktop, next to run_final.py and compare_models.py):
  python3 model_visuals.py --features final_results/features.csv --out model_visuals

Makes (300 dpi PNG, white background):
  1_roc_4models.png        ROC curves of the 4 models (+ chance line)
  2_boundaries_lr_svm.png  Straight line (logistic regression) vs bendy boundary (SVM),
                           drawn on 2 simple features so it can be seen
  3_rf_importance.png      What Random Forest relies on (no direction = less explainable)
  4_train_vs_validation.png  Training vs validation accuracy for 5 models in the standard
                             repeated stratified 5-fold CV (5 x 10, nested tuning); gap = overfitting
  4_train_vs_validation.csv  the numbers behind that chart
  5_lr_what_it_learned.png Features logistic regression (L1) picks most often, with direction
  numbers.txt              Every number printed while running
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_validate, train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import run_final as rf
import compare_models as cm

SEED = 0
META = ["participant_id", "label", "age", "n_chunks", "n_rejected", "band_coverage"]
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9aa0a6"
WAVES = {"delta": "very slow (delta)", "theta": "slow (theta)", "alpha": "relaxed (alpha)",
         "beta": "active (beta)", "gamma": "very fast (gamma)"}
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
LOG = []


def say(s):
    print(s); LOG.append(s)


def plain(name):
    """'O2_theta_alpha' -> 'Slow÷relaxed ratio, back of head (right)'"""
    ch, rest = name.split("_", 1)
    pre = ch[:2] if ch.startswith("Fp") else ch[0]
    region = {"Fp": "forehead", "F": "front", "C": "center", "T": "side", "P": "upper back", "O": "back"}.get(pre, ch)
    side = "middle" if ch.endswith("z") else ("left" if int(ch[-1]) % 2 else "right")
    if rest == "theta_alpha":
        what = "Slow÷relaxed ratio"
    elif rest == "slow_fast":
        what = "Slow÷fast ratio"
    else:
        band, kind = rest.split("_")
        what = ("Share of " if kind == "rel" else "Amount of ") + WAVES[band] + " waves"
    return f"{what}, {region} ({side})"


def save(fig, out, name):
    fig.tight_layout(); fig.savefig(os.path.join(out, name), dpi=300, facecolor="white"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="final_results/features.csv")
    ap.add_argument("--out", default="model_visuals")
    ap.add_argument("--repeats", type=int, default=10, help="CV repeats for chart 4 and 5 (use 2 for a quick test)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.features)
    X, y = df.drop(columns=META), df["label"].values
    dev, _ = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
    Xd, yd = X.iloc[dev], y[dev]
    zoo = cm.zoo()
    four = {"Logistic Regression (L1)": (zoo["LogReg L1"], BLUE, "-"),
            "SVM (RBF kernel)": (zoo["SVM RBF"], ORANGE, "--"),
            "Random Forest": (zoo["Random Forest"], AQUA, "-."),
            "Neural Network (MLP)": (zoo["Neural Net (MLP)"], YELLOW, ":")}
    once = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # ---- 1. ROC curves, 4 models
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1, label="Chance (AUC 0.50)")
    for name, ((est, grid), col, ls) in four.items():
        method = "decision_function" if "SVM" in name else "predict_proba"
        s = cross_val_predict(rf.tuned(est, grid), Xd, yd, cv=once, method=method, n_jobs=-1)
        s = s[:, 1] if s.ndim == 2 else s
        fpr, tpr, _ = roc_curve(yd, s); auc = roc_auc_score(yd, s)
        ax.plot(fpr, tpr, color=col, ls=ls, lw=2.4, label=f"{name}  AUC {auc:.2f}")
        say(f"ROC (one 5-fold pass, 52 people) {name}: AUC {auc:.3f}")
    ax.set_xlabel("Healthy people wrongly flagged (false positive rate)")
    ax.set_ylabel("Alzheimer's patients caught (true positive rate)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_aspect("equal")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, a.out, "1_roc_4models.png")

    # ---- 2. decision boundaries on 2 simple features (illustration)
    two = pd.DataFrame({
        "alpha": df[[c for c in X if c.endswith("_alpha_rel")]].mean(1) * 100,
        "ratio": df[[c for c in X if c.endswith("_theta_alpha")]].mean(1)})
    T = two.iloc[dev].values
    sc = StandardScaler().fit(T)
    lr2 = LogisticRegression(class_weight="balanced").fit(sc.transform(T), yd)
    svm2 = SVC(kernel="rbf", C=100, gamma=2, class_weight="balanced").fit(sc.transform(T), yd)
    xx, yy = np.meshgrid(np.linspace(T[:, 0].min() - .5, T[:, 0].max() + .5, 300),
                         np.linspace(T[:, 1].min() - .3, T[:, 1].max() + .3, 300))
    grid = sc.transform(np.c_[xx.ravel(), yy.ravel()])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, model, title in [(axs[0], lr2, "Logistic regression: one straight line"),
                             (axs[1], svm2, "SVM (RBF): a bendy boundary that can wrap around people")]:
        z = model.decision_function(grid).reshape(xx.shape)
        ax.contourf(xx, yy, z > 0, levels=[-.5, .5, 1.5], colors=["#dceafb", "#fde3d6"], alpha=.8)
        ax.contour(xx, yy, z, levels=[0], colors="#1a1a1a", linewidths=2)
        ax.scatter(*T[yd == 0].T, c=BLUE, edgecolor="white", s=55, label="Healthy")
        ax.scatter(*T[yd == 1].T, c=ORANGE, edgecolor="white", marker="D", s=50, label="Alzheimer's")
        acc = (model.predict(sc.transform(T)) == yd).mean()
        ax.set_title(f"{title}\n(training accuracy {acc:.0%})", fontsize=11)
        ax.set_xlabel("Relaxed (alpha) waves, % of total power")
        say(f"Boundary plot, {title}: training accuracy {acc:.3f}")
    axs[0].set_ylabel("Slow ÷ relaxed ratio (theta/alpha)")
    axs[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("Illustration on 2 averaged features (real models use all 228)", fontsize=10, color="#555", y=1.0)
    save(fig, a.out, "2_boundaries_lr_svm.png")

    # ---- 3. random forest importance
    forest = RandomForestClassifier(n_estimators=500, min_samples_leaf=3, class_weight="balanced",
                                    random_state=SEED).fit(Xd, yd)
    imp = pd.Series(forest.feature_importances_, index=X.columns).sort_values()[-10:]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh([plain(i) for i in imp.index], imp.values * 100, color=AQUA, height=.6)
    ax.set_xlabel("Importance (% of the forest's splits)")
    fig.suptitle("Random Forest: shows WHAT it uses,\nbut not whether it points to Alzheimer's or healthy", fontsize=11)
    save(fig, a.out, "3_rf_importance.png")
    say("RF top 5: " + "; ".join(plain(i) for i in imp.index[::-1][:5]))

    # ---- 4. overfitting check: training vs validation accuracy in the SAME nested CV
    #      Standard repeated stratified 5-fold CV (5 folds x 10 repeats = 50 rounds) on the 52
    #      development people. Every model is tuned inside each training fold (inner 5-fold),
    #      exactly like the results table. Each round records accuracy on the people it trained
    #      on and on the left-out fold. Gap = train - validation = how much it memorized.
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=a.repeats, random_state=SEED)
    five = {"Logistic Reg. (L1)": zoo["LogReg L1"], "Logistic Reg. (L2)": zoo["LogReg L2"],
            "SVM (RBF)": zoo["SVM RBF"], "Random Forest": zoo["Random Forest"],
            "Neural Net (MLP)": zoo["Neural Net (MLP)"]}
    rows = []
    for name, (est, grid) in five.items():
        r = cross_validate(rf.tuned(est, grid), Xd, yd, cv=outer, scoring="accuracy",
                           return_train_score=True, n_jobs=-1)
        rows.append(dict(model=name, train=r["train_score"].mean(), train_sd=r["train_score"].std(),
                         val=r["test_score"].mean(), val_sd=r["test_score"].std()))
        say(f"Train vs validation (5x{a.repeats} nested CV) {name}: train {rows[-1]['train']:.3f}, "
            f"validation {rows[-1]['val']:.3f} +/- {rows[-1]['val_sd']:.3f}, gap {rows[-1]['train'] - rows[-1]['val']:.3f}")
    tv = pd.DataFrame(rows); tv["gap"] = tv["train"] - tv["val"]
    tv.round(3).to_csv(os.path.join(a.out, "4_train_vs_validation.csv"), index=False)
    x = np.arange(len(tv)); w = .38
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - w / 2, tv["train"], w, color=BLUE, label="Training folds (people it learned from)")
    ax.bar(x + w / 2, tv["val"], w, yerr=tv["val_sd"], capsize=4, color=ORANGE, hatch="//",
           edgecolor="white", label="Validation fold (unseen people)")
    for i, r in tv.iterrows():
        ax.text(i, max(r["train"], r["val"] + r["val_sd"]) + .03, f"gap {r['gap']:.0%}",
                ha="center", fontsize=10, color="#1a1a1a")
    ax.set_xticks(x); ax.set_xticklabels(tv["model"], fontsize=10)
    ax.set_ylabel(f"Accuracy (mean of {5 * a.repeats} rounds)"); ax.set_ylim(0, 1.18)
    ax.set_yticks(np.arange(0, 1.01, .2))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=2)
    fig.suptitle("Training vs validation accuracy, repeated stratified 5-fold CV (5 x " + str(a.repeats) + ", nested tuning)\n"
                 "Large gap = memorizing the training people (overfitting)", fontsize=11)
    save(fig, a.out, "4_train_vs_validation.png")
    say(f"Neural net weights: 32 hidden = {X.shape[1] * 32 + 32 + 32 + 1:,}; "
        f"16 hidden = {X.shape[1] * 16 + 16 + 16 + 1:,}; training people per fold ~{int(len(yd) * .8)}")

    # ---- 5. what logistic regression learned: how often L1 keeps each feature, and its direction
    l1 = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(
        penalty="l1", solver="liblinear", class_weight="balanced", max_iter=5000))])
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=a.repeats, random_state=SEED)
    counts, signs = pd.Series(0.0, index=X.columns), pd.Series(0.0, index=X.columns)
    nz = []
    for tr_i, _ in outer.split(Xd, yd):
        g = GridSearchCV(l1, {"c__C": np.logspace(-2, 1, 13)}, scoring="neg_log_loss",
                         cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).fit(Xd.iloc[tr_i], yd[tr_i])
        coef = pd.Series(g.best_estimator_["c"].coef_[0], index=X.columns)
        counts += coef != 0; signs += np.sign(coef); nz.append(int((coef != 0).sum()))
    n_rounds = 5 * a.repeats
    top = (counts / n_rounds).sort_values()[-10:]
    direction = signs[top.index]
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.barh([plain(i) for i in top.index], top.values * 100,
            color=[ORANGE if d > 0 else BLUE for d in direction], height=.6)
    ax.set_xlabel(f"% of {n_rounds} training rounds in which L1 kept this feature")
    fig.suptitle("Logistic regression (L1): which features it keeps, and which way they point", fontsize=11)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ORANGE, label="pushes toward Alzheimer's"),
                       Patch(color=BLUE, label="pushes toward healthy")], frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    save(fig, a.out, "5_lr_what_it_learned.png")
    say(f"L1 keeps a median of {int(np.median(nz))} of 228 features per round (range {min(nz)}-{max(nz)})")
    for i in top.index[::-1][:5]:
        say(f"  kept in {counts[i] / n_rounds:.0%} of rounds: {plain(i)} -> {'AD' if signs[i] > 0 else 'healthy'}")

    with open(os.path.join(a.out, "numbers.txt"), "w") as fh:
        fh.write("\n".join(LOG))
    print(f"\nAll outputs written to: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
