"""
Two feature checks:
  1. Leakage check: does any single feature (almost) perfectly predict AD vs CN?
     (a feature ~100% correlated with the label should be removed)
  2. Impact of dropping features: remove redundant features (pairs with |r| > 0.95,
     chosen on the training folds only) and see whether performance changes.

Usage (Desktop, next to run_final.py):
  python3 check_features.py --features final_results/features.csv --out feature_checks
"""
import argparse
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import run_final as rf

META = ["participant_id", "label", "age", "n_chunks", "n_rejected", "band_coverage"]
SEED = 0


class DropCorrelated(BaseEstimator, TransformerMixin):
    """Drops one feature from every pair with |r| > threshold. Fit on training data only."""
    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        c = np.abs(np.corrcoef(np.asarray(X, float).T))
        upper = np.triu(c, k=1)
        self.keep_ = np.where(~(upper > self.threshold).any(axis=0))[0]
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.keep_]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="final_results/features.csv")
    ap.add_argument("--out", default="feature_checks")
    ap.add_argument("--repeats", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.features)
    X, y = df.drop(columns=META), df["label"].values
    dev, _ = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
    Xd, yd = X.iloc[dev], y[dev]

    # ---- 1. leakage check, on the development set only
    rows = []
    for c in X.columns:
        auc = roc_auc_score(yd, Xd[c])
        r = np.corrcoef(Xd[c], yd)[0, 1]
        rows.append({"feature": c, "single_feature_auc": max(auc, 1 - auc), "corr_with_label": r})
    uni = pd.DataFrame(rows).sort_values("single_feature_auc", ascending=False)
    uni.round(3).to_csv(os.path.join(a.out, "single_feature_check.csv"), index=False)
    age_auc = roc_auc_score(yd, df["age"].iloc[dev])
    print("1) LEAKAGE CHECK: how well does each feature predict AD vs CN ALONE? (development set, 52 people)")
    print(f"   Best single feature: {uni.iloc[0]['feature']}  AUC {uni.iloc[0]['single_feature_auc']:.3f}  "
          f"|r| with label {abs(uni.iloc[0]['corr_with_label']):.3f}")
    print(f"   Highest |correlation| with the label over all 228 features: {uni['corr_with_label'].abs().max():.3f}")
    print(f"   Features with |r| > 0.95 (near-perfect, would be leakage): {(uni['corr_with_label'].abs() > 0.95).sum()}")
    print(f"   Age alone: AUC {max(age_auc, 1 - age_auc):.3f}")
    print("   Top 10 single features:"); print(uni.head(10).round(3).to_string(index=False))

    # ---- 2. impact of dropping redundant features
    full_c = np.abs(np.corrcoef(Xd.values.T))
    n_pairs = int((np.triu(full_c, 1) > 0.95).sum())
    kept = len(DropCorrelated().fit(Xd).keep_)
    print(f"\n2) REDUNDANT FEATURES: {n_pairs} feature pairs have |r| > 0.95 with each other")
    print(f"   Dropping one of each pair keeps about {kept} of {X.shape[1]} features "
          f"(chosen inside each training fold, never on test people)")
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=a.repeats, random_state=SEED)
    res = []
    for pen in ["l1", "l2"]:
        for drop in [False, True]:
            steps = ([("drop", DropCorrelated(0.95))] if drop else []) + [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(penalty=pen, solver="liblinear", class_weight="balanced", max_iter=5000))]
            est = rf.tuned(Pipeline(steps), {"clf__C": np.logspace(-3, 2, 11)})
            cv = cross_validate(est, Xd, yd, cv=outer, scoring=["roc_auc", "accuracy"], n_jobs=-1)
            res.append({"model": f"LogReg {pen.upper()}", "features": f"~{kept} (redundant dropped)" if drop else "228 (all)",
                        "auc": f"{cv['test_roc_auc'].mean():.3f} +/- {cv['test_roc_auc'].std():.3f}",
                        "accuracy": f"{cv['test_accuracy'].mean():.3f} +/- {cv['test_accuracy'].std():.3f}"})
            print(f"   {res[-1]['model']}  {res[-1]['features']:24s} AUC {res[-1]['auc']}  acc {res[-1]['accuracy']}", flush=True)
    pd.DataFrame(res).to_csv(os.path.join(a.out, "drop_redundant_features.csv"), index=False)

    # class weights actually used
    n, n_ad = len(yd), int(yd.sum())
    print(f"\n3) CLASS WEIGHTS ('balanced' = n / (2 x class count)), development set: "
          f"AD {n}/(2x{n_ad}) = {n / (2 * n_ad):.3f}, CN {n}/(2x{n - n_ad}) = {n / (2 * (n - n_ad)):.3f}")
    print(f"\nAll outputs written to: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
