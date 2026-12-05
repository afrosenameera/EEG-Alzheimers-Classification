"""
External validation on an independent dataset (Cejnek et al., figshare 5450293).

Idea: train ONLY on our 65 ds004504 participants, then test the frozen model on a
different hospital's recordings. No external labels are used for training.

Because the external files have no electrode names (and some have 18 channels),
we use 7 electrode-averaged, scale-free features:
  mean relative power of delta, theta, alpha, beta, gamma  (5)
  mean theta/alpha ratio and mean slow/fast ratio          (2)

Usage (from the Desktop, where run_final.py and final_results/ are):
  python3 external_test.py --features final_results/features.csv --ext dataset --out external_results

Needs: numpy pandas scipy scikit-learn matplotlib, and run_final.py in the same folder.
"""
import argparse
import os
import re
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import run_final as rf   # reuse the exact same chunking, noise removal and band-power code

BANDS = list(rf.BANDS)                                   # delta theta alpha beta gamma
FEATS = [f"rel_{b}" for b in BANDS] + ["theta_alpha", "slow_fast"]
SEED = 0


# ---------------------------------------------------------------- our dataset (training)
def summarize_ds004504(path):
    df = pd.read_csv(path)
    out = pd.DataFrame({"participant_id": df["participant_id"], "label": df["label"]})
    for b in BANDS:
        out[f"rel_{b}"] = df[[c for c in df if c.endswith(f"_{b}_rel")]].mean(1)
    out["theta_alpha"] = df[[c for c in df if c.endswith("_theta_alpha")]].mean(1)
    out["slow_fast"] = df[[c for c in df if c.endswith("_slow_fast")]].mean(1)
    return out


# ---------------------------------------------------------------- external dataset
def read_fs_table(readme):
    """readme lines end with '<sampling rate>  <ID>', e.g. '... 256  AD1'."""
    fs = {}
    with open(readme, errors="replace") as fh:
        for line in fh:
            m = re.search(r"(\d+)\s+(\*?[A-Za-z]+\d*\w*\.?\w*)\s*$", line.strip())
            if m and m.group(1).isdigit():
                fs[m.group(2).lower()] = int(m.group(1))
    return fs


def group_of(path_parts):
    top = path_parts[0].lower()
    if top.startswith("ad"):
        return 1
    if any(k in top for k in ("normal", "control", "healthy", "hc", "cn")):
        return 0
    return None                                          # MCI or anything else: skipped


def load_mat(p):
    m = loadmat(p)
    arrs = [v for k, v in m.items() if not k.startswith("__") and isinstance(v, np.ndarray)
            and v.ndim == 2 and v.dtype.kind == "f"]
    x = max(arrs, key=lambda a: a.size).astype(float)
    return x.T if x.shape[0] > x.shape[1] else x          # -> (channels, samples)


def file_summary(x, sfreq):
    x = x[np.std(x, axis=1) > 0]                          # drop flat channels
    if x.shape[1] < rf.EPOCH_S * sfreq * 2:
        return None, 0
    feats, _, _, n, nrej, _ = rf.subject_features(x, sfreq, [f"c{i}" for i in range(len(x))])
    s = pd.Series(feats)
    row = {f"rel_{b}": s[[k for k in s.index if k.endswith(f"_{b}_rel")]].mean() for b in BANDS}
    row["theta_alpha"] = s[[k for k in s.index if k.endswith("_theta_alpha")]].replace(np.inf, np.nan).mean()
    row["slow_fast"] = s[[k for k in s.index if k.endswith("_slow_fast")]].replace(np.inf, np.nan).mean()
    return row, n - nrej


def subjects_of(root):
    """Yield (subject_id, label, folder, [files]). Handles both layouts:
    group/subject/*.mat  (one folder per person)  and  group/*.mat  (one file per person)."""
    for d, _, files in os.walk(root):
        rel = os.path.relpath(d, root).split(os.sep)
        mats = sorted(f for f in files if f.lower().endswith(".mat"))
        if rel == ["."] or not mats:
            continue
        label = group_of(rel)
        if label is None:
            continue
        if len(rel) >= 2:
            yield rel[1], label, d, mats
        else:                                             # loose files directly in AD/ or CONTROL/
            stems = {f[:-4].lower() for f in mats}
            for f in mats:
                s = f[:-4]
                if not s.lower().endswith("fir") and (s.lower() + "fir") in stems:
                    print(f"  note: {f} has a 'fir' twin, using only the fir version")
                    continue
                yield s, label, d, [f]


def load_external(root, loose_fs=None):
    fs_table = read_fs_table(os.path.join(root, "readme.txt"))
    rows, skipped = [], []
    for subj, label, d, mats in subjects_of(root):
        fs = fs_table.get(subj.lower())
        if fs is None:                                    # e.g. folder "Healthy3" vs readme "normal3"
            num = re.sub(r"\D", "", subj)
            fs = fs_table.get(("ad" if label else "normal") + num)
        if fs is None and loose_fs and len(mats) == 1:
            fs = loose_fs
        per_file, weights = [], []
        for f in mats:
            f_fs = fs_table.get("*fir.mat") if f.lower().endswith("fir.mat") and "*fir.mat" in fs_table else fs
            fs = fs or f_fs
            if f_fs is None:
                continue
            try:
                r, w = file_summary(load_mat(os.path.join(d, f)), f_fs)
            except Exception as e:                        # unreadable file: skip, keep going
                print(f"  could not read {subj}/{f}: {e}")
                continue
            if r is not None and w > 0:
                per_file.append(r); weights.append(w)
        if not per_file:
            skipped.append(subj); continue
        avg = pd.DataFrame(per_file).apply(lambda c: np.average(c.dropna(), weights=np.array(weights)[c.notna()]))
        rows.append({"subject": subj, "label": label, "fs": fs, "n_files": len(per_file), **avg.to_dict()})
        print(f"done {subj}: {len(per_file)} files, fs={fs}", flush=True)
    if skipped:
        print(f"\nSkipped (no usable files or unknown sampling rate): {skipped}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- evaluation
def evaluate(model, X, y, name):
    p = model.predict_proba(X)[:, 1]
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"test": name, "n_AD": int(y.sum()), "n_CN": int((1 - y).sum()),
            "roc_auc": roc_auc_score(y, p), "accuracy": accuracy_score(y, pred),
            "sensitivity (AD caught)": tp / (tp + fn), "specificity (CN correct)": tn / (tn + fp)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="final_results/features.csv")
    ap.add_argument("--ext", default="dataset")
    ap.add_argument("--out", default="external_results")
    ap.add_argument("--loose-fs", type=int, default=None,
                    help="sampling rate for one-file-per-person files whose rate the readme doesn't give")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # 1. train on ds004504 only (7 averaged features)
    tr = summarize_ds004504(a.features)
    Xtr, ytr = tr[FEATS], tr["label"].values
    pipe = Pipeline([("scale", StandardScaler()),
                     ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))])
    grid = GridSearchCV(pipe, {"clf__C": np.logspace(-3, 2, 11)}, scoring="neg_log_loss",
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    internal = cross_val_score(grid, Xtr, ytr, scoring="roc_auc",
                               cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED))
    model = grid.fit(Xtr, ytr).best_estimator_
    print(f"\nInternal check (ds004504, same 7 features): AUC {internal.mean():.3f} +/- {internal.std():.3f}")

    # 2. external features
    print("\nReading external dataset...")
    ex = load_external(a.ext, a.loose_fs).dropna(subset=FEATS)
    print("\nSampling rates used:", ex.groupby(["label", "fs"]).size().rename(index={0: "CN", 1: "AD"}, level=0).to_dict())
    ex.to_csv(os.path.join(a.out, "external_features.csv"), index=False)
    yex = ex["label"].values
    print(f"\nExternal participants used: {len(ex)}  (AD={yex.sum()}, CN={(1 - yex).sum()})")

    # 3. does the slowing pattern replicate? (group means, no model)
    print("\nGroup means (does the AD slowing pattern show up in the new hospital too?):")
    gm = pd.concat({"ds004504": tr.groupby("label")[["rel_alpha", "rel_theta", "theta_alpha"]].mean(),
                    "external": ex.groupby("label")[["rel_alpha", "rel_theta", "theta_alpha"]].mean()})
    gm.index = [f"{s} {'AD' if l else 'CN'}" for s, l in gm.index]
    print(gm.round(4).to_string()); gm.round(4).to_csv(os.path.join(a.out, "group_means.csv"))

    # 4. frozen model on the external data
    results = [{"test": "Internal CV (ds004504)", "n_AD": int(ytr.sum()), "n_CN": int((1 - ytr).sum()),
                "roc_auc": internal.mean()}]
    results.append(evaluate(model, ex[FEATS], yex, "External, as is"))
    # site re-centering: external features standardized with the external set's OWN mean/SD
    # (uses no external labels) -- removes overall equipment/site offsets
    z = (ex[FEATS] - ex[FEATS].mean()) / ex[FEATS].std()
    z = z * Xtr.std() + Xtr.mean()
    results.append(evaluate(model, z, yex, "External, site re-centered"))
    sub = ex["fs"] == 128                                     # same sampling rate for both groups
    if sub.any() and len(set(yex[sub])) == 2:
        zs = z[sub.values]
        results.append(evaluate(model, zs, yex[sub.values], "External re-centered, 128 Hz only"))
    res = pd.DataFrame(results).round(3)
    res.to_csv(os.path.join(a.out, "external_results.csv"), index=False)
    print("\nResults:"); print(res.to_string(index=False))

    pred = (model.predict_proba(z)[:, 1] >= 0.5).astype(int)
    ConfusionMatrixDisplay(confusion_matrix(yex, pred), display_labels=["CN", "AD"]).plot(colorbar=False, cmap="Blues")
    plt.title(f"External test, site re-centered ({len(yex)} people)", fontsize=11)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "external_confusion.png"), dpi=300); plt.close()

    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    names, vals = res["test"].tolist(), res["roc_auc"].tolist()
    ax.barh(names[::-1], vals[::-1], color=["#2a6fdb"] * (len(vals) - 1) + ["#9aa0a6"], height=0.55)
    ax.axvline(0.5, color="#555", lw=0.8, ls="--")
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.1); ax.set_xlabel("ROC-AUC (0.5 = chance)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "external_auc.png"), dpi=300); plt.close()
    print(f"\nAll outputs written to: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
