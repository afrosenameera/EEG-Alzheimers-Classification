"""
Final pipeline: ds004504, AD vs CN, participant-level features.

What changed since the mid-report (run_baseline.py):
  1. Band-power fix: 0.5 Hz resolution and bands that tile 0.5-45 Hz exactly,
     so the five relative powers now sum to 1.0 (was ~0.89).
  2. Noisy-chunk removal: per participant, 2-s chunks with an unusually large
     peak-to-peak amplitude are dropped before averaging.
  3. Held-out test: 20% of participants (stratified) are set aside FIRST and
     used once at the end. All model comparison happens on the other 80%.
  4. Comparison models + baselines: SVM (linear, RBF), Random Forest, kNN,
     Decision Tree, Gradient Boosting, "always AD", and age only.

Usage
-----
  python run_final.py --root /path/to/ds004504 --out final_results
  python run_final.py --demo --out demo_results    # synthetic data, tests code only

Needs: numpy pandas scipy scikit-learn matplotlib mne
Demo mode produces fake signals: NEVER put demo numbers in any results.
"""
import argparse
import glob
import os
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_validate,
                                     train_test_split, validation_curve)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Bands are half-open [lo, hi) and tile 0.5-45 Hz with no gaps (gamma includes 45).
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 25), "gamma": (25, 45)}
F_LO, F_HI = 0.5, 45.0
SEED = 0
EPOCH_S, OVERLAP_S = 2.0, 1.0
REJECT_Z = 5.0          # chunk dropped if its amplitude is > 5 robust SDs above the person's median
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


# ---------------------------------------------------------------- features
def band_masks(f):
    masks = {}
    for b, (lo, hi) in BANDS.items():
        masks[b] = (f >= lo) & ((f < hi) if b != "gamma" else (f <= hi))
    total = (f >= F_LO) & (f <= F_HI)
    return masks, total


def subject_features(data, sfreq, ch_names):
    """data: (n_channels, n_times) in volts.
    Returns (feature dict, mean PSD over channels, freqs, n_chunks, n_rejected)."""
    win, step = int(EPOCH_S * sfreq), int((EPOCH_S - OVERLAP_S) * sfreq)
    starts = list(range(0, data.shape[1] - win + 1, step))
    chunks = np.stack([data[:, s:s + win] for s in starts])          # (n_chunks, ch, time)

    # --- noisy-chunk removal (robust z-score of the worst channel's peak-to-peak)
    ptp = np.ptp(chunks, axis=-1).max(axis=1)                         # (n_chunks,)
    med = np.median(ptp)
    mad = np.median(np.abs(ptp - med)) * 1.4826 + 1e-20
    keep_chunk = (ptp - med) / mad <= REJECT_Z
    good = chunks[keep_chunk]

    # --- PSD: one Hann-windowed periodogram per 2-s chunk -> 0.5 Hz resolution
    f, p = welch(good, fs=sfreq, nperseg=win, noverlap=0, axis=-1)    # (n_good, ch, freq)
    df = f[1] - f[0]
    masks, total_m = band_masks(f)
    total = p[..., total_m].sum(-1) * df                              # rectangle rule
    abs_b = np.stack([p[..., m].sum(-1) * df for m in masks.values()], -1)   # (n_good, ch, band)
    rel_b = abs_b / total[..., None]
    abs_m, rel_m = abs_b.mean(0), rel_b.mean(0)                       # (ch, band)

    feats = {}
    for ci, ch in enumerate(ch_names):
        for bi, b in enumerate(BANDS):
            feats[f"{ch}_{b}_abs"] = np.log10(abs_m[ci, bi])
            feats[f"{ch}_{b}_rel"] = rel_m[ci, bi]
        d, t, a, be = abs_m[ci, :4]
        feats[f"{ch}_theta_alpha"] = t / a
        feats[f"{ch}_slow_fast"] = (d + t) / (a + be)
    show = (f >= 1) & (f <= F_HI)
    coverage = rel_m.sum(1).mean()
    return feats, p.mean((0, 1))[show], f[show], len(chunks), int((~keep_chunk).sum()), coverage


def load_real(root):
    import mne
    part = pd.read_csv(os.path.join(root, "participants.tsv"), sep="\t")
    part = part[part["Group"].isin(["A", "C"])]                       # AD vs CN only
    rows, psd_list, ref_ch, freqs = [], [], None, None
    for _, r in part.iterrows():
        pid = r["participant_id"]
        hits = glob.glob(os.path.join(root, "derivatives", pid, "eeg", "*_eeg.set"))
        if not hits:
            raise FileNotFoundError(f"no preprocessed .set file for {pid}")
        raw = mne.io.read_raw_eeglab(hits[0], preload=True, verbose=False)
        chs = list(raw.ch_names)
        ref_ch = ref_ch or chs
        assert chs == ref_ch, f"channel order differs for {pid}"
        feats, psd, freqs, n, nrej, cov = subject_features(raw.get_data(), raw.info["sfreq"], chs)
        feats.update(participant_id=pid, label=int(r["Group"] == "A"), age=r.get("Age", np.nan),
                     n_chunks=n, n_rejected=nrej, band_coverage=cov)
        rows.append(feats)
        psd_list.append(psd)
        print(f"done {pid}: {n} chunks, {nrej} rejected", flush=True)
    return pd.DataFrame(rows), np.array(psd_list), freqs


def load_demo(n_ad=36, n_cn=29, ch=19, sfreq=500, secs=60):
    rng = np.random.default_rng(SEED)
    names = [f"ch{i}" for i in range(ch)]
    rows, psds, freqs = [], [], None
    t = np.arange(secs * sfreq) / sfreq
    for i in range(n_ad + n_cn):
        ad = i < n_ad
        x = rng.normal(size=(ch, t.size))
        x += (1.0 if not ad else 0.6) * np.sin(2 * np.pi * (10 if not ad else 8) * t)
        x[:, 5000:5200] += 40 * rng.normal(size=(ch, 200))               # one artifact burst
        feats, psd, freqs, n, nrej, cov = subject_features(x * 1e-5, sfreq, names)
        feats.update(participant_id=f"demo{i}", label=int(ad), age=rng.normal(67, 7),
                     n_chunks=n, n_rejected=nrej, band_coverage=cov)
        rows.append(feats)
        psds.append(psd)
    return pd.DataFrame(rows), np.array(psds), freqs


# ---------------------------------------------------------------- models
def scaled(clf):
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def model_zoo():
    """name -> (estimator, param grid or None). Grids are tuned in the inner CV loop."""
    Cs = np.logspace(-3, 2, 11)
    return {
        "LogReg L2": (scaled(LogisticRegression(penalty="l2", solver="liblinear",
                      class_weight="balanced", max_iter=5000)), {"clf__C": Cs}),
        "LogReg L1": (scaled(LogisticRegression(penalty="l1", solver="liblinear",
                      class_weight="balanced", max_iter=5000)), {"clf__C": Cs}),
        "SVM linear": (scaled(SVC(kernel="linear", class_weight="balanced")),
                       {"clf__C": np.logspace(-4, 0, 5)}),
        "SVM RBF": (scaled(SVC(kernel="rbf", class_weight="balanced")),
                    {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 1e-3, 1e-2]}),
        "kNN": (scaled(KNeighborsClassifier()), {"clf__n_neighbors": [3, 5, 7, 9, 11]}),
        "Decision Tree": (scaled(DecisionTreeClassifier(class_weight="balanced", random_state=SEED)),
                          {"clf__max_depth": [2, 3, 4], "clf__min_samples_leaf": [1, 3, 5]}),
        "Random Forest": (scaled(RandomForestClassifier(n_estimators=300, class_weight="balanced",
                          random_state=SEED)),
                          {"clf__max_features": ["sqrt", 0.1], "clf__min_samples_leaf": [1, 3]}),
        "Gradient Boosting": (scaled(GradientBoostingClassifier(n_estimators=100, random_state=SEED)),
                              {"clf__learning_rate": [0.05, 0.1], "clf__max_depth": [1, 2]}),
    }


def tuned(est, grid):
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
    return GridSearchCV(est, grid, cv=inner, scoring="roc_auc", n_jobs=1)


SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def summarize(res):
    return {s: (res[f"test_{s}"].mean(), res[f"test_{s}"].std()) for s in SCORING}


# ---------------------------------------------------------------- analysis
def eda(df, X, y, psd, freqs, out):
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for lab, name, col in [(1, "AD", "#2a6fdb"), (0, "CN", "#e07b39")]:
        m, s = psd[y == lab].mean(0), psd[y == lab].std(0) / np.sqrt((y == lab).sum())
        ax.semilogy(freqs, m, label=name, color=col, lw=2)
        ax.fill_between(freqs, m - s, m + s, alpha=0.25, color=col, lw=0)
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Power (V$^2$/Hz)"); ax.legend(frameon=False)
    save(fig, out, "eda_mean_psd")

    rel_alpha = X[[c for c in X if c.endswith("_alpha_rel")]].mean(1)
    th_al = X[[c for c in X if c.endswith("_theta_alpha")]].mean(1)
    fig, axs = plt.subplots(1, 2, figsize=(5, 3.2))
    for a, v, t in zip(axs, [rel_alpha, th_al], ["Relative alpha", "Theta/alpha ratio"]):
        a.boxplot([v[y == 0], v[y == 1]], widths=0.5)
        a.set_xticks([1, 2]); a.set_xticklabels(["CN", "AD"])
        a.set_title(t, fontsize=11)
    save(fig, out, "eda_boxplots")

    rej = df["n_rejected"].sum() / df["n_chunks"].sum()
    summary = {
        "participants": len(y), "AD": int(y.sum()), "CN": int((1 - y).sum()), "features": X.shape[1],
        "n_missing": int(X.isna().sum().sum()), "n_zero_variance": int((X.std() == 0).sum()),
        "chunks_total": int(df["n_chunks"].sum()), "chunks_rejected": int(df["n_rejected"].sum()),
        "pct_chunks_rejected": round(100 * rej, 2),
        "band_coverage_mean": round(df["band_coverage"].mean(), 4),
        "rel_alpha_AD": round(rel_alpha[y == 1].mean(), 4), "rel_alpha_CN": round(rel_alpha[y == 0].mean(), 4),
        "theta_alpha_AD": round(th_al[y == 1].mean(), 3), "theta_alpha_CN": round(th_al[y == 0].mean(), 3),
    }
    if df["age"].notna().all():
        for lab, name in [(1, "AD"), (0, "CN")]:
            summary[f"age_{name}"] = f"{df.loc[y == lab, 'age'].mean():.1f} +/- {df.loc[y == lab, 'age'].std():.1f}"
    pd.Series(summary).to_csv(os.path.join(out, "eda_summary.csv"), header=False)
    print("\nEDA summary:"); [print(f"  {k}: {v}") for k, v in summary.items()]


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name + ".pdf"))
    fig.savefig(os.path.join(out, name + ".png"), dpi=300)
    plt.close(fig)


def analyse(df, psd, freqs, out, repeats):
    os.makedirs(out, exist_ok=True)
    meta = ["participant_id", "label", "age", "n_chunks", "n_rejected", "band_coverage"]
    X = df.drop(columns=meta)
    y = df["label"].values
    df.to_csv(os.path.join(out, "features.csv"), index=False)
    eda(df, X, y, psd, freqs, out)

    # ---- 1. set the held-out test group aside FIRST
    idx = np.arange(len(y))
    dev, test = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    Xd, yd, Xt, yt = X.iloc[dev], y[dev], X.iloc[test], y[test]
    pd.DataFrame({"participant_id": df["participant_id"].iloc[test]}).to_csv(
        os.path.join(out, "heldout_participants.csv"), index=False)
    print(f"\nDevelopment set: {len(dev)} people   Held-out test set: {len(test)} people")

    # ---- 2. compare all models with repeated nested CV on the development set only
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=SEED)
    rows = []
    baselines = {
        "Always AD (baseline)": (DummyClassifier(strategy="constant", constant=1), X),
        "Age only (baseline)": (scaled(LogisticRegression(class_weight="balanced")), df[["age"]]),
    }
    for name, (est, XX) in baselines.items():
        if XX.isna().any().any():
            print(f"skip {name}: missing values"); continue
        res = cross_validate(est, XX.iloc[dev], yd, cv=outer, scoring=SCORING, n_jobs=-1)
        rows.append({"model": name, **summarize(res)})
        print(f"{name:22s} AUC {rows[-1]['roc_auc'][0]:.3f}")
    for name, (est, grid) in model_zoo().items():
        res = cross_validate(tuned(est, grid), Xd, yd, cv=outer, scoring=SCORING, n_jobs=-1)
        rows.append({"model": name, **summarize(res)})
        print(f"{name:22s} AUC {rows[-1]['roc_auc'][0]:.3f} +/- {rows[-1]['roc_auc'][1]:.3f}"
              f"   acc {rows[-1]['accuracy'][0]:.3f}", flush=True)

    table = pd.DataFrame([{"model": r["model"], **{s: f"{r[s][0]:.3f} +/- {r[s][1]:.3f}" for s in SCORING}}
                          for r in rows])
    table.to_csv(os.path.join(out, "cv_results_all_models.csv"), index=False)
    comparison_chart(rows, out, len(dev), repeats)

    # ---- 3. pick the final model by mean CV AUC (ignoring baselines), test ONCE on held-out
    zoo = model_zoo()
    cands = [r for r in rows if r["model"] in zoo]
    best = max(cands, key=lambda r: r["roc_auc"][0])["model"]
    hold = []
    for name in dict.fromkeys([best, "LogReg L1", "LogReg L2"]):      # best + the two main models
        g = tuned(*zoo[name]).fit(Xd, yd)
        pred = g.predict(Xt)
        score = g.decision_function(Xt) if hasattr(g, "decision_function") else g.predict_proba(Xt)[:, 1]
        hold.append({"model": name, "selected_as_best": name == best,
                     "accuracy": accuracy_score(yt, pred), "precision": precision_score(yt, pred, zero_division=0),
                     "recall": recall_score(yt, pred), "f1": f1_score(yt, pred),
                     "roc_auc": roc_auc_score(yt, score), "n_test": len(yt)})
        if name == best:
            cm = confusion_matrix(yt, pred)
            ConfusionMatrixDisplay(cm, display_labels=["CN", "AD"]).plot(colorbar=False, cmap="Blues")
            plt.title(f"{name}: held-out test ({len(yt)} people)", fontsize=11)
            save(plt.gcf(), out, "confusion_heldout_best")
    pd.DataFrame(hold).round(3).to_csv(os.path.join(out, "heldout_results.csv"), index=False)
    print(f"\nBest model by CV AUC: {best}\nHeld-out test:"); print(pd.DataFrame(hold).round(3).to_string(index=False))

    # ---- 4. interpretation: L1 coefficients and the overfitting curve (development set only)
    g = tuned(*zoo["LogReg L1"]).fit(Xd, yd)
    coef = pd.Series(g.best_estimator_["clf"].coef_[0], index=X.columns)
    nz = coef[coef != 0].sort_values()
    coef.to_csv(os.path.join(out, "coef_l1.csv"), header=["coef"])
    print(f"\nL1: best C = {g.best_params_['clf__C']:.3g}, non-zero features = {len(nz)} of {len(coef)}")
    print(nz.round(3).to_string())
    if len(nz):
        top = nz.reindex(nz.abs().sort_values().index)[-12:]
        fig, ax = plt.subplots(figsize=(5, 0.4 * len(top) + 1.2))
        ax.barh(top.index, top.values, color=["#2a6fdb" if v > 0 else "#e07b39" for v in top.values], height=0.6)
        ax.axvline(0, color="#555", lw=0.8)
        ax.set_xlabel("Standardized coefficient\n(positive = toward AD, negative = toward CN)")
        save(fig, out, "coef_l1")

    Cs = np.logspace(-3, 2, 11)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for name, col in [("LogReg L2", "#2a6fdb"), ("LogReg L1", "#e07b39")]:
        tr, va = validation_curve(zoo[name][0], Xd, yd, param_name="clf__C", param_range=Cs,
                                  cv=cv, scoring="neg_log_loss", n_jobs=-1)
        ax.semilogx(Cs, -tr.mean(1), "--", color=col, lw=2, label=f"{name[-2:]} training")
        ax.semilogx(Cs, -va.mean(1), "-", color=col, lw=2, label=f"{name[-2:]} validation")
    ax.set_xlabel("C  (left = strong regularization, right = weak)"); ax.set_ylabel("Log-loss (lower = better)")
    ax.legend(frameon=False, fontsize=9)
    save(fig, out, "loss_vs_C")
    print(f"\nAll outputs written to: {os.path.abspath(out)}")


def comparison_chart(rows, out, n_dev, repeats):
    names = [r["model"] for r in rows]
    m = np.array([r["roc_auc"][0] for r in rows]); s = np.array([r["roc_auc"][1] for r in rows])
    order = np.argsort(m)
    cols = ["#9aa0a6" if "baseline" in names[i] else "#2a6fdb" for i in order]
    fig, ax = plt.subplots(figsize=(6, 0.42 * len(rows) + 1.3))
    ax.barh([names[i] for i in order], m[order], xerr=s[order], color=cols, height=0.6,
            error_kw={"ecolor": "#444", "lw": 1, "capsize": 3})
    ax.axvline(0.5, color="#555", lw=0.8, ls="--")
    ax.text(0.51, len(rows) - 0.45, "chance (0.5)", fontsize=9, color="#555")
    for i, k in enumerate(order):
        ax.text(min(m[k] + s[k], 1.0) + 0.01, i, f"{m[k]:.2f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.12); ax.set_xlabel(f"ROC-AUC (mean ± SD, 5-fold × {repeats} repeats, {n_dev} people)")
    ax.grid(axis="x", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
    save(fig, out, "model_comparison_auc")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="path to the ds004504 folder")
    ap.add_argument("--demo", action="store_true", help="synthetic data to test the code")
    ap.add_argument("--out", default="final_results")
    ap.add_argument("--repeats", type=int, default=10, help="CV repeats (use 2 for a quick test)")
    a = ap.parse_args()
    if a.demo:
        df, psd, freqs = load_demo()
    else:
        assert a.root, "give --root or use --demo"
        df, psd, freqs = load_real(a.root)
    analyse(df, psd, freqs, a.out, a.repeats)
