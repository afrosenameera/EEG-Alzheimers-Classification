"""
Step 1 for the external dataset (Cejnek et al., figshare 5450293).
Prints the folder layout, any text/description files, and what is inside
the first few .mat files. Used once to understand the file format.

Usage:
  python inspect_external.py --root /path/to/unzipped/dataset_folder
Needs: numpy scipy (h5py only if the .mat files are MATLAB v7.3)
"""
import argparse, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--n", type=int, default=3, help="how many .mat files to open")
a = ap.parse_args()

mats, texts = [], []
print("=== FOLDER LAYOUT (first 60 entries) ===")
count = 0
for d, subdirs, files in os.walk(a.root):
    depth = d[len(a.root):].count(os.sep)
    if count < 60:
        print("  " * depth + os.path.basename(d) + "/", f"({len(files)} files)")
        count += 1
    for f in sorted(files):
        p = os.path.join(d, f)
        if f.lower().endswith(".mat"):
            mats.append(p)
        elif f.lower().endswith((".txt", ".md", ".csv", ".tsv", ".json")):
            texts.append(p)
print(f"\nTotal .mat files: {len(mats)}   text files: {len(texts)}")

print("\n=== TEXT / DESCRIPTION FILES ===")
for p in texts[:5]:
    print(f"\n--- {p} ---")
    with open(p, errors="replace") as fh:
        print(fh.read(3000))

print("\n=== FIRST .mat FILES ===")
for p in sorted(mats)[: a.n]:
    print(f"\n--- {p}  ({os.path.getsize(p)/1e6:.1f} MB) ---")
    try:
        from scipy.io import loadmat
        m = loadmat(p, squeeze_me=False)
        for k, v in m.items():
            if k.startswith("__"):
                continue
            if isinstance(v, np.ndarray):
                print(f"  key={k!r} type=ndarray shape={v.shape} dtype={v.dtype}")
                if v.dtype.names:
                    print("    struct fields:", v.dtype.names)
                    for fld in v.dtype.names:
                        x = v[fld].flat[0]
                        print(f"      {fld}: {type(x).__name__} {getattr(x,'shape','')} "
                              f"{getattr(x,'dtype','')} sample={np.ravel(x)[:5] if hasattr(x,'shape') else x}")
                elif v.dtype.kind in "fiu" and v.size:
                    print(f"    min={v.min():.4g} max={v.max():.4g} first values={np.ravel(v)[:5]}")
                elif v.dtype.kind in "US" or v.dtype == object:
                    print("    content:", np.ravel(v)[:20])
            else:
                print(f"  key={k!r} type={type(v).__name__} value={v}")
    except NotImplementedError:
        import h5py
        with h5py.File(p, "r") as h:
            h.visititems(lambda n, o: print("  h5:", n, getattr(o, "shape", ""), getattr(o, "dtype", "")))
print("\nDone.")
