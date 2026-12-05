"""Revision (R2-C7): variability from the random noise draw.

The seed-0 models were evaluated under the same noise conditions in three
independent runs, each with a new noise draw: the main sweep (clamped AUROC),
the raw-score check (raw and clamped AUROC) and the per-image score run used
for the fixed-threshold analysis (raw scores, AUROC recomputed here). Non-noise
conditions are deterministic and serve as a check (differences ~1e-6).
"""
import csv
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
OUT = os.path.join(R, "revision", "noise_redraw.csv")
METHODS = ["PaDiM", "PatchCore", "ReverseDistillation", "EfficientAD"]
NOISE = ["gaussian", "salt_pepper"]


def auroc(y, s):
    order = np.argsort(s, kind="stable"); s_sorted = s[order]
    _, inv, cnt = np.unique(s_sorted, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt); avg = (csum - cnt + 1 + csum) / 2.0
    ranks = np.empty(len(s)); ranks[order] = avg[inv]
    n1 = y.sum(); n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)


def main():
    main_cl = {}
    for r in csv.DictReader(open(os.path.join(R, "stress_all.csv"))):
        if r["seed"] == "0" and r["method"] in METHODS:
            main_cl[(r["category"], r["method"], r["perturbation"], int(r["severity_index"]))] = float(r["image_AUROC"])
    chk_cl, chk_raw = {}, {}
    for r in csv.DictReader(open(os.path.join(R, "raw_score_check.csv"))):
        if r["placement"] == "input" and r["status"] == "ok":
            k = (r["category"], r["method"], r["perturbation"], int(r["severity_index"]))
            chk_cl[k] = float(r["image_AUROC_clamped"]); chk_raw[k] = float(r["image_AUROC_raw"])
    tmp = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(R, "image_scores.csv"))):
        if r["placement"] == "input":
            tmp[(r["category"], r["method"], r["perturbation"], int(r["severity_index"]))].append(
                (int(r["image_index"]), int(r["label"]), float(r["raw_score"])))
    img_raw = {}
    for k, v in tmp.items():
        v.sort(); img_raw[k] = auroc(np.array([x[1] for x in v]), np.array([x[2] for x in v]))

    rows = []
    def compare(name, A, Bd):
        common = [k for k in A if k in Bd]
        for fam, sel in (("noise", lambda k: k[2] in NOISE and k[3] > 0),
                         ("non-noise", lambda k: k[2] not in NOISE)):
            ks = [k for k in common if sel(k)]
            d = np.array([A[k] - Bd[k] for k in ks])
            # category-averaged values per (method, perturbation, severity)
            grp = defaultdict(list)
            for k in ks: grp[(k[1], k[2], k[3])].append(A[k] - Bd[k])
            dm = np.array([np.mean(v) for v in grp.values()])
            # four-method and category mean, as in the tables
            grp2 = defaultdict(list)
            for k in ks: grp2[(k[2], k[3])].append(A[k] - Bd[k])
            dm2 = np.array([np.mean(v) for v in grp2.values()])
            r = dict(comparison=name, family=fam, n=len(d),
                     single_mean_abs=round(np.abs(d).mean(), 4),
                     single_max_abs=round(np.abs(d).max(), 4),
                     cat_mean_mean_abs=round(np.abs(dm).mean(), 4),
                     cat_mean_max_abs=round(np.abs(dm).max(), 4),
                     table_cell_max_abs=round(np.abs(dm2).max(), 4))
            rows.append(r); print(r)
    compare("main sweep vs raw-score check (clamped)", main_cl, chk_cl)
    compare("raw-score check vs per-image run (raw)", chk_raw, img_raw)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("->", OUT)


if __name__ == "__main__":
    main()
