"""Revision (R2-C6): PatchCore with coreset ratios 1% (saved seed-0 models,
results/raw_score_check.csv), 5% and 10% (results/revision/patchcore_coreset.csv),
seed 0, raw and clamped image AUROC averaged over the 15 categories."""
import csv
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw_score_check.csv")
CORE = os.path.join(ROOT, "results", "revision", "patchcore_coreset.csv")
OUT = os.path.join(ROOT, "results", "revision", "patchcore_coreset_summary.csv")
PERTS = ["brightness", "contrast", "saturation", "gaussian", "salt_pepper",
         "rotation", "translation"]


def load():
    d = defaultdict(dict)   # (ratio, metric) -> {(cat, placement, pert, sev): auroc}
    for r in csv.DictReader(open(RAW)):
        if r["method"] == "PatchCore" and r["status"] == "ok":
            for m in ("raw", "clamped"):
                d[("0.01", m)][(r["category"], r["placement"], r["perturbation"],
                                int(r["severity_index"]))] = float(r[f"image_AUROC_{m}"])
    for r in csv.DictReader(open(CORE)):
        if r["status"] == "ok":
            for m in ("raw", "clamped"):
                d[(r["coreset_ratio"], m)][(r["category"], r["placement"], r["perturbation"],
                                           int(r["severity_index"]))] = float(r[f"image_AUROC_{m}"])
    return d


def main():
    d = load()
    cats = sorted({k[0] for k in d[("0.1", "raw")]})
    rows = []
    for ratio in ("0.01", "0.05", "0.1"):
        for m in ("raw", "clamped"):
            A = d[(ratio, m)]
            a = lambda pl, p, s: np.mean([A[(c, pl, p, s)] for c in cats])
            row = dict(coreset=ratio, scores=m, clean=round(a("input", "brightness", 0), 4))
            row["R"] = round(np.mean([a("input", p, s) - a("input", p, 0)
                                      for p in PERTS for s in range(1, 5)]), 4)
            for p in PERTS:
                row[f"d_{p}"] = round(a("input", p, 4) - a("input", p, 0), 4)
            for p in ("gaussian", "salt_pepper"):
                row[f"native_d_{p}"] = round(a("native", p, 4) - a("input", p, 0), 4)
                row[f"placement_{p}"] = round(row[f"d_{p}"] - row[f"native_d_{p}"], 4)
            rows.append(row)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    keys = list(rows[0])[2:]
    print(f"{'':22s}" + "".join(f"{r['coreset']:>9s}{r['scores'][0]}" for r in rows))
    for k in keys:
        print(f"{k:22s}" + "".join(f"{r[k]:10.3f}" for r in rows))
    print("->", OUT, "| categories:", len(cats))


if __name__ == "__main__":
    main()
