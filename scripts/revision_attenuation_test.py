"""Revision (R1-C7): the attenuation test of Section 4.3 on the seed-0 models,
same models and full test set for both placements, raw scores.

Native-resolution degradation under Gaussian noise of sigma is predicted from
the model-input dose-response curve of the same category and method at
sigma_eff = sigma * kappa * n / N. The input curve uses the levels 0, 0.05,
0.10, 0.20, 0.30 (results/raw_score_check.csv) and, when present, the extra
levels 0.01-0.04 of results/revision/small_sigma.csv, so the prediction is
compared with and without the denser grid.
"""
import csv
import os
from collections import defaultdict

import numpy as np
import torch
from torchvision.transforms import v2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw_score_check.csv")
SMALL = os.path.join(ROOT, "results", "revision", "small_sigma.csv")
OUT = os.path.join(ROOT, "results", "revision", "attenuation_test_seed0.csv")
NATIVE = dict(carpet=1024, grid=1024, leather=1024, tile=840, wood=1024,
              bottle=900, cable=1024, capsule=1000, hazelnut=1024, metal_nut=700,
              pill=800, screw=1024, toothbrush=1024, transistor=1024, zipper=1024)
METRIC = "image_AUROC_raw"


def measured_kappa(N, n=256, reps=4):
    g = torch.Generator().manual_seed(0)
    rs = v2.Resize(n, interpolation=v2.InterpolationMode.BILINEAR, antialias=True)
    return float(np.mean([rs(torch.randn(3, N, N, generator=g)).std().item() / (n / N)
                          for _ in range(reps)]))


def main():
    kappa = {N: measured_kappa(N) for N in sorted(set(NATIVE.values()))}
    curve = defaultdict(dict)    # (cat, method) -> {sigma: AUROC}
    native = defaultdict(dict)   # (cat, method) -> {sigma: AUROC}
    for r in csv.DictReader(open(RAW)):
        if r["perturbation"] != "gaussian" or r["status"] != "ok":
            continue
        k = (r["category"], r["method"]); s = float(r["severity_value"])
        (curve if r["placement"] == "input" else native)[k][s] = float(r[METRIC])
    dense = defaultdict(dict)
    if os.path.exists(SMALL):
        for r in csv.DictReader(open(SMALL)):
            if r["status"] == "ok":
                dense[(r["category"], r["method"])][float(r["severity_value"])] = float(r[METRIC])
    print("kappa:", {k: round(v, 3) for k, v in kappa.items()},
          "| dense grid:", "yes" if dense else "not yet")

    rows = []
    for grid in ("coarse", "dense") if dense else ("coarse",):
        obs, p_att, p_none, gap = [], [], [], []
        for (c, m), cur in curve.items():
            pts = dict(cur)
            if grid == "dense":
                pts.update(dense.get((c, m), {}))
            xs = np.array(sorted(pts)); ys = np.array([pts[x] for x in xs]) - pts[0.0]
            N = NATIVE[c]
            for s, a in native[(c, m)].items():
                if s == 0:
                    continue
                s_eff = s * kappa[N] * 256 / N
                obs.append(a - cur[0.0])
                p_att.append(np.interp(s_eff, xs, ys))
                p_none.append(np.interp(s, xs, ys))
                j = np.searchsorted(xs, s_eff)
                gap.append((xs[min(j, len(xs) - 1)] - xs[max(j - 1, 0)],
                            s_eff < xs[xs > 0].min()))
        below = np.array([g[1] for g in gap]); gap = np.array([g[0] for g in gap])
        obs, p_att, p_none = map(np.array, (obs, p_att, p_none))
        r = dict(grid=grid, n=len(obs),
                 mae_attenuation=round(np.abs(obs - p_att).mean(), 4),
                 r_attenuation=round(np.corrcoef(obs, p_att)[0, 1], 3),
                 mae_none=round(np.abs(obs - p_none).mean(), 4),
                 r_none=round(np.corrcoef(obs, p_none)[0, 1], 3),
                 below_first_level=int(below.sum()),
                 max_interp_interval=round(gap.max(), 3))
        rows.append(r); print(r)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("->", OUT)


if __name__ == "__main__":
    main()
