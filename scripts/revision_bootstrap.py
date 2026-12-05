"""Revision (R2-C8): two-level bootstrap over categories and test images for
the seed-0 raw scores in results/image_scores.csv.

Level 1 resamples categories with replacement (textures among textures and
objects among objects for the type comparison, all 15 otherwise); level 2
resamples the normal and the defective test images of each drawn category
with replacement, with the same images for every condition (paired). The
point estimates reproduce the raw-score values of Section 4.8.
"""
import csv
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "results", "image_scores.csv")
OUT = os.path.join(ROOT, "results", "revision", "bootstrap_two_level.csv")
B = 2000
SEED = 0
METHODS = ["PaDiM", "PatchCore", "ReverseDistillation", "EfficientAD"]
TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
PERTS = ["brightness", "contrast", "saturation", "gaussian", "salt_pepper",
         "rotation", "translation"]


def auroc_rows(S, y):
    """AUROC of every row of S against labels y (ties get average ranks)."""
    n1 = y.sum(); n0 = len(y) - n1
    order = S.argsort(axis=1, kind="stable")
    ranks = np.empty_like(S, dtype=float)
    rows = np.arange(S.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, S.shape[1] + 1)
    # average ranks over ties
    Ss = np.take_along_axis(S, order, axis=1)
    for r in range(S.shape[0]):
        s = Ss[r]
        if np.unique(s).size < s.size:
            _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
            csum = np.cumsum(cnt); start = csum - cnt + 1
            avg = (start + csum) / 2.0
            ranks[r, order[r]] = avg[inv]
    return (ranks[:, y == 1].sum(axis=1) - n1 * (n1 + 1) / 2) / (n0 * n1)


def load():
    data = defaultdict(dict)      # (cat) -> {(method, placement, pert, sev): scores}
    labels = {}
    tmp = defaultdict(list)
    with open(SRC) as f:
        for r in csv.DictReader(f):
            k = (r["category"], r["method"], r["placement"], r["perturbation"],
                 int(r["severity_index"]))
            tmp[k].append((int(r["image_index"]), int(r["label"]), float(r["raw_score"])))
    for k, v in tmp.items():
        v.sort()
        cat = k[0]
        y = np.array([x[1] for x in v]); s = np.array([x[2] for x in v])
        if cat in labels:
            assert np.array_equal(labels[cat], y), k
        else:
            labels[cat] = y
        data[cat][k[1:]] = s
    return data, labels


def main():
    data, labels = load()
    cats = sorted(data)
    keys = sorted(next(iter(data.values())).keys())
    rng = np.random.default_rng(SEED)

    # per category: AUROC replicates [B+1, n_keys]; row 0 = full data
    rep = {}
    for c in cats:
        S = np.stack([data[c][k] for k in keys])
        y = labels[c]
        i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
        out = np.empty((B + 1, len(keys)))
        out[0] = auroc_rows(S, y)
        for b in range(1, B + 1):
            idx = np.concatenate([rng.choice(i0, i0.size), rng.choice(i1, i1.size)])
            out[b] = auroc_rows(S[:, idx], y[idx])
        rep[c] = out
        print("  bootstrapped", c)
    kix = {k: i for i, k in enumerate(keys)}

    def stats(A, cat_list):
        """A: dict cat -> vector of AUROC (len keys). Returns derived stats."""
        def a(m, pl, p, s):
            return np.mean([A[c][kix[(m, pl, p, s)]] for c in cat_list])
        res = {}
        for m in METHODS:
            res[f"R_{m}"] = np.mean([a(m, "input", p, s) - a(m, "input", p, 0)
                                     for p in PERTS for s in range(1, 5)])
        for p in ("gaussian", "salt_pepper"):
            d_in = np.mean([a(m, "input", p, 4) - a(m, "input", p, 0) for m in METHODS])
            d_nat = np.mean([a(m, "native", p, 4) - a(m, "input", p, 0) for m in METHODS])
            res[f"placement_{p}"] = d_in - d_nat
        return res

    def type_diff(A, tex, obj):
        def d(cl):
            return np.mean([A[c][kix[(m, "input", "translation", 4)]]
                            - A[c][kix[(m, "input", "translation", 0)]]
                            for c in cl for m in METHODS])
        return d(obj) - d(tex)

    tex = [c for c in cats if c in TEXTURES]; obj = [c for c in cats if c not in TEXTURES]
    full = {c: rep[c][0] for c in cats}
    point = stats(full, cats); point["transl_object_minus_texture"] = type_diff(full, tex, obj)
    for i, a_ in enumerate(METHODS):
        for b_ in METHODS[i + 1:]:
            point[f"R_{a_}-{b_}"] = point[f"R_{a_}"] - point[f"R_{b_}"]

    boot = defaultdict(lambda: defaultdict(list))   # mode -> stat -> values
    for b in range(1, B + 1):
        for mode in ("category", "category+image"):
            pick = lambda pool: [pool[j] for j in rng.integers(0, len(pool), len(pool))]
            def A_of(cl):
                if mode == "category":
                    return {c: rep[c][0] for c in set(cl)}
                return {c: rep[c][rng.integers(1, B + 1)] for c in set(cl)}
            cl = pick(cats)
            # duplicated categories: same replicate within a draw is a mild
            # simplification; distinct replicates per duplicate below
            if mode == "category+image":
                A = {}; cl2 = []
                for j, c in enumerate(cl):
                    key = f"{c}#{j}"; A[key] = rep[c][rng.integers(1, B + 1)]; cl2.append(key)
            else:
                A = {f"{c}#{j}": rep[c][0] for j, c in enumerate(cl)}; cl2 = list(A)
            s = stats(A, cl2)
            for i, a_ in enumerate(METHODS):
                for b_ in METHODS[i + 1:]:
                    s[f"R_{a_}-{b_}"] = s[f"R_{a_}"] - s[f"R_{b_}"]
            t, o = pick(tex), pick(obj)
            if mode == "category+image":
                At = {f"{c}#t{j}": rep[c][rng.integers(1, B + 1)] for j, c in enumerate(t)}
                Ao = {f"{c}#o{j}": rep[c][rng.integers(1, B + 1)] for j, c in enumerate(o)}
            else:
                At = {f"{c}#t{j}": rep[c][0] for j, c in enumerate(t)}
                Ao = {f"{c}#o{j}": rep[c][0] for j, c in enumerate(o)}
            s["transl_object_minus_texture"] = type_diff({**At, **Ao}, list(At), list(Ao))
            for k, v in s.items():
                boot[mode][k].append(v)

    rows = []
    print(f"\n{'statistic':34s} {'point':>8s}   {'95% CI category':>20s}   {'95% CI category+image':>22s}")
    for k in point:
        r = dict(statistic=k, point=round(point[k], 4))
        txt = f"{k:34s} {point[k]:8.3f}"
        for mode in ("category", "category+image"):
            lo, hi = np.percentile(boot[mode][k], [2.5, 97.5])
            r[f"lo_{mode}"] = round(lo, 4); r[f"hi_{mode}"] = round(hi, 4)
            txt += f"   [{lo:7.3f}, {hi:7.3f}]"
        rows.append(r); print(txt)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("->", OUT)


if __name__ == "__main__":
    main()
