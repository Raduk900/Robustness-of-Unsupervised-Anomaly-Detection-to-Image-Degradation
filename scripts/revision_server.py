"""Revision experiments that need a GPU (run on the server).

  small-sigma  (R1-C7)  saved seed-0 models of the four above-chance methods,
               Gaussian noise sigma = 0.01..0.04 at the model input, raw and
               clamped AUROC. Fills the gap below the lowest tested level 0.05
               so that the attenuation test of Section 4.3 needs no
               interpolation between 0 and 0.05.
  coreset      (R2-C6)  PatchCore refitted with other coreset ratios (default
               10%, the Anomalib default), seed 0, evaluated under all 35
               conditions at the model input and the eight noise conditions at
               native resolution, raw and clamped AUROC. The 1% models are the
               saved checkpoints already covered by results/raw_score_check.csv.

Both write CSVs with the columns of results/raw_score_check.csv (plus
coreset_ratio for coreset) under results/revision/ and resume where they
stopped. Examples:

  python scripts/revision_server.py small-sigma
  python scripts/revision_server.py coreset --ratios 0.10
  python scripts/revision_server.py coreset --ratios 0.10 --categories carpet --quick
"""
import argparse
import os
import time
import traceback

from anomalib.engine import Engine
from anomalib.models import Patchcore
from lightning.pytorch import seed_everything

from common import (ALL_CATEGORIES, CHECKPOINT_DIR, DEFAULT_DATA_ROOT,
                    DEFAULT_WORKERS, RESULTS_DIR, RUN_DIR, append_csv_row,
                    category_type, make_datamodule, make_engine,
                    read_completed_keys, resolve_category_root)
from perturbations import PERTURBATIONS, AddGaussianNoise, make_transform
from raw_score_check import (HEADER, METHODS_WITH_CKPT, ScoreRecorder,
                             evaluate, native_datamodule)
from registry import METHODS

OUT_DIR = os.path.join(RESULTS_DIR, "revision")
SMALL_SIGMAS = [0.01, 0.02, 0.03, 0.04]
NATIVE_PERTS = ("gaussian", "salt_pepper")


def fmt(v):
    return "" if v is None else f"{v:.6f}"


def result_row(r):
    return [fmt(r["image_AUROC_raw"]), fmt(r["pixel_AUROC_raw"]),
            fmt(r["image_AUROC_clamped"]), fmt(r["pixel_AUROC_clamped"]),
            f"{r['sat_normal']:.4f}", f"{r['sat_anomalous']:.4f}", "ok"]


def failed_row(e):
    traceback.print_exc()
    return ["", "", "", "", "", "", f"failed:{type(e).__name__}"]


# ---------------------------------------------------------------- small sigma
def small_sigma(args):
    output = args.output or os.path.join(OUT_DIR, "small_sigma.csv")
    keys = ["category", "method", "placement", "perturbation", "severity_index"]
    done = read_completed_keys(output, keys)
    for method in args.methods:
        spec = METHODS[method]
        for category in args.categories:
            root = resolve_category_root(args.data_root, category)
            ckpt = os.path.join(CHECKPOINT_DIR, f"{category}__{method}.ckpt")
            if root is None or not os.path.exists(ckpt):
                print(f"skip {category}/{method}: data or checkpoint missing")
                continue
            todo = [(i, s) for i, s in enumerate(SMALL_SIGMAS)
                    if (category, method, "input", "gaussian_small", str(i)) not in done]
            if not todo:
                continue
            print(f"\n=== {category} / {method} ===")
            t0 = time.time()
            model = spec.build()
            recorder = ScoreRecorder()
            engine = Engine(accelerator="auto", devices=1, default_root_dir=RUN_DIR,
                            callbacks=[recorder], logger=False)
            loaded = False
            for idx, sigma in todo:
                dm = make_datamodule(category, root, spec.train_batch_size,
                                     spec.eval_batch_size, num_workers=args.workers,
                                     test_aug=AddGaussianNoise(sigma))
                try:
                    if not loaded:
                        model.post_processor.enable_normalization = False
                        r = evaluate(engine, model, dm, recorder, ckpt_path=ckpt)
                        loaded = True
                    else:
                        r = evaluate(engine, model, dm, recorder)
                    row = result_row(r)
                    print(f"  sigma={sigma:<5} raw={r['image_AUROC_raw']:.3f} "
                          f"clamped={r['image_AUROC_clamped']:.3f}")
                except Exception as e:
                    row = failed_row(e)
                append_csv_row(output, HEADER,
                               [category, category_type(category), method, 0,
                                "input", "gaussian_small", "noise", idx, sigma, *row])
            print(f"  ({time.time() - t0:.0f}s)")
    print(f"\nDONE -> {output}")


# -------------------------------------------------------------------- coreset
def conditions():
    for pert, (family, sevs) in PERTURBATIONS.items():
        for idx, sev in enumerate(sevs):
            yield "input", pert, family, idx, sev
    for pert in NATIVE_PERTS:
        family, sevs = PERTURBATIONS[pert]
        for idx, sev in enumerate(sevs):
            if idx > 0:
                yield "native", pert, family, idx, sev


def coreset(args):
    output = args.output or os.path.join(OUT_DIR, "patchcore_coreset.csv")
    header = ["coreset_ratio"] + HEADER
    keys = ["coreset_ratio", "category", "placement", "perturbation", "severity_index"]
    done = read_completed_keys(output, keys)
    base = METHODS["PatchCore"]
    for ratio in args.ratios:
        rtag = f"{ratio:g}"
        for category in args.categories:
            root = resolve_category_root(args.data_root, category)
            if root is None:
                print(f"skip {category}: data missing")
                continue
            conds = [c for c in conditions()
                     if (rtag, category, c[0], c[1], str(c[3])) not in done]
            if not conds:
                continue
            print(f"\n=== PatchCore coreset {rtag} / {category} ===")
            t0 = time.time()
            try:
                seed_everything(0, workers=True)
                model = Patchcore(coreset_sampling_ratio=ratio, visualizer=False)
                dm = make_datamodule(category, root, base.train_batch_size,
                                     base.eval_batch_size, num_workers=args.workers)
                make_engine(base.max_epochs, quick=args.quick).fit(model=model, datamodule=dm)
            except Exception as e:
                row = failed_row(e)
                append_csv_row(output, header, [rtag, category, category_type(category),
                                                "PatchCore", 0, "input", "TRAIN", "", -1, -1, *row])
                continue
            print(f"  fitted in {time.time() - t0:.0f}s")
            model.post_processor.enable_normalization = False
            recorder = ScoreRecorder()
            engine = Engine(accelerator="auto", devices=1, default_root_dir=RUN_DIR,
                            callbacks=[recorder], logger=False,
                            **({"limit_test_batches": args.quick} if args.quick else {}))
            for placement, pert, family, idx, sev in conds:
                tr = make_transform(pert, sev)
                if placement == "input":
                    dm = make_datamodule(category, root, base.train_batch_size,
                                         base.eval_batch_size, num_workers=args.workers,
                                         test_aug=tr)
                else:
                    dm = native_datamodule(category, root, base.train_batch_size,
                                           base.eval_batch_size, args.workers, tr)
                try:
                    r = evaluate(engine, model, dm, recorder)
                    row = result_row(r)
                    print(f"  {placement:<6} {pert:<12} sev={sev:<5} "
                          f"raw={r['image_AUROC_raw']:.3f} clamped={r['image_AUROC_clamped']:.3f}")
                except Exception as e:
                    row = failed_row(e)
                append_csv_row(output, header, [rtag, category, category_type(category),
                                                "PatchCore", 0, placement, pert, family,
                                                idx, sev, *row])
            print(f"  ({time.time() - t0:.0f}s)")
    print(f"\nDONE -> {output}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("small-sigma", "coreset"):
        s = sub.add_parser(name)
        s.add_argument("--categories", nargs="+", default=ALL_CATEGORIES, choices=ALL_CATEGORIES)
        s.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
        s.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
        s.add_argument("--output", default=None)
    sub.choices["small-sigma"].add_argument("--methods", nargs="+", default=METHODS_WITH_CKPT,
                                            choices=METHODS_WITH_CKPT)
    sub.choices["coreset"].add_argument("--ratios", nargs="+", type=float, default=[0.10])
    sub.choices["coreset"].add_argument("--quick", type=int, nargs="?", const=2, default=0,
                                        help="rehearsal: cap stages at N batches; numbers meaningless")
    args = p.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    small_sigma(args) if args.cmd == "small-sigma" else coreset(args)


if __name__ == "__main__":
    main()
