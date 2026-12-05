"""Revision (R2-C3, R3-C6): noise attenuation by the resize for several
resampling kernels, scale factors and spatially correlated noise.

kappa is defined as in Eq. (4): sigma_eff = kappa * sigma * n / N, so the
attenuation factor is N / (kappa * n).
"""
import csv
import os

import torch
import torch.nn.functional as Fnn
from torchvision.transforms import v2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results", "revision")
N_OUT = 256
NATIVE_SIZES = [512, 700, 768, 1024, 1536, 2048]
REPEATS = 4
SEED = 0

I = v2.InterpolationMode
KERNELS = {
    "bilinear_antialias (Anomalib)": (I.BILINEAR, True),
    "bilinear_no_antialias": (I.BILINEAR, False),
    "bicubic_antialias": (I.BICUBIC, True),
    "bicubic_no_antialias": (I.BICUBIC, False),
    "nearest": (I.NEAREST, False),
}


def area_resize(x):
    return Fnn.adaptive_avg_pool2d(x[None], N_OUT)[0]


def make(kernel):
    if kernel == "area (box)":
        return area_resize
    mode, aa = KERNELS[kernel]
    return v2.Resize(N_OUT, interpolation=mode, antialias=aa)


def kappa(native, resize, gen, noise_fn):
    vals = []
    for _ in range(REPEATS):
        noise = noise_fn(native, gen)
        sigma = noise.std().item()
        out = resize(noise)
        vals.append(out.std().item() / (sigma * N_OUT / native))
    return sum(vals) / len(vals)


def white(native, gen):
    return torch.randn(3, native, native, generator=gen)


def bayer_demosaic(native, gen):
    """Independent noise on a Bayer RGGB mosaic, then bilinear demosaicing:
    each missing colour value is the mean of its nearest same-colour sites."""
    raw = torch.randn(1, 1, native, native, generator=gen)
    masks = torch.zeros(3, native, native)
    masks[0, 0::2, 0::2] = 1                       # R
    masks[1, 0::2, 1::2] = 1; masks[1, 1::2, 0::2] = 1   # G
    masks[2, 1::2, 1::2] = 1                       # B
    k_rb = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32) / 4
    k_g = torch.tensor([[0, 1, 0], [1, 4, 1], [0, 1, 0]], dtype=torch.float32) / 4
    out = []
    for c, k in zip(range(3), (k_rb, k_g, k_rb)):
        sparse = raw[0, 0] * masks[c]
        out.append(Fnn.conv2d(sparse[None, None], k[None, None], padding=1)[0, 0])
    return torch.stack(out)[:, 4:-4, 4:-4]           # drop the border


def gaussian_correlated(length):
    def fn(native, gen):
        x = torch.randn(3, 1, native + 16, native + 16, generator=gen)
        r = 8
        t = torch.arange(-r, r + 1, dtype=torch.float32)
        g = torch.exp(-t ** 2 / (2 * length ** 2)); g = g / g.sum()
        x = Fnn.conv2d(x, g.view(1, 1, 1, -1))
        x = Fnn.conv2d(x, g.view(1, 1, -1, 1))
        return x[:, 0, :native, :native]
    return fn


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    gen = torch.Generator().manual_seed(SEED)
    rows = []
    kernels = list(KERNELS) + ["area (box)"]
    print("A. independent noise, kappa (attenuation)")
    for k in kernels:
        resize = make(k)
        line = []
        for N in NATIVE_SIZES:
            kap = kappa(N, resize, gen, white)
            rows.append(dict(noise="independent", kernel=k, native=N,
                             kappa=round(kap, 4), attenuation=round(N / (kap * N_OUT), 3)))
            line.append(f"{N}:{kap:.3f}({N / (kap * N_OUT):.2f}x)")
        print(f"  {k:32s} " + "  ".join(line))

    print("B. correlated noise, Anomalib kernel, kappa (attenuation)")
    resize = make("bilinear_antialias (Anomalib)")
    for name, fn in [("bayer_bilinear_demosaic", bayer_demosaic),
                     ("gaussian_corr_l0.5", gaussian_correlated(0.5)),
                     ("gaussian_corr_l1", gaussian_correlated(1.0)),
                     ("gaussian_corr_l2", gaussian_correlated(2.0))]:
        line = []
        for N in NATIVE_SIZES:
            kap = kappa(N, resize, gen, fn)
            rows.append(dict(noise=name, kernel="bilinear_antialias (Anomalib)",
                             native=N, kappa=round(kap, 4),
                             attenuation=round(N / (kap * N_OUT), 3)))
            line.append(f"{N}:{kap:.3f}({N / (kap * N_OUT):.2f}x)")
        print(f"  {name:32s} " + "  ".join(line))

    path = os.path.join(OUT_DIR, "kappa_kernels.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("->", path)


if __name__ == "__main__":
    main()
