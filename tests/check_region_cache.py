"""The image cache gives the pixels the uncached path gives.

    python tests/check_region_cache.py PROJECT CACHE_DIR [--samples 40]

PROJECT: a JARVIS project (its config names the dataset). For the validation
split (no augmentation) of CenterDetect, KeypointDetect and the 3D dataset,
and for the training split of KeypointDetect and the 3D dataset with the same
random numbers, a sample read with the cache is held against the same sample
read without. Exact for the crops; for CenterDetect's small copy of the
picture, to within the rounding to 8 bits the cache stores.
"""
import argparse
import os
import random
import sys

import imgaug
import numpy as np

from jarvis.config.project_manager import ProjectManager
from jarvis.dataset.dataset2D import Dataset2D
from jarvis.dataset.dataset3D import Dataset3D


def seeded(seed):
    random.seed(seed); np.random.seed(seed); imgaug.seed(seed)


def flat(sample):
    out = []
    for part in sample:
        if isinstance(part, (list, tuple)):
            out.extend(np.asarray(p, dtype=np.float64) for p in part)
        else:
            out.append(np.asarray(part, dtype=np.float64))
    return out


def compare(make, n, tolerance, label):
    os.environ.pop("JARVIS_CACHE_DIR", None)
    plain = make()
    os.environ["JARVIS_CACHE_DIR"] = CACHE
    cached = make()
    assert cached.cache is not None, "the cache was not opened"
    idx = np.random.RandomState(1).choice(len(plain), min(n, len(plain)), replace=False)
    worst = 0.0
    for i in idx:
        seeded(int(i)); a = flat(plain[int(i)])
        seeded(int(i)); b = flat(cached[int(i)])
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert x.shape == y.shape, (label, x.shape, y.shape)
            if x.size:
                worst = max(worst, float(np.abs(x - y).max()))
    ok = worst <= tolerance
    print(f"{'ok ' if ok else 'NOT ok'} {label}: {len(idx)} samples, the largest difference {worst:.3g} (allowed {tolerance:g})", flush=True)
    return ok


ap = argparse.ArgumentParser()
ap.add_argument("project"); ap.add_argument("cache_dir"); ap.add_argument("--samples", type=int, default=40)
ap.add_argument("--skip-3d", action="store_true")
a = ap.parse_args()
CACHE = a.cache_dir
project = ProjectManager()
if not project.load(a.project):
    sys.exit(f"no project {a.project}")
cfg = project.cfg
# a picture's value is (v / 255 - mean) / std: one 8-bit step is 1 / (255 * std), about 0.018
step = 1.0 / (255 * min(cfg.DATASET.STD))
results = [
    compare(lambda: Dataset2D(cfg, set="val", mode="CenterDetect"), a.samples, 0.51 * step, "CenterDetect, validation split"),
    compare(lambda: Dataset2D(cfg, set="val", mode="KeypointDetect"), a.samples, 0.0, "KeypointDetect, validation split"),
    compare(lambda: Dataset2D(cfg, set="train", mode="KeypointDetect"), a.samples, 0.0, "KeypointDetect, training split (augmented, the same random numbers)"),
]
if not a.skip_3d:
    results += [
        compare(lambda: Dataset3D(cfg, set="val"), max(2, a.samples // 10), 0.0, "3D dataset, validation split"),
        compare(lambda: Dataset3D(cfg, set="train"), max(2, a.samples // 10), 0.0, "3D dataset, training split (augmented, the same random numbers)"),
    ]
sys.exit(0 if all(results) else 1)
