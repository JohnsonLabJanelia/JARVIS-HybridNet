"""
A region of every image of a dataset split, kept as 8-bit pixels in one
memory-mapped file.

Why: a training sample is a crop of a few hundred pixels (KeypointDetect, the
3D network) or a small copy of the whole picture (CenterDetect), but reading
it from the dataset means decoding the whole picture every time. For a
3208 x 2200 JPEG that is about 0.1 s of one core per image, which is more than
the network needs for it: the data loader, not the GPU, then sets the speed of
training. With a cache the pictures are decoded once, when the cache is built,
and a sample afterwards costs a read of its own few hundred kilobytes.

What is stored is exactly what the uncached path cuts from the picture before
any augmentation, so training on a cache sees the same pixels (for the copy
made smaller: the same to within rounding to 8 bits).

The cache is off unless a directory is named for it: DATASET.CACHE_DIR in the
project's config, or the environment variable JARVIS_CACHE_DIR (which wins).
One file per dataset, split, kind of region and size; a cache made for other
annotations, images or sizes has another name and is never read by mistake.
"""

import hashlib
import json
import os
from multiprocessing import get_context

import cv2
import numpy as np


def cache_dir_of(cfg):
    """The directory the caches are kept in; '' if caching is off."""
    env = os.environ.get("JARVIS_CACHE_DIR", "")
    if env:
        return env
    return cfg.DATASET.get("CACHE_DIR", "") or ""


def _read_rgb(path):
    img = cv2.imread(path)
    if img is None:
        raise RuntimeError(f"cannot read image {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _fill(job):
    """One image's region into the cache file. Runs in a worker process.

    job: (cache path, cache shape, index, image path, spec). Returns
    (index, x0, y0, width, height, picture width, picture height): where
    the region lies in the picture, and how large the picture is.
    """
    cache_path, shape, index, image_path, spec = job
    img = _read_rgb(image_path)
    h, w = img.shape[:2]
    kind = spec[0]
    if kind == "crop":
        # the crop KeypointDetect takes: 2 hw around the middle of the
        # annotation's box, kept inside the picture
        _, cx, cy, hw, _ = spec
        cx0 = min(max(hw, cx), w - hw)
        cy0 = min(max(hw, cy), h - hw)
        x0, x1, y0, y1 = cx0 - hw, cx0 + hw, cy0 - hw, cy0 + hw
        region = img[y0:y1, x0:x1]
    elif kind == "window":
        # every crop the 3D dataset can take of this picture: its crop's
        # middle is the box's middle moved by up to margin and then kept
        # inside the picture, so the crop lies within margin + hw of the
        # unmoved middle, and within the picture
        _, cx, cy, hw, margin = spec
        x0, x1 = max(0, cx - margin - hw), min(w, cx + margin + hw)
        y0, y1 = max(0, cy - margin - hw), min(h, cy + margin + hw)
        # a middle near an edge is pushed inwards by up to hw: the window
        # reaches as far as such a crop does
        x0, x1 = min(x0, max(0, w - 2 * hw)), max(x1, min(w, 2 * hw))
        y0, y1 = min(y0, max(0, h - 2 * hw)), max(y1, min(h, 2 * hw))
        region = img[y0:y1, x0:x1]
    elif kind == "resize":
        # the whole picture made size x size, as the CenterDetect pipeline's
        # first step makes it (imgaug's Resize, linear, on the picture as floats)
        import imgaug.augmenters as iaa

        _, size = spec
        small = iaa.Resize(size, interpolation="linear")(
            image=img.astype(np.float32) / 255.0
        )
        region = np.clip(np.rint(small * 255.0), 0, 255).astype(np.uint8)
        x0, y0 = 0, 0
    else:
        raise ValueError(f"unknown region kind {kind}")
    mm = np.memmap(cache_path, dtype=np.uint8, mode="r+", shape=tuple(shape))
    rh, rw = region.shape[:2]
    mm[index, :rh, :rw] = region
    mm.flush()
    del mm
    return index, x0, y0, rw, rh, w, h


class RegionCache:
    """
    :param directory: where the cache files are kept
    :param key: what the cache is of: a dict that names the dataset, the
                split, the kind of region and its size (and anything else a
                region depends on). Two caches with different keys are
                different files.
    :param n: number of images
    :param shape: (height, width) of the largest region; 3 channels
    """

    def __init__(self, directory, key, n, shape):
        tag = hashlib.sha1(
            json.dumps(key, sort_keys=True).encode()
        ).hexdigest()[:16]
        name = f"{key.get('kind', 'region')}_{key.get('set', '')}_{tag}"
        self.path = os.path.join(directory, name + ".u8")
        self.meta_path = os.path.join(directory, name + ".json")
        self.where_path = os.path.join(directory, name + ".where.npy")
        self.key = key
        self.shape = (int(n), int(shape[0]), int(shape[1]), 3)
        self._mm = None
        self._where = None

    # a cache is handed to the data loader's workers with the dataset: each
    # worker opens the file for itself
    def __getstate__(self):
        state = self.__dict__.copy()
        state["_mm"] = None
        return state

    def complete(self):
        if not (os.path.exists(self.meta_path) and os.path.exists(self.path)
                and os.path.exists(self.where_path)):
            return False
        try:
            with open(self.meta_path) as f:
                meta = json.load(f)
        except (OSError, ValueError):
            return False
        return (meta.get("key") == self.key
                and tuple(meta.get("shape", ())) == self.shape
                and os.path.getsize(self.path) == int(np.prod(self.shape)))

    def build(self, image_paths, specs, workers=8, report=None):
        """Decode every picture once and keep its region.

        image_paths, specs: one per image, in the cache's order.
        """
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + f".tmp{os.getpid()}"
        mm = np.memmap(tmp, dtype=np.uint8, mode="w+", shape=self.shape)
        del mm
        jobs = [(tmp, self.shape, i, p, s)
                for i, (p, s) in enumerate(zip(image_paths, specs))]
        where = np.zeros((self.shape[0], 6), dtype=np.int32)
        workers = max(1, int(workers))
        done = 0
        if workers == 1:
            results = map(_fill, jobs)
            pool = None
        else:
            pool = get_context("fork" if hasattr(os, "fork") else "spawn").Pool(workers)
            results = pool.imap_unordered(_fill, jobs, chunksize=8)
        try:
            for index, x0, y0, rw, rh, w, h in results:
                where[index] = (x0, y0, rw, rh, w, h)
                done += 1
                if report and done % 500 == 0:
                    report(done, len(jobs))
        finally:
            if pool is not None:
                pool.close()
                pool.join()
        np.save(self.where_path, where)
        os.replace(tmp, self.path)
        with open(self.meta_path, "w") as f:
            json.dump({"key": self.key, "shape": list(self.shape)}, f, indent=1)
        self._where = where

    def _open(self):
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype=np.uint8, mode="r",
                                 shape=self.shape)
        if self._where is None:
            self._where = np.load(self.where_path)
        return self._mm

    def where(self, index):
        """(x0, y0, width, height) of image index's region in its picture,
        then the picture's own width and height."""
        self._open()
        return self._where[index]

    def pixels(self, index):
        """The region as it is stored: uint8, (height, width, 3)."""
        mm = self._open()
        rw, rh = self._where[index][2:4]
        return mm[index, :rh, :rw]

    def image(self, index):
        """The region as the dataset's _load_image gives pixels: float32, 0 to 1."""
        return np.asarray(self.pixels(index), dtype=np.float32) / 255.0


def open_or_build(cfg, key, image_paths, specs, shape, workers=None, say=print):
    """The cache for key, built first if it is not there. None if caching is off."""
    directory = cache_dir_of(cfg)
    if not directory:
        return None
    cache = RegionCache(directory, key, len(image_paths), shape)
    # a cache of large crops is larger than the pictures themselves and is
    # read from disk at every sample: past a size it is no gain
    gigabytes = float(np.prod(cache.shape)) / 1e9
    limit = float(cfg.DATASET.get("CACHE_MAX_GB", 40.0))
    if gigabytes > limit and not cache.complete():
        say(f"[cache] not used for {key.get('kind')} ({key.get('set')}): it would be "
            f"{gigabytes:.0f} GB, over DATASET.CACHE_MAX_GB = {limit:g}")
        return None
    if not cache.complete():
        if workers is None:
            workers = max(cfg.DATALOADER_NUM_WORKERS, os.cpu_count() or 1)
            slots = os.environ.get("LSB_DJOB_NUMPROC", "")
            if slots.isdigit():
                workers = int(slots)
        say(f"[cache] building {cache.path}: {len(image_paths)} images, "
            f"{np.prod(cache.shape) / 1e9:.2f} GB, {workers} workers")
        cache.build(image_paths, specs, workers=workers,
                    report=lambda d, n: say(f"[cache]   {d} / {n}"))
        say(f"[cache] built {cache.path}")
    else:
        say(f"[cache] using {cache.path}")
    return cache
