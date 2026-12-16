"""
What the trainers share for speed on a GPU: mixed precision, the channels-last
memory layout, data-loader workers that are kept between epochs, and a line
per epoch that says how fast training went.

None of it changes what is learned. Each part is switched in the project's
config (TRAINING.MIXED_PRECISION, TRAINING.CHANNELS_LAST,
TRAINING.PERSISTENT_WORKERS) and is used only where it applies: mixed
precision and channels-last on CUDA alone.

For a measurement, the environment variable JARVIS_BENCH_STEPS=N ends every
epoch (and every validation pass) after N batches.
"""

import os
import time

import torch
from torch.utils.data import DataLoader


def _training(cfg):
    return cfg.get("TRAINING", None) if hasattr(cfg, "get") else None


def use_amp(cfg, device):
    t = _training(cfg)
    return bool(t is not None and t.MIXED_PRECISION and str(device).startswith("cuda"))


def use_channels_last(cfg, device):
    t = _training(cfg)
    return bool(t is not None and t.CHANNELS_LAST and str(device).startswith("cuda"))


def make_loader(dataset, cfg, batch_size, shuffle, drop_last):
    """The trainers' DataLoader. With workers, they are kept from one epoch to
    the next (starting them anew costs seconds an epoch, and they would open
    the image cache again each time)."""
    workers = int(cfg.DATALOADER_NUM_WORKERS)
    t = _training(cfg)
    keep = bool(workers > 0 and t is not None and t.PERSISTENT_WORKERS)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),  # pin_memory only benefits CUDA
        drop_last=drop_last,
        persistent_workers=keep,
    )


def bench_steps():
    """How many batches an epoch is cut to, for a measurement; 0: the whole epoch."""
    value = os.environ.get("JARVIS_BENCH_STEPS", "")
    return int(value) if value.isdigit() else 0


class SpeedMeter:
    """Times an epoch's batches: how long the loader was waited for, and how
    long the network took, so that a slow epoch says which of the two it was."""

    def __init__(self, device):
        self.cuda = str(device).startswith("cuda")
        self.reset()

    # an epoch's first batches are not like the rest: the loader's workers
    # start, CUDA and cuDNN choose their algorithms. Past this many batches
    # the line also gives the rate of the rest alone.
    WARM_UP = 10

    def reset(self):
        self.samples = 0
        self.wait = 0.0
        self.work = 0.0
        self.batches = []                 # (waited, worked, samples) a batch
        self.started = time.perf_counter()
        self._mark = self.started
        self._waited = 0.0

    def got_batch(self):
        now = time.perf_counter()
        self._waited = now - self._mark
        self.wait += self._waited
        self._mark = now

    def did_batch(self, n):
        if self.cuda:
            torch.cuda.synchronize()
        now = time.perf_counter()
        worked = now - self._mark
        self.work += worked
        self._mark = now
        self.samples += n
        self.batches.append((self._waited, worked, n))

    def steady(self):
        """Of the batches past the warm-up: samples a second, and the median
        milliseconds a batch waited for data and spent in the network. None
        when the epoch was too short to say."""
        rest = self.batches[self.WARM_UP:]
        if len(rest) < self.WARM_UP:
            return None
        seconds = sum(w + k for w, k, _ in rest)
        if seconds <= 0:
            return None
        middle = len(rest) // 2
        waited = sorted(w for w, _, _ in rest)[middle] * 1000.0
        worked = sorted(k for _, k, _ in rest)[middle] * 1000.0
        return sum(n for _, _, n in rest) / seconds, waited, worked

    def line(self, what, epoch):
        total = time.perf_counter() - self.started
        rate = self.samples / total if total > 0 else 0.0
        memory = ""
        if self.cuda:
            memory = f", {torch.cuda.max_memory_allocated() / 2**30:.1f} GB of GPU memory at the most"
        steady = ""
        rest = self.steady()
        if rest is not None:
            steady = (f"; past the first {self.WARM_UP} batches {rest[0]:.1f} a second, "
                      f"a batch waiting {rest[1]:.0f} ms for data and "
                      f"{rest[2]:.0f} ms in the network (medians)")
        return (f"[speed] {what} epoch {epoch}: {self.samples} samples in {total:.1f} s, "
                f"{rate:.1f} a second; waiting for data {self.wait:.1f} s, "
                f"the network {self.work:.1f} s{memory}{steady}")
