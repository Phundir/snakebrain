import time

import torch

from snakebrain.train.throttle import GpuThrottle


def test_throttle_inactive_on_cpu_or_full_duty() -> None:
    assert not GpuThrottle(0.5, torch.device("cpu")).active
    assert not GpuThrottle(1.0, torch.device("cuda")).active
    t = GpuThrottle(0.5, torch.device("cpu"))
    start = time.perf_counter()
    for _ in range(100):
        t.tick()
    assert time.perf_counter() - start < 0.05


def test_throttle_sleeps_in_proportion() -> None:
    if not torch.cuda.is_available():
        return
    t = GpuThrottle(0.5, torch.device("cuda"))
    assert t._proc is None  # pas de cible : pas de lecture nvidia-smi
    t.reset()
    time.sleep(0.02)
    start = time.perf_counter()
    t.tick()
    assert time.perf_counter() - start >= 0.018


def test_throttle_follows_target_util() -> None:
    t = GpuThrottle(0.8, torch.device("cpu"), target_util=75)
    assert not t.active and t._proc is None  # CPU : rien à brider
