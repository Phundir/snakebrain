"""État partagé entre le trainer (thread d'entraînement) et les vues live.

Le trainer n'attend jamais : il écrit sous un verrou très court. Les poids sont
publiés en copie CPU après chaque update ; les vues les rechargent quand la
version change.
"""

import threading
import time
from collections import deque
from typing import Any

from torch import Tensor, nn


class LiveState:
    def __init__(self, run: str, manifest: dict[str, Any], total_steps: int, device: str) -> None:
        self.lock = threading.Lock()
        self.run = run
        self.manifest = manifest
        self.total_steps = total_steps
        self.device = device
        self.started = time.monotonic()
        self.elapsed_before = 0.0
        self.metrics: deque[dict[str, Any]] = deque(maxlen=600)
        self.evals: deque[dict[str, Any]] = deque(maxlen=50)
        self.events: deque[str] = deque(maxlen=6)
        self.curriculum: tuple[int, int] = (5, 5)
        self.best_eval: float | None = None
        self.best_by = "mean"
        self.validation: dict[str, Any] = {}
        self.size_weights: dict[int, float] = {}
        self.status = "démarrage"
        self.finished = False
        self.error: str | None = None
        self._weights: dict[str, Tensor] | None = None
        self.weights_version = 0

    def publish_weights(self, net: nn.Module) -> None:
        weights = {k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}
        with self.lock:
            self._weights = weights
            self.weights_version += 1

    def weights_since(self, version: int) -> tuple[int, dict[str, Tensor]] | None:
        with self.lock:
            if self._weights is None or self.weights_version == version:
                return None
            return self.weights_version, self._weights

    def add_metrics(self, m: dict[str, Any]) -> None:
        with self.lock:
            self.metrics.append(m)

    def add_eval(self, e: dict[str, Any]) -> None:
        with self.lock:
            self.evals.append(e)

    def log(self, msg: str) -> None:
        with self.lock:
            self.events.append(f"{time.strftime('%H:%M:%S')}  {msg}")

    def set_status(self, status: str) -> None:
        with self.lock:
            self.status = status

    def elapsed(self) -> float:
        return self.elapsed_before + (time.monotonic() - self.started)
