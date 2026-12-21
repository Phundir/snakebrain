"""Bride la charge GPU.

Après chaque bloc de travail, on attend que le GPU ait fini puis on dort
`(1/duty − 1) ×` la durée du bloc : avec des blocs courts (quelques dizaines de ms),
le GPU ne calcule que pendant la fraction `duty` du temps.

Avec `target_util` (en %), `duty` s'ajuste en continu pour que l'utilisation *totale*
du GPU lue par nvidia-smi (entraînement + jeux, navigateur, bureau…) reste sous la cible.
"""

import shutil
import subprocess
import threading
import time

import torch

MIN_DUTY = 0.05
GAIN_UP = 0.0015  # récupération douce quand util <= target_util
GAIN_DOWN = 0.015  # repli 10x plus rapide quand util > target_util


class GpuThrottle:
    def __init__(
        self,
        duty: float,
        device: torch.device,
        target_util: float | None = None,
    ) -> None:
        self.duty = duty
        self.device = device
        self.target_util = target_util
        self._max_duty = min(1.0, target_util / 100.0) if target_util is not None else 1.0
        self.util: float | None = None  # dernière utilisation totale lue
        is_cuda = device.type == "cuda"
        self.active = is_cuda and (duty < 1.0 or target_util is not None)
        self._last = time.perf_counter()
        self._proc: subprocess.Popen[str] | None = None
        if self.active and target_util is not None and shutil.which("nvidia-smi"):
            self._start_monitor()

    def _start_monitor(self) -> None:
        index = self.device.index if self.device.index is not None else 0
        self._proc = subprocess.Popen(
            [
                "nvidia-smi",
                f"--id={index}",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
                "-lms",
                "250",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        threading.Thread(target=self._read_monitor, daemon=True).start()

    def _read_monitor(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        assert self.target_util is not None
        for line in self._proc.stdout:
            try:
                util = float(line.strip())
            except ValueError:
                continue
            self.util = util
            err = self.target_util - util
            gain = GAIN_DOWN if err < 0 else GAIN_UP
            duty = self.duty + gain * err
            self.duty = min(max(duty, MIN_DUTY), self._max_duty)

    def close(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            self._proc = None

    def reset(self) -> None:
        """Repart d'ici : le temps passé hors des blocs bridés (sauvegarde, log…) ne compte pas."""
        self._last = time.perf_counter()

    def tick(self) -> None:
        if not self.active:
            return
        torch.cuda.synchronize(self.device)
        busy = time.perf_counter() - self._last
        if self.duty < 1.0:
            time.sleep(busy * (1.0 / self.duty - 1.0))
        self._last = time.perf_counter()
