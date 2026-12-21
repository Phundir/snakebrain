"""Curriculum de tailles : la plage s'élargit quand le taux de remplissage moyen
des dernières parties dépasse le seuil."""

from collections import deque
from collections.abc import Iterable

from snakebrain.train.config import CurriculumConfig


class Curriculum:
    def __init__(self, cfg: CurriculumConfig, current: tuple[int, int] | None = None) -> None:
        self.cfg = cfg
        self.lo, self.hi = current if current is not None else cfg.start
        self.recent: deque[float] = deque(maxlen=cfg.window)

    @property
    def range(self) -> tuple[int, int]:
        return (self.lo, self.hi)

    @property
    def finished(self) -> bool:
        return (self.lo, self.hi) == tuple(self.cfg.end)

    def mean_fill(self) -> float:
        return sum(self.recent) / len(self.recent) if self.recent else 0.0

    def record(self, fills: Iterable[float]) -> bool:
        """Ajoute des taux de remplissage ; retourne True si la plage a été élargie."""
        self.recent.extend(fills)
        if self.finished or len(self.recent) < self.recent.maxlen:  # type: ignore[operator]
            return False
        if self.mean_fill() < self.cfg.promote_when_fill_ratio:
            return False
        end_lo, end_hi = self.cfg.end
        step = self.cfg.step
        self.hi = min(self.hi + step, end_hi) if self.hi < end_hi else self.hi
        self.lo = max(self.lo - step, end_lo) if self.lo > end_lo else min(self.lo + step, end_lo)
        self.recent.clear()
        return True
