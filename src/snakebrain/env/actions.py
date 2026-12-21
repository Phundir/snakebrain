"""Directions absolues, actions relatives et conversions entre les deux.

Repère : origine (0,0) en haut à gauche, x vers la droite, y vers le bas.
Les directions sont numérotées dans le sens horaire, ce qui fait de
« tourner à droite » un +1 modulo 4 et de « tourner à gauche » un −1.
"""

from enum import IntEnum


class Direction(IntEnum):
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3

    @property
    def delta(self) -> tuple[int, int]:
        return DELTAS[self]

    @property
    def label(self) -> str:
        return self.name.lower()

    @classmethod
    def parse(cls, value: "str | int | Direction") -> "Direction":
        if isinstance(value, str):
            try:
                return cls[value.upper()]
            except KeyError:
                raise ValueError(f"direction inconnue : {value!r}") from None
        return cls(value)


class Action(IntEnum):
    LEFT = 0
    STRAIGHT = 1
    RIGHT = 2

    @property
    def label(self) -> str:
        return self.name.lower()

    @classmethod
    def parse(cls, value: "str | int | Action") -> "Action":
        if isinstance(value, str):
            try:
                return cls[value.upper()]
            except KeyError:
                raise ValueError(f"action inconnue : {value!r}") from None
        return cls(value)


DELTAS: dict[Direction, tuple[int, int]] = {
    Direction.UP: (0, -1),
    Direction.RIGHT: (1, 0),
    Direction.DOWN: (0, 1),
    Direction.LEFT: (-1, 0),
}

ACTION_LABELS: tuple[str, ...] = tuple(a.label for a in Action)
DIRECTION_LABELS: tuple[str, ...] = tuple(d.label for d in Direction)


def turn(direction: Direction | int, action: Action | int) -> Direction:
    """Direction absolue obtenue en appliquant une action relative."""
    return Direction((int(direction) + int(action) - 1) % 4)


def relative_from_absolute(direction: Direction | int, target: Direction | int) -> Action | None:
    """Action relative qui mène à `target`, ou None si c'est un demi-tour."""
    diff = (int(target) - int(direction)) % 4
    if diff == 2:
        return None
    return Action((diff + 1) % 4)


def direction_from_segments(head: tuple[int, int], neck: tuple[int, int]) -> Direction:
    """Direction courante déduite des deux premiers segments (tête, cou)."""
    delta = (head[0] - neck[0], head[1] - neck[1])
    for d, dd in DELTAS.items():
        if dd == delta:
            return d
    raise ValueError(f"segments non adjacents : {head} -> {neck}")
