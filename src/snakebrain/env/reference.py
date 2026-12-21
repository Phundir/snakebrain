"""Snake mono-partie en Python pur : vérité terrain des règles.

Volontairement simple et lisible ; `vec_env.py` doit reproduire exactement ces
trajectoires (même graine + mêmes actions).

Règles (cf. cahier des charges) :
1. Grille width × height, origine (0,0) en haut à gauche.
2. Départ : longueur 3, tête au centre (width // 2, height // 2), direction tirée
   au hasard, corps derrière la tête ; une nourriture sur une case libre.
3. Actions relatives left / straight / right : pas de demi-tour possible.
4. Manger : longueur + 1 (la queue reste), nouvelle nourriture.
5. Mort en sortant de la grille (wall) ou en touchant le corps (self). Entrer dans
   la case que la queue libère au même pas est autorisé, sauf si on mange à ce pas.
6. Victoire quand le serpent remplit toute la grille.
7. Troncature (starve) après `starve_limit` pas sans manger.

Tirages aléatoires (voir `snakebrain.rng`) :
- direction initiale = mix(seed, TAG_DIRECTION) % 4
- k-ième nourriture  = k_tirage = mix(seed, TAG_FOOD, k) % nb_cases_libres, puis la
  case libre de ce rang dans l'ordre ligne par ligne (y puis x).
"""

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from snakebrain.env.actions import (
    Action,
    Direction,
    direction_from_segments,
    turn,
)
from snakebrain.rng import TAG_DIRECTION, TAG_FOOD, mix

Cell = tuple[int, int]

START_LENGTH = 3
MIN_SIZE = 5
DEFAULT_STARVE_FACTOR = 2


class DeathCause(StrEnum):
    NONE = "none"
    WALL = "wall"
    SELF = "self"
    STARVE = "starve"
    WIN = "win"


@dataclass(frozen=True, slots=True)
class StepResult:
    ate: bool
    done: bool
    truncated: bool
    death_cause: DeathCause
    score: int
    length: int


class SnakeGame:
    """Une partie de Snake."""

    def __init__(
        self,
        width: int,
        height: int,
        seed: int = 0,
        starve_limit: int | None = None,
    ) -> None:
        if width < MIN_SIZE or height < MIN_SIZE:
            raise ValueError(f"grille trop petite ({width}×{height}), minimum {MIN_SIZE}×{MIN_SIZE}")
        self.width = width
        self.height = height
        self.starve_limit = (
            starve_limit if starve_limit is not None else DEFAULT_STARVE_FACTOR * width * height
        )
        self.reset(seed)

    # ------------------------------------------------------------------ état

    def reset(self, seed: int) -> None:
        self.seed = seed
        self.direction = Direction(mix(seed, TAG_DIRECTION) % 4)
        hx, hy = self.width // 2, self.height // 2
        dx, dy = self.direction.delta
        self.snake: deque[Cell] = deque((hx - i * dx, hy - i * dy) for i in range(START_LENGTH))
        self.occupied: set[Cell] = set(self.snake)
        self.food_draws = 0
        self.steps = 0
        self.steps_since_food = 0
        self.done = False
        self.death_cause = DeathCause.NONE
        self.food: Cell | None = None
        self._place_food()

    @classmethod
    def from_state(
        cls,
        width: int,
        height: int,
        snake: Sequence[Sequence[int]],
        food: Sequence[int] | None,
        direction: Direction | str | None = None,
        *,
        steps_since_food: int = 0,
        seed: int = 0,
        starve_limit: int | None = None,
        validate: bool = True,
    ) -> "SnakeGame":
        """Construit une partie dans un état donné (tests, API).

        `validate=False` permet de fabriquer des états impossibles en jeu normal
        (ex. nourriture sur la queue) pour tester des cas limites des règles.
        """
        game = cls.__new__(cls)
        game.width = width
        game.height = height
        game.starve_limit = (
            starve_limit if starve_limit is not None else DEFAULT_STARVE_FACTOR * width * height
        )
        cells = [(int(c[0]), int(c[1])) for c in snake]
        food_cell = (int(food[0]), int(food[1])) if food is not None else None
        if direction is None:
            if len(cells) < 2:
                raise ValueError("direction requise si le serpent a moins de 2 segments")
            dir_value = direction_from_segments(cells[0], cells[1])
        else:
            dir_value = Direction.parse(direction)
        if validate:
            check_state(width, height, cells, food_cell, dir_value)
        game.seed = seed
        game.direction = dir_value
        game.snake = deque(cells)
        game.occupied = set(cells)
        game.food = food_cell
        game.food_draws = 0
        game.steps = 0
        game.steps_since_food = steps_since_food
        game.done = False
        game.death_cause = DeathCause.NONE
        return game

    @property
    def head(self) -> Cell:
        return self.snake[0]

    @property
    def length(self) -> int:
        return len(self.snake)

    @property
    def score(self) -> int:
        return self.length - START_LENGTH

    @property
    def area(self) -> int:
        return self.width * self.height

    def state(self) -> dict[str, Any]:
        """État au format de l'API du modèle (coordonnées absolues)."""
        return {
            "snake": [[x, y] for x, y in self.snake],
            "food": [] if self.food is None else [[self.food[0], self.food[1]]],
            "direction": self.direction.label,
            "steps_since_food": self.steps_since_food,
        }

    # ------------------------------------------------------------- dynamique

    def _place_food(self) -> None:
        free = [
            (x, y)
            for y in range(self.height)
            for x in range(self.width)
            if (x, y) not in self.occupied
        ]
        if not free:
            self.food = None
            return
        k = mix(self.seed, TAG_FOOD, self.food_draws) % len(free)
        self.food_draws += 1
        self.food = free[k]

    def step(self, action: Action | int | str) -> StepResult:
        if self.done:
            raise RuntimeError("partie terminée : appeler reset()")
        act = Action.parse(action)
        self.direction = turn(self.direction, act)
        dx, dy = self.direction.delta
        hx, hy = self.head
        nx, ny = hx + dx, hy + dy
        new_head = (nx, ny)
        self.steps += 1

        if not (0 <= nx < self.width and 0 <= ny < self.height):
            return self._finish(DeathCause.WALL, ate=False)

        eating = new_head == self.food
        tail = self.snake[-1]
        # Si on ne mange pas, la queue libère sa case au même pas.
        if new_head in self.occupied and (eating or new_head != tail):
            return self._finish(DeathCause.SELF, ate=False)

        if not eating:
            self.snake.pop()
            self.occupied.discard(tail)
        self.snake.appendleft(new_head)
        self.occupied.add(new_head)

        if eating:
            self.steps_since_food = 0
            if self.length == self.area:
                self.food = None
                return self._finish(DeathCause.WIN, ate=True)
            self._place_food()
            return self._result(ate=True)

        self.steps_since_food += 1
        if self.steps_since_food >= self.starve_limit:
            return self._finish(DeathCause.STARVE, ate=False, truncated=True)
        return self._result(ate=False)

    def _finish(self, cause: DeathCause, *, ate: bool, truncated: bool = False) -> StepResult:
        self.done = True
        self.death_cause = cause
        return self._result(ate=ate, truncated=truncated)

    def _result(self, *, ate: bool, truncated: bool = False) -> StepResult:
        return StepResult(
            ate=ate,
            done=self.done,
            truncated=truncated,
            death_cause=self.death_cause,
            score=self.score,
            length=self.length,
        )

    # ------------------------------------------------------------- affichage

    def render_text(self) -> str:
        grid = [["." for _ in range(self.width)] for _ in range(self.height)]
        if self.food is not None:
            grid[self.food[1]][self.food[0]] = "*"
        for i, (x, y) in enumerate(self.snake):
            if 0 <= x < self.width and 0 <= y < self.height:
                grid[y][x] = "@" if i == 0 else "o"
        return "\n".join("".join(row) for row in grid)


def check_state(
    width: int,
    height: int,
    snake: Sequence[Cell],
    food: Cell | None,
    direction: Direction | None = None,
) -> None:
    """Vérifie la cohérence d'un état ; lève ValueError avec la règle violée."""
    if not snake:
        raise ValueError("serpent vide")
    for x, y in snake:
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"segment hors grille : [{x}, {y}]")
    if len(set(snake)) != len(snake):
        raise ValueError("segments en double")
    for a, b in _pairs(snake):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            raise ValueError(f"segments non adjacents : {list(a)} -> {list(b)}")
    if food is not None:
        if not (0 <= food[0] < width and 0 <= food[1] < height):
            raise ValueError(f"nourriture hors grille : {list(food)}")
        if food in set(snake):
            raise ValueError(f"nourriture sur le serpent : {list(food)}")
    if direction is not None and len(snake) >= 2:
        expected = direction_from_segments(snake[0], snake[1])
        if expected != direction:
            raise ValueError(
                f"direction {direction.label} incohérente avec les segments ({expected.label})"
            )


def _pairs(cells: Sequence[Cell]) -> Iterable[tuple[Cell, Cell]]:
    return zip(cells, cells[1:], strict=False)


def state_from_mapping(width: int, height: int, state: Mapping[str, Any]) -> SnakeGame:
    """Construit une partie depuis un état JSON de l'API (validation stricte)."""
    food = state.get("food") or []
    return SnakeGame.from_state(
        width,
        height,
        state["snake"],
        food[0] if food else None,
        state.get("direction"),
        steps_since_food=int(state.get("steps_since_food", 0)),
    )
