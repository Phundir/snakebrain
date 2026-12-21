"""API publique du modèle : `SnakeBrain.load(...)`, `describe`, `init`, `act`, `close`.

L'appelant donne l'état du jeu en coordonnées absolues ; l'encodage est interne.
Une `Session` est sans état entre deux `act` (l'âge du corps vient de l'ordre des segments).
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from snakebrain.env.actions import Action, Direction, turn
from snakebrain.env.reference import SnakeGame, state_from_mapping
from snakebrain.errors import SnakeBrainError
from snakebrain.model.encoder import board_from_states
from snakebrain.model.snk_format import Encoder, read_snk

ACTION_LABELS = ("left", "straight", "right")
NO_STARVE = 10**9  # l'appelant ne gère pas la faim : le modèle voit toujours « pas faim »


class Session:
    def __init__(self, brain: "SnakeBrain", width: int, height: int) -> None:
        self.brain = brain
        self.width = width
        self.height = height
        self.closed = False

    def _game(self, state: Mapping[str, Any]) -> tuple[SnakeGame, list[tuple[int, int]]]:
        if not isinstance(state, Mapping) or "snake" not in state:
            raise SnakeBrainError("bad_request", "état sans champ `snake`")
        try:
            snake = [tuple(int(v) for v in c) for c in state["snake"]]
            if any(len(c) != 2 for c in snake):
                raise ValueError("chaque segment doit être [x, y]")
            if len(snake) < 2 and state.get("direction") is None:
                raise ValueError("direction obligatoire pour un serpent d'un seul segment")
            raw_food = state.get("food") or []
            foods = [tuple(int(v) for v in f) for f in raw_food]
            if any(len(f) != 2 for f in foods):
                raise ValueError("chaque nourriture doit être [x, y]")
            occ = set(snake)
            for fx, fy in foods:
                if not (0 <= fx < self.width and 0 <= fy < self.height):
                    raise ValueError(f"nourriture hors grille : [{fx}, {fy}]")
                if (fx, fy) in occ:
                    raise ValueError(f"nourriture sur le serpent : [{fx}, {fy}]")
            primary_food: list[tuple[int, int]] = []
            if foods:
                hx, hy = snake[0]
                nearest = min(foods, key=lambda f: abs(f[0] - hx) + abs(f[1] - hy))
                primary_food = [nearest]
            game = state_from_mapping(
                self.width, self.height, {**state, "snake": snake, "food": primary_food}
            )
        except SnakeBrainError:
            raise
        except (ValueError, TypeError, KeyError) as e:
            raise SnakeBrainError("invalid_state", str(e)) from e
        limit = state.get("starve_limit")
        game.starve_limit = int(limit) if limit else NO_STARVE
        return game, foods

    def act(
        self, state: Mapping[str, Any], greedy: bool = True, temperature: float = 0.0
    ) -> dict[str, Any]:
        return self.act_batch([state], greedy=greedy, temperature=temperature)[0]

    @torch.inference_mode()
    def act_batch(
        self,
        states: Sequence[Mapping[str, Any]],
        greedy: bool = True,
        temperature: float = 0.0,
    ) -> list[dict[str, Any]]:
        if self.closed:
            raise SnakeBrainError("unknown_session", "session fermée")
        parsed = [self._game(s) for s in states]
        if not parsed:
            return []
        games = [g for g, _ in parsed]
        all_foods = [fs for _, fs in parsed]
        b = self.brain
        board = board_from_states(
            [(g.width, g.height) for g in games],
            [list(g.snake) for g in games],
            [g.food for g in games],
            [g.direction for g in games],
            [g.steps_since_food for g in games],
            [g.starve_limit for g in games],
            b.device,
            all_foods=all_foods,
        )
        obs, sc = b.encoder.encode(board)
        logits, values = b.net(obs, sc)
        lf = logits.float()
        probs = torch.softmax(lf, dim=1)
        if temperature > 0.0:
            acts = torch.multinomial(torch.softmax(lf / temperature, dim=1), 1).squeeze(1)
        elif greedy:
            acts = probs.argmax(1)
        else:
            acts = torch.multinomial(probs, 1).squeeze(1)
        out = []
        for g, p, v, a in zip(games, probs.tolist(), values.tolist(), acts.tolist(), strict=True):
            absolute: Direction = turn(g.direction, Action(a))
            out.append(
                {
                    "action": ACTION_LABELS[a],
                    "absolute": absolute.label,
                    "probs": dict(zip(ACTION_LABELS, (round(x, 6) for x in p), strict=True)),
                    "value": round(float(v), 6),
                }
            )
        return out

    def close(self) -> None:
        self.closed = True


class SnakeBrain:
    def __init__(
        self,
        manifest: dict[str, Any],
        net: torch.nn.Module,
        encoder: Encoder,
        device: str,
    ) -> None:
        self.manifest = manifest
        self.net = net
        self.encoder: Encoder = encoder
        self.device = torch.device(device)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "SnakeBrain":
        dev = device
        if dev.startswith("cuda") and not torch.cuda.is_available():
            dev = "cpu"
        snk = read_snk(path)
        net, encoder = snk.build(dev)
        net.eval()
        return cls(snk.manifest, net, encoder, dev)

    def describe(self) -> dict[str, Any]:
        return self.manifest

    def init(self, width: int, height: int, **options: object) -> Session:
        schema = self.manifest["init_schema"]
        for key, value in (("width", width), ("height", height)):
            lo, hi = schema[key]["min"], schema[key]["max"]
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < lo
                or (hi is not None and value > hi)
            ):
                hi_s = "∞" if hi is None else str(hi)
                raise SnakeBrainError("grid_out_of_range", f"{key}={value} hors de [{lo}, {hi_s}]")
        for key, value in options.items():
            spec = schema.get(key)
            if spec is None or value not in spec.get("supported", [spec.get("default")]):
                raise SnakeBrainError("unsupported_option", f"option non supportée : {key}={value}")
        return Session(self, width, height)
