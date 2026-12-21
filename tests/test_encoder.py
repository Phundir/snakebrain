import random

import torch

from snakebrain.env.actions import Action, Direction
from snakebrain.env.reference import SnakeGame
from snakebrain.env.vec_env import VecSnakeEnv
from snakebrain.model.encoder import EgocentricEncoderV1, board_from_games

HEAD, BODY, FOOD, WALL = range(4)


def _encode(games: list[SnakeGame], max_size: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
    return EgocentricEncoderV1(max_size).encode(board_from_games(games))


def test_known_state() -> None:
    # tête (5,5) vers le haut, corps (5,6),(5,7), nourriture 2 cases devant
    g = SnakeGame.from_state(10, 10, [[5, 5], [5, 6], [5, 7]], [5, 3])
    obs, sc = _encode([g])
    c = 9  # centre d'une fenêtre 19×19
    assert obs.shape == (1, 4, 19, 19)
    assert obs[0, HEAD].sum() == 1 and obs[0, HEAD, c, c] == 1
    assert obs[0, BODY, c, c] == 1.0  # tête = longueur / longueur
    assert torch.isclose(obs[0, BODY, c + 1, c], torch.tensor(2 / 3))
    assert torch.isclose(obs[0, BODY, c + 2, c], torch.tensor(1 / 3))
    assert obs[0, FOOD].sum() == 1 and obs[0, FOOD, c - 2, c] == 1
    assert torch.allclose(sc[0], torch.tensor([3 / 100, 0.0, 1.0, 1.0]))


def test_rotation_points_forward_up() -> None:
    # même situation mais le serpent va vers la droite : la nourriture devant reste « en haut »
    g = SnakeGame.from_state(10, 10, [[5, 5], [4, 5], [3, 5]], [7, 5])
    obs, _ = _encode([g])
    assert obs[0, FOOD, 9 - 2, 9] == 1
    assert torch.isclose(obs[0, BODY, 9 + 1, 9], torch.tensor(2 / 3))


def test_walls_outside_grid() -> None:
    g = SnakeGame.from_state(6, 8, [[0, 0], [0, 1], [0, 2]], [3, 3])  # coin, vers le haut
    obs, _ = _encode([g], max_size=8)
    c = 7
    assert obs[0, WALL, c - 1, c] == 1  # devant : hors grille
    assert obs[0, WALL, c, c - 1] == 1  # à gauche : hors grille
    assert obs[0, WALL, c, c + 1] == 0  # à droite : dans la grille
    assert obs[0, WALL].sum() == 15 * 15 - 6 * 8


def test_head_always_centered() -> None:
    rnd = random.Random(0)
    games = []
    for s in range(30):
        g = SnakeGame(rnd.randint(5, 12), rnd.randint(5, 12), seed=s)
        for _ in range(rnd.randint(0, 20)):
            if g.done:
                break
            g.step(rnd.choice(list(Action)))
        if not g.done:
            games.append(g)
    obs, _ = _encode(games, max_size=12)
    assert bool((obs[:, HEAD, 11, 11] == 1).all())
    assert bool((obs[:, BODY, 11, 11] == 1).all())
    assert bool((obs[:, WALL, 11, 11] == 0).all())


def _rotate(g: SnakeGame) -> SnakeGame:
    n = g.width
    rot = [[n - 1 - y, x] for x, y in g.snake]
    assert g.food is not None
    fx, fy = g.food
    return SnakeGame.from_state(
        n,
        n,
        rot,
        [n - 1 - fy, fx],
        Direction((g.direction + 1) % 4),
        steps_since_food=g.steps_since_food,
    )


def test_rotation_invariance() -> None:
    rnd = random.Random(1)
    for s in range(20):
        g = SnakeGame(9, 9, seed=s)
        for _ in range(rnd.randint(0, 15)):
            if g.done:
                break
            g.step(rnd.choice(list(Action)))
        if g.done:
            continue
        r = _rotate(g)
        a, sa = _encode([g])
        b, sb = _encode([r])
        assert torch.equal(a, b) and torch.equal(sa, sb)


def test_unit_encoder_matches_vectorized() -> None:
    env = VecSnakeEnv(24, 9, seed=7, size_range=(5, 9))
    enc = EgocentricEncoderV1(9)
    for _ in range(60):
        env.step(torch.randint(0, 3, (24,)))
    obs_v, sc_v = enc.encode(env.board())
    games = []
    for i in range(24):
        games.append(
            SnakeGame.from_state(
                int(env.width[i]),
                int(env.height[i]),
                env.snake_cells(i),
                [int(env.food_x[i]), int(env.food_y[i])],
                Direction(int(env.direction[i])),
                steps_since_food=int(env.steps_since_food[i]),
                starve_limit=int(env.starve_limit[i]),
            )
        )
    obs_u, sc_u = enc.encode(board_from_games(games))
    assert torch.equal(obs_v, obs_u)
    assert torch.equal(sc_v, sc_u)
