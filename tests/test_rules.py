import random

import pytest

from snakebrain.env.actions import Action, Direction
from snakebrain.env.reference import DeathCause, SnakeGame, check_state
from snakebrain.rng import hash32, mix

S, LEFT, RIGHT = Action.STRAIGHT, Action.LEFT, Action.RIGHT


# --------------------------------------------------------------- départ


@pytest.mark.parametrize(("w", "h"), [(5, 5), (6, 6), (12, 12), (20, 20), (9, 7), (5, 20), (20, 5)])
@pytest.mark.parametrize("seed", range(8))
def test_start_position(w: int, h: int, seed: int) -> None:
    g = SnakeGame(w, h, seed=seed)
    assert g.length == 3 and g.score == 0
    assert g.head == (w // 2, h // 2)
    dx, dy = g.direction.delta
    # corps derrière la tête, dans l'axe de la direction
    assert list(g.snake) == [(w // 2 - i * dx, h // 2 - i * dy) for i in range(3)]
    assert g.food is not None and g.food not in g.occupied
    check_state(w, h, list(g.snake), g.food, g.direction)


def test_start_is_deterministic_and_seed_dependent() -> None:
    a, b = SnakeGame(12, 12, seed=7), SnakeGame(12, 12, seed=7)
    assert a.state() == b.state()
    starts = {
        (SnakeGame(12, 12, seed=s).direction, SnakeGame(12, 12, seed=s).food) for s in range(50)
    }
    assert len(starts) > 10
    assert {SnakeGame(12, 12, seed=s).direction for s in range(50)} == set(Direction)


def test_too_small_grid_rejected() -> None:
    with pytest.raises(ValueError):
        SnakeGame(4, 10)


# ---------------------------------------------------------- déplacement


def test_move_straight() -> None:
    g = SnakeGame.from_state(10, 10, [[5, 5], [5, 6], [5, 7]], [0, 0])
    r = g.step(S)
    assert list(g.snake) == [(5, 4), (5, 5), (5, 6)]
    assert g.direction == Direction.UP
    assert not r.done and not r.ate and r.length == 3 and r.score == 0


def test_turns_are_relative() -> None:
    g = SnakeGame.from_state(10, 10, [[5, 5], [5, 6], [5, 7]], [0, 0])
    g.step(LEFT)
    assert g.head == (4, 5) and g.direction == Direction.LEFT
    g.step(LEFT)
    assert g.head == (4, 6) and g.direction == Direction.DOWN
    g.step(RIGHT)
    assert g.head == (3, 6) and g.direction == Direction.LEFT


def test_string_actions() -> None:
    g = SnakeGame.from_state(10, 10, [[5, 5], [5, 6], [5, 7]], [0, 0])
    g.step("right")
    assert g.head == (6, 5)


# ------------------------------------------------------------- croissance


def test_eating_grows_and_respawns_food() -> None:
    g = SnakeGame.from_state(10, 10, [[5, 5], [5, 6], [5, 7]], [5, 4], seed=3)
    r = g.step(S)
    assert r.ate and not r.done
    assert r.length == 4 and r.score == 1
    assert list(g.snake) == [(5, 4), (5, 5), (5, 6), (5, 7)]  # la queue n'a pas bougé
    assert g.food is not None and g.food not in g.occupied
    assert g.steps_since_food == 0


def test_steps_since_food_counts() -> None:
    g = SnakeGame.from_state(10, 10, [[5, 5], [5, 6], [5, 7]], [5, 2], steps_since_food=4)
    g.step(S)
    assert g.steps_since_food == 5
    g.step(S)
    g.step(S)  # mange en (5, 2)
    assert g.steps_since_food == 0


# ----------------------------------------------------------------- morts


@pytest.mark.parametrize(
    ("snake", "action"),
    [
        ([[0, 5], [1, 5], [2, 5]], S),  # vers la gauche
        ([[9, 5], [8, 5], [7, 5]], S),  # vers la droite
        ([[5, 0], [5, 1], [5, 2]], S),  # vers le haut
        ([[5, 9], [5, 8], [5, 7]], S),  # vers le bas
        ([[5, 0], [6, 0], [7, 0]], RIGHT),  # va à gauche, tourne vers le haut
    ],
)
def test_wall_death(snake: list[list[int]], action: Action) -> None:
    g = SnakeGame.from_state(10, 10, snake, [3, 3])
    r = g.step(action)
    assert r.done and not r.truncated and r.death_cause == DeathCause.WALL
    assert g.done


def test_self_death() -> None:
    # serpent en U : la tête tourne vers son propre corps
    snake = [[4, 4], [4, 5], [5, 5], [5, 4], [5, 3]]
    g = SnakeGame.from_state(10, 10, snake, [0, 0])
    assert g.direction == Direction.UP
    r = g.step(RIGHT)  # vers (5, 4), occupé et pas la queue
    assert r.done and r.death_cause == DeathCause.SELF


def test_entering_cell_freed_by_tail_is_legal() -> None:
    # boucle 2×2 : la tête entre dans la case que la queue quitte au même pas
    snake = [[1, 1], [1, 2], [2, 2], [2, 1]]
    g = SnakeGame.from_state(6, 6, snake, [4, 4])
    r = g.step(RIGHT)
    assert not r.done
    assert list(g.snake) == [(2, 1), (1, 1), (1, 2), (2, 2)]
    # et on peut tourner en rond indéfiniment
    for _ in range(20):
        assert not g.step(RIGHT).done


def test_eating_while_entering_tail_cell_kills() -> None:
    # Impossible en jeu normal (la nourriture n'est jamais sur le serpent), mais la
    # règle est explicite : si on mange, la queue ne bouge pas, donc collision.
    snake = [[1, 1], [1, 2], [2, 2], [2, 1]]
    g = SnakeGame.from_state(6, 6, snake, [2, 1], validate=False)
    r = g.step(RIGHT)
    assert r.done and r.death_cause == DeathCause.SELF


def test_step_after_done_raises() -> None:
    g = SnakeGame.from_state(10, 10, [[0, 5], [1, 5], [2, 5]], [3, 3])
    g.step(S)
    with pytest.raises(RuntimeError):
        g.step(S)


# ------------------------------------------------------- victoire / faim


def test_win_when_grid_full() -> None:
    # 3×3 en serpentin, une seule case libre (2, 2) avec la nourriture
    snake = [[1, 2], [0, 2], [0, 1], [1, 1], [2, 1], [2, 0], [1, 0], [0, 0]]
    g = SnakeGame.from_state(3, 3, snake, [2, 2])
    r = g.step(S)
    assert r.ate and r.done and not r.truncated
    assert r.death_cause == DeathCause.WIN
    assert r.length == 9 and g.food is None


def test_starve_truncation() -> None:
    g = SnakeGame.from_state(10, 10, [[5, 8], [5, 9], [4, 9]], [0, 0], starve_limit=3)
    assert not g.step(S).done
    assert not g.step(S).done
    r = g.step(S)
    assert r.done and r.truncated and r.death_cause == DeathCause.STARVE


def test_default_starve_limit() -> None:
    assert SnakeGame(12, 8).starve_limit == 2 * 12 * 8


def test_starve_counter_reset_by_eating() -> None:
    g = SnakeGame.from_state(
        10, 10, [[5, 5], [5, 6], [5, 7]], [5, 3], starve_limit=3, steps_since_food=1
    )
    g.step(S)
    r = g.step(S)  # mange au moment où la limite serait atteinte
    assert r.ate and not r.done


# ------------------------------------------------------------ invariants


def test_random_play_invariants() -> None:
    rnd = random.Random(1234)
    for episode in range(300):
        w, h = rnd.randint(5, 12), rnd.randint(5, 12)
        g = SnakeGame(w, h, seed=episode)
        while not g.done:
            prev_len = g.length
            r = g.step(rnd.choice(list(Action)))
            if r.done:
                assert r.death_cause != DeathCause.NONE
                break
            check_state(w, h, list(g.snake), g.food, g.direction)
            assert g.occupied == set(g.snake)
            assert r.length == prev_len + (1 if r.ate else 0)


def test_food_placement_is_deterministic() -> None:
    def trajectory(seed: int) -> list[tuple[tuple[int, int], ...]]:
        g = SnakeGame(8, 8, seed=seed)
        rnd = random.Random(99)
        out = []
        while not g.done:
            g.step(rnd.choice(list(Action)))
            out.append(tuple(g.snake) + ((g.food,) if g.food else ()))
        return out

    assert trajectory(5) == trajectory(5)


def test_rng_is_32bit_and_stable() -> None:
    # valeurs figées : la version torch de vec_env devra reproduire exactement ces bits
    assert hash32(0) == 0
    assert hash32(1) == 0x688990C0
    assert hash32(0xDEADBEEF) == 0xE628C683
    assert mix(42, 2, 0) == 0xCFD4AF89
    values = [mix(42, 2, k) for k in range(1000)]
    assert all(0 <= v < 2**32 for v in values)
    assert len(set(values)) == 1000
