import random

import pytest
import torch

from snakebrain.env.reference import DeathCause, SnakeGame
from snakebrain.env.vec_env import CAUSE_LABELS, VecSnakeEnv, hash32_t, mix_t
from snakebrain.rng import episode_seed, hash32, mix


def test_torch_hash_matches_python() -> None:
    x = torch.randint(0, 2**32, (5000,), dtype=torch.int64)
    assert hash32_t(x).tolist() == [hash32(v) for v in x.tolist()]
    seeds = torch.arange(200)
    assert mix_t(seeds, 2, 7).tolist() == [mix(s, 2, 7) for s in range(200)]


def _reference_for(env: VecSnakeEnv, i: int) -> SnakeGame:
    seed = int(env.ep_seed[i])
    assert seed == episode_seed(env.run_seed, i, int(env.episode[i]))
    return SnakeGame(
        int(env.width[i]), int(env.height[i]), seed=seed, starve_limit=int(env.starve_limit[i])
    )


def _assert_same(env: VecSnakeEnv, i: int, g: SnakeGame) -> None:
    assert env.snake_cells(i) == list(g.snake)
    assert (int(env.food_x[i]), int(env.food_y[i])) == g.food
    assert int(env.direction[i]) == int(g.direction)
    assert int(env.steps_since_food[i]) == g.steps_since_food


def _run_equivalence(
    device: str, num_envs: int, steps: int, size_range: tuple[int, int], starve_factor: int = 2
) -> int:
    env = VecSnakeEnv(
        num_envs, 10, seed=1234, device=device, size_range=size_range, starve_factor=starve_factor
    )
    refs = [_reference_for(env, i) for i in range(num_envs)]
    for i in range(num_envs):
        _assert_same(env, i, refs[i])
    rnd = random.Random(0)
    episodes = 0
    for _ in range(steps):
        # biais vers « tout droit » pour obtenir des parties plus longues
        acts = [rnd.choices((0, 1, 2), weights=(1, 4, 1))[0] for _ in range(num_envs)]
        info = env.step(torch.tensor(acts))
        for i in range(num_envs):
            r = refs[i].step(acts[i])
            assert bool(info.done[i]) == r.done
            assert bool(info.ate[i]) == r.ate
            assert int(info.score[i]) == r.score
            assert CAUSE_LABELS[int(info.death_cause[i])] == r.death_cause.value
            if r.done:
                episodes += 1
                refs[i] = _reference_for(env, i)
            _assert_same(env, i, refs[i])
    return episodes


def test_same_trajectories_as_reference_cpu() -> None:
    # 16 envs × 650 pas > 10 000 pas comparés, tailles mélangées
    episodes = _run_equivalence("cpu", 16, 650, (5, 10))
    assert episodes > 50


def test_starve_and_growth_equivalence() -> None:
    # limite de faim courte pour couvrir la troncature
    assert _run_equivalence("cpu", 8, 300, (5, 6), starve_factor=1) > 10


@pytest.mark.cuda
def test_same_trajectories_as_reference_cuda() -> None:
    assert _run_equivalence("cuda", 16, 300, (5, 10)) > 20


def test_mixed_sizes_and_auto_reset() -> None:
    env = VecSnakeEnv(64, 12, seed=3, size_range=(5, 12))
    sizes = set(zip(env.width.tolist(), env.height.tolist(), strict=True))
    assert len(sizes) > 20
    assert any(w != h for w, h in sizes)
    episodes_before = env.episode.clone()
    for _ in range(200):
        env.step(torch.randint(0, 3, (64,)))
    assert bool((env.episode > episodes_before).all())
    assert bool((env.length >= 3).all())


def test_food_never_on_body_and_inside_grid() -> None:
    env = VecSnakeEnv(32, 8, seed=5, size_range=(5, 8))
    for _ in range(500):
        env.step(torch.randint(0, 3, (32,)))
        ar = torch.arange(32)
        assert bool((env.grid[ar, env.food_y, env.food_x] == 0).all())
        assert bool((env.food_x < env.width).all() and (env.food_y < env.height).all())
        # serpent cohérent : longueur = nombre de cases occupées
        assert bool(((env.grid > 0).sum((1, 2)) == env.length).all())


def test_fixed_sizes() -> None:
    env = VecSnakeEnv(4, 20, fixed_sizes=[(8, 8), (12, 12), (20, 5), (5, 20)])
    for _ in range(100):
        env.step(torch.randint(0, 3, (4,)))
    assert env.width.tolist() == [8, 12, 20, 5]
    assert env.height.tolist() == [8, 12, 5, 20]


def test_win_detected() -> None:
    env = VecSnakeEnv(1, 5, fixed_sizes=[(5, 5)])
    # serpentin de 24 cases (tête en (3, 4), vers la droite), nourriture sur la dernière
    path = [[x if y % 2 == 0 else 4 - x, y] for y in range(5) for x in range(5)]
    g = SnakeGame.from_state(5, 5, path[:24][::-1], [4, 4])
    env.grid.zero_()
    for j, (x, y) in enumerate(g.snake):
        env.grid[0, y, x] = g.length - j
    env.head_x[0], env.head_y[0] = g.head
    env.direction[0] = int(g.direction)
    env.length[0] = g.length
    env.food_x[0], env.food_y[0] = 4, 4
    r = g.step(1)
    info = env.step(torch.tensor([1]))
    assert r.death_cause == DeathCause.WIN
    assert CAUSE_LABELS[int(info.death_cause[0])] == "win" and bool(info.done[0])


def test_square_sizes() -> None:
    env = VecSnakeEnv(64, 12, seed=3, size_range=(5, 12), square=True)
    assert bool((env.width == env.height).all())
    assert len(set(env.width.tolist())) > 1


def test_size_weights() -> None:
    env = VecSnakeEnv(2000, 12, seed=5, size_range=(6, 12), square=True)
    env.set_size_weights([0, 0, 0, 0, 0, 1, 3])
    env.reset_mask(torch.ones(2000, dtype=torch.bool))
    w = env.width.tolist()
    assert set(w) <= {11, 12}
    assert 0.65 < w.count(12) / len(w) < 0.85
    with pytest.raises(ValueError):
        env.set_size_weights([1.0])
    env.set_size_weights(None)
    env.reset_mask(torch.ones(2000, dtype=torch.bool))
    assert len(set(env.width.tolist())) == 7


def test_replay_restores_captured_states() -> None:
    env = VecSnakeEnv(64, 8, seed=9, size_range=(6, 8))
    env.enable_replay(32, prob=0.999)
    gen = torch.Generator().manual_seed(0)
    captured = 0
    for _ in range(400):
        info = env.step(torch.randint(0, 3, (64,), generator=gen))
        assert info.replayed is not None
        if captured == 0:
            captured = env.capture(16, min_fill=0.1)
    assert captured > 0 and env.replay_count > 0
    # presque toutes les parties relancées repartent d'un état mémorisé (longueur > 3)
    env.reset_mask(torch.ones(64, dtype=torch.bool))
    assert env.replayed.float().mean() > 0.9
    rep = env.replayed
    assert bool((env.length[rep] > 3).all())
    # l'état restauré est cohérent : la grille contient exactement `length` cases du corps
    body = (env.grid > 0).view(64, -1).sum(1)
    assert bool((body[rep] == env.length[rep]).all())
    assert bool((env.starve_limit == 2 * env.width * env.height).all())
    # et le jeu continue normalement depuis cet état
    for _ in range(50):
        env.step(torch.randint(0, 3, (64,), generator=gen))


def test_replay_failures_are_captured() -> None:
    env = VecSnakeEnv(64, 8, seed=4, size_range=(6, 8))
    env.enable_replay(256, prob=0.5, fail_lookback=4)
    gen = torch.Generator().manual_seed(1)
    added = 0
    for _ in range(300):
        env.step(torch.randint(0, 3, (64,), generator=gen))
        if _ % 20 == 19:
            added += env.capture(0, min_fill=0.5)
    assert added > 0  # des défaites de serpents de longueur > 3 ont été mises de côté
    lens = env._replay["length"][: env.replay_count]
    assert bool((lens > 3).all())
    body = (env._replay["grid"][: env.replay_count] > 0).view(env.replay_count, -1).sum(1)
    assert bool((body == lens).all())


def test_capture_prefers_full_boards() -> None:
    env = VecSnakeEnv(64, 8, seed=2, size_range=(6, 6))
    env.enable_replay(64, prob=0.5)
    env.length[:32] = 30  # remplissage 83 % (valeurs fictives : seul le tirage est testé)
    env.length[32:] = 19  # 53 %
    env.capture(16, min_fill=0.5, fill_power=20.0)
    assert int((env._replay["length"][:16] == 30).sum()) >= 14


def test_random_start_is_valid() -> None:
    env = VecSnakeEnv(256, 12, seed=8, size_range=(5, 12), random_start=True, start_length=(3, 5))
    for _ in range(3):
        env.reset_mask(torch.ones(256, dtype=torch.bool))
        assert set(env.length.tolist()) <= {3, 4, 5}
        assert len(set(env.length.tolist())) == 3
        body = (env.grid > 0).view(256, -1).sum(1)
        assert bool((body == env.length).all())
        heads = env.grid[env.ar, env.head_y, env.head_x]
        assert bool((heads == env.length).all())
        # pas toujours au centre, et tout dans la grille
        assert len(set(env.head_x.tolist())) > 4
        assert bool((env.head_x < env.width).all() & (env.head_y < env.height).all())
        for _ in range(30):
            env.step(torch.randint(0, 3, (256,)))
