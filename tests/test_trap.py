"""Détection de piège : la propagation GPU doit coïncider avec un BFS Python simple."""

from collections import deque

import torch

from snakebrain.env.vec_env import VecSnakeEnv
from snakebrain.train.rewards import RewardConfig, compute_rewards


def bfs_tail_reachable(body: list[tuple[int, int]], w: int, h: int) -> bool:
    head, tail = body[0], body[-1]
    blocked = set(body[:-1])
    seen, todo = {head}, deque([head])
    while todo:
        x, y = todo.popleft()
        for n in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if not (0 <= n[0] < w and 0 <= n[1] < h):
                continue
            if n == tail:
                return True
            if n not in seen and n not in blocked:
                seen.add(n)
                todo.append(n)
    return False


def test_tail_reachable_matches_bfs() -> None:
    env = VecSnakeEnv(64, 9, seed=3, size_range=(5, 9), random_start=True, start_length=(3, 5))
    gen = torch.Generator().manual_seed(0)
    checked = 0
    for _ in range(300):
        env.step(torch.randint(0, 3, (64,), generator=gen))
        got = env.tail_reachable(check_every=1).tolist()
        for i in range(64):
            body = env.snake_cells(i)
            want = bfs_tail_reachable(body, int(env.width[i]), int(env.height[i]))
            assert got[i] == want, (i, body)
            checked += 1
    assert checked == 64 * 300


def test_trapped_only_on_transition() -> None:
    env = VecSnakeEnv(256, 9, seed=5, size_range=(5, 9), track_trap=True)
    gen = torch.Generator().manual_seed(1)
    n_trapped = 0
    for _ in range(400):
        before = env.tail_ok.clone()
        info = env.step(torch.randint(0, 3, (256,), generator=gen))
        assert info.trapped is not None
        assert not (info.trapped & ~before).any()  # déjà enfermé : pas de double pénalité
        assert not (info.trapped & info.done).any()
        n_trapped += int(info.trapped.sum())
    assert n_trapped > 0  # des coups aléatoires finissent par enfermer le serpent


def test_trap_reward() -> None:
    env = VecSnakeEnv(4, 9, seed=0, track_trap=True)
    info = env.step(torch.ones(4, dtype=torch.int64))
    info.trapped = torch.tensor([True, False, False, False])
    cfg = RewardConfig(trap=-5.0, trap_fill_penalty=10.0, death=0.0, eat=0.0)
    r = compute_rewards(info, cfg)
    fill = info.length[0].item() / 81
    assert abs(r[0].item() - (-5.0 - 10.0 * fill)) < 1e-5
    assert r[1:].abs().max().item() < 1e-6


def test_square_prob() -> None:
    env = VecSnakeEnv(4096, 21, seed=2, size_range=(5, 21), square_prob=0.5)
    sq = (env.width == env.height).float().mean().item()
    # 0.5 forcé + 0.5 × 1/17 par hasard ≈ 0.53
    assert 0.48 < sq < 0.58
    plain = VecSnakeEnv(4096, 21, seed=2, size_range=(5, 21))
    assert (plain.width == plain.height).float().mean().item() < 0.1
