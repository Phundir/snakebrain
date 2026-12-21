import pytest
import torch

from snakebrain.env.vec_env import (
    CAUSE_NONE,
    CAUSE_SELF,
    CAUSE_STARVE,
    CAUSE_WALL,
    CAUSE_WIN,
    StepInfo,
)
from snakebrain.train.rewards import RewardConfig, compute_rewards

# un env par événement : rien, mange, mur, corps, faim, victoire
ATE = [False, True, False, False, False, True]
CAUSE = [CAUSE_NONE, CAUSE_NONE, CAUSE_WALL, CAUSE_SELF, CAUSE_STARVE, CAUSE_WIN]


def _info(dist: float = 1.0) -> StepInfo:
    n = len(ATE)
    cause = torch.tensor(CAUSE)
    z = torch.zeros(n, dtype=torch.int64)
    return StepInfo(
        ate=torch.tensor(ATE),
        done=cause != CAUSE_NONE,
        truncated=cause == CAUSE_STARVE,
        death_cause=cause,
        score=z,
        length=z + 3,
        width=z + 8,
        height=z + 8,
        dist_delta=torch.tensor([dist, 0, 0, 0, 0, 0]),
    )


def test_defaults() -> None:
    r = compute_rewards(_info(), RewardConfig())
    assert r.tolist() == [0.0, 1.0, -1.0, -1.0, -0.5, 11.0]


@pytest.mark.parametrize(("key", "index"), [("eat", 1), ("death", 2), ("starve", 4), ("win", 5)])
def test_each_key_changes_its_event(key: str, index: int) -> None:
    base = compute_rewards(_info(), RewardConfig())
    changed = compute_rewards(_info(), RewardConfig(**{key: 7.0}))
    diff = (changed - base).nonzero().flatten().tolist()
    assert index in diff
    if key == "death":
        assert diff == [2, 3]
    elif key == "eat":
        assert diff == [1, 5]
    else:
        assert diff == [index]


def test_step_reward_applies_everywhere() -> None:
    r = compute_rewards(_info(), RewardConfig(step=-0.01))
    base = compute_rewards(_info(), RewardConfig())
    assert torch.allclose(r - base, torch.full((6,), -0.01), atol=1e-5)


def test_shaping_and_decay() -> None:
    cfg = RewardConfig(shaping_distance=0.1, shaping_decay_steps=1000)
    assert compute_rewards(_info(), cfg, 0)[0] == pytest.approx(0.1)
    assert compute_rewards(_info(), cfg, 500)[0] == pytest.approx(0.05)
    assert compute_rewards(_info(), cfg, 2000)[0] == 0.0
    assert compute_rewards(_info(), RewardConfig(), 0)[0] == 0.0


def test_fill_scaled_terms() -> None:
    cfg = RewardConfig(eat_fill_bonus=2.0, win_per_cell=0.5, death_fill_penalty=4.0)
    r = compute_rewards(_info(), cfg)
    fill = 3 / 64
    base = RewardConfig()
    assert r[1] == pytest.approx(base.eat * (1 + 2.0 * fill))
    assert r[2] == pytest.approx(base.death - 4.0 * fill)
    assert r[3] == pytest.approx(base.death - 4.0 * fill)
    assert r[4] == pytest.approx(base.starve)
    assert r[5] == pytest.approx(base.eat * (1 + 2.0 * fill) + base.win + 0.5 * 64)


def test_starve_fill_and_scale() -> None:
    cfg = RewardConfig(starve=-30.0, starve_fill_penalty=30.0, scale=0.1)
    r = compute_rewards(_info(), cfg)
    assert r[4] == pytest.approx(0.1 * (-30.0 - 30.0 * 3 / 64))
    assert r[1] == pytest.approx(0.1 * RewardConfig().eat)
