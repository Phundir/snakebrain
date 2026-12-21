from pathlib import Path

import pytest
import torch

from snakebrain import SnakeBrain
from snakebrain.errors import SnakeBrainError
from snakebrain.model.network import CnnActorCriticV1
from snakebrain.model.snk_format import make_manifest, save_snk


@pytest.fixture(scope="module")
def model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("m") / "m.snk"
    torch.manual_seed(0)
    net = CnnActorCriticV1(15, [16, 32, 32, 32], 64)
    manifest = make_manifest(name="t", max_size=8, conv=[16, 32, 32, 32], hidden=64)
    save_snk(path, manifest, net.state_dict(), {"global_step": 0})
    return path


STATE = {"snake": [[5, 5], [5, 6], [5, 7]], "food": [[2, 3]]}


def test_describe_init_act_close(model: Path) -> None:
    brain = SnakeBrain.load(model)
    assert brain.describe()["game"] == "snake"
    s = brain.init(width=8, height=8)
    r = s.act(STATE)
    assert r["action"] in ("left", "straight", "right")
    assert set(r["probs"]) == {"left", "straight", "right"}
    assert abs(sum(r["probs"].values()) - 1) < 1e-4
    # direction déduite (up) : left → left, straight → up, right → right
    assert r["absolute"] == {"left": "left", "straight": "up", "right": "right"}[r["action"]]
    assert s.act_batch([STATE, STATE]) == [s.act(STATE), s.act(STATE)]
    s.close()
    with pytest.raises(SnakeBrainError) as e:
        s.act(STATE)
    assert e.value.code == "unknown_session"


def test_rectangular_and_small(model: Path) -> None:
    s = SnakeBrain.load(model).init(width=8, height=5)
    s.act({"snake": [[1, 1], [0, 1]], "food": [[7, 4]]})


@pytest.mark.parametrize(
    ("state", "rule"),
    [
        ({"snake": [[9, 5], [8, 5]], "food": [[1, 1]]}, "hors grille"),
        ({"snake": [[5, 5], [5, 7]], "food": [[1, 1]]}, "non adjacents"),
        ({"snake": [[5, 5], [5, 6], [5, 5]], "food": [[1, 1]]}, "double"),
        ({"snake": [[5, 5], [5, 6]], "food": [[5, 6]]}, "nourriture sur le serpent"),
        ({"snake": [[5, 5], [5, 6]], "food": [], "direction": "down"}, "incohérente"),
        ({"snake": [[5, 5]], "food": [[1, 1]]}, "direction"),
    ],
)
def test_invalid_state(model: Path, state: dict, rule: str) -> None:
    s = SnakeBrain.load(model).init(width=8, height=8)
    with pytest.raises(SnakeBrainError) as e:
        s.act(state)
    assert e.value.code == "invalid_state"
    assert rule in e.value.message


def test_init_errors(model: Path) -> None:
    brain = SnakeBrain.load(model)
    with pytest.raises(SnakeBrainError) as e:
        brain.init(width=9, height=8)
    assert e.value.code == "grid_out_of_range"
    with pytest.raises(SnakeBrainError) as e:
        brain.init(width=8, height=8, wrap=True)
    assert e.value.code == "unsupported_option"
    with pytest.raises(SnakeBrainError) as e:
        brain.init(width=8, height=8).act({"food": []})
    assert e.value.code == "bad_request"
