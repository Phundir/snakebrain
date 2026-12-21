import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from snakebrain.model.network import CnnActorCriticV1
from snakebrain.model.snk_format import make_manifest, save_snk


@pytest.fixture(scope="module")
def model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("m") / "m.snk"
    torch.manual_seed(0)
    net = CnnActorCriticV1(15, [16, 32, 32, 32], 64)
    manifest = make_manifest(name="t", max_size=8, conv=[16, 32, 32, 32], hidden=64)
    save_snk(path, manifest, net.state_dict(), {})
    return path


def test_serve_stdio_full_scenario(model: Path) -> None:
    requests = [
        {"type": "describe", "id": 1},
        "ceci n'est pas du json",
        {"type": "init", "id": 2, "session": "g1", "width": 8, "height": 8},
        {"type": "act", "id": 3, "session": "nope", "state": {"snake": [[1, 1], [1, 2]]}},
        {
            "type": "act",
            "id": 4,
            "session": "g1",
            "state": {"snake": [[5, 5], [5, 6], [5, 7]], "food": [[2, 3]]},
        },
        {"type": "act", "id": 5, "session": "g1", "state": {"snake": [[5, 5], [7, 7]]}},
        {"type": "init", "id": 6, "session": "g2", "width": 30, "height": 8},
        {"type": "close", "id": 7, "session": "g1"},
    ]
    stdin = "\n".join(r if isinstance(r, str) else json.dumps(r) for r in requests) + "\n"
    out = subprocess.run(
        [sys.executable, "-m", "snakebrain.cli", "serve", str(model), "--stdio"],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    replies = [json.loads(line) for line in out.stdout.splitlines()]
    assert [r["type"] for r in replies] == [
        "manifest",
        "error",
        "ready",
        "error",
        "action",
        "error",
        "error",
        "closed",
    ]
    assert replies[0]["id"] == 1 and replies[0]["manifest"]["game"] == "snake"
    assert replies[1]["code"] == "bad_request"
    assert replies[3]["code"] == "unknown_session"
    assert replies[4]["id"] == 4 and replies[4]["action"] in ("left", "straight", "right")
    assert replies[5]["code"] == "invalid_state"
    assert replies[6]["code"] == "grid_out_of_range"
