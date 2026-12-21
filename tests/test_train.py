import json
from pathlib import Path

import pytest

from snakebrain.model.snk_format import read_snk
from snakebrain.train.config import load_config
from snakebrain.train.curriculum import Curriculum
from snakebrain.train.runner import run_training

CONFIGS = Path(__file__).parent.parent / "configs"


def _tiny_config(tmp_path: Path) -> Path:
    cfg = (CONFIGS / "smoke.yaml").read_text()
    cfg = cfg.replace("num_envs: 16", "num_envs: 8").replace(
        "rollout_steps: 128", "rollout_steps: 32"
    )
    cfg = cfg.replace("minibatch_size: 512", "minibatch_size: 128")
    cfg = cfg.replace("eval_every_updates: 10", "eval_every_updates: 2")
    cfg = cfg.replace("checkpoint_every_updates: 25", "checkpoint_every_updates: 3")
    path = tmp_path / "tiny.yaml"
    path.write_text(cfg)
    return path


def test_configs_are_valid() -> None:
    load_config(CONFIGS / "default.yaml")
    load_config(CONFIGS / "smoke.yaml")
    load_config(CONFIGS / "v2.yaml")


def test_train_then_resume(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "t"
    cfg = _tiny_config(tmp_path)
    assert run_training(config_path=cfg, run_dir=run, total_steps=8 * 32 * 4, ui=False) == 0
    st = json.loads((run / "state.json").read_text())
    assert st["update"] == 4 and st["global_step"] == 1024
    for name in ("last.snk", "best.snk", "update_3.snk"):
        assert (run / "checkpoints" / name).exists()
    assert (run / "optimizer.safetensors").exists()
    snk = read_snk(run / "checkpoints" / "last.snk")
    assert snk.training["update"] == 4

    # reprise : la config du run est réutilisée, l'update continue
    assert run_training(config_path=None, run_dir=run, total_steps=8 * 32 * 6, ui=False) == 0
    st = json.loads((run / "state.json").read_text())
    assert st["update"] == 6 and st["global_step"] == 1536


def test_curriculum_promotion() -> None:
    cfg = load_config(CONFIGS / "default.yaml").curriculum
    c = Curriculum(cfg)
    assert c.range == (6, 8)
    assert not c.record([0.1] * 200)
    assert c.record([0.9] * 200)
    assert c.range == (5, 10)
    for _ in range(10):
        c.record([0.9] * 200)
    assert c.range == (5, 20) and c.finished


def test_validation_fails_fast_for_untrained_model() -> None:
    import time

    import torch

    from snakebrain.model.encoder import EgocentricEncoderV1
    from snakebrain.model.network import CnnActorCriticV1
    from snakebrain.train.evaluate import validate_win_streak

    enc = EgocentricEncoderV1(8)
    net = CnnActorCriticV1(enc.window, [16, 16, 16, 16], 32).eval()
    t0 = time.perf_counter()
    wins, ok = validate_win_streak(net, enc, 150, (5, 8), device=torch.device("cpu"), seed=1)
    assert not ok and wins == 0
    assert time.perf_counter() - t0 < 10


def test_win_streak_stops_training(tmp_path: Path, monkeypatch: "pytest.MonkeyPatch") -> None:
    import snakebrain.train.ppo as ppo

    monkeypatch.setattr(ppo, "validate_win_streak", lambda *a, **k: (150, True))
    run = tmp_path / "runs" / "v"
    cfg = _tiny_config(tmp_path)
    assert run_training(config_path=cfg, run_dir=run, total_steps=10**12, ui=False) == 0
    st = json.loads((run / "state.json").read_text())
    assert st["update"] == 2  # arrêt à la première validation (éval toutes les 2 updates)
    assert (run / "checkpoints" / "final.snk").exists()
    assert read_snk(run / "checkpoints" / "final.snk").training["validated"] is True


def test_min_win_rate_tolerates_losses() -> None:
    from snakebrain.train.config import StopConfig

    assert StopConfig(win_streak=200, min_win_rate=0.98).max_losses == 4
    assert StopConfig(win_streak=150).max_losses == 0
    load_config(CONFIGS / "size6-21.yaml")


def test_init_from_copies_matching_layers(tmp_path: Path) -> None:
    import torch

    from snakebrain.live.state import LiveState
    from snakebrain.model.network import CnnActorCriticV1
    from snakebrain.model.snk_format import make_manifest, save_snk
    from snakebrain.train.ppo import Trainer

    src = CnnActorCriticV1(2 * 6 - 1, [32, 64, 64, 128], 256)
    save_snk(
        tmp_path / "src.snk",
        make_manifest(name="s", max_size=6, conv=[32, 64, 64, 128], hidden=256),
        src.state_dict(),
        {},
    )
    cfg = load_config(_tiny_config(tmp_path))
    cfg.env.max_size = 9  # fenêtre 17 au lieu de 11 : le tronc ne peut pas être repris
    cfg.curriculum.start = cfg.curriculum.end = (6, 9)
    cfg.logging.eval_sizes = [6]
    live = LiveState("t", {}, 10, "cpu")
    tr = Trainer(cfg, tmp_path / "run", live, resume=False, init_from=tmp_path / "src.snk")
    own = tr.net.state_dict()
    assert torch.equal(own["conv.0.weight"], src.state_dict()["conv.0.weight"])
    assert torch.equal(own["policy.weight"], src.state_dict()["policy.weight"])
    assert not torch.equal(own["trunk.0.weight"][:, :10], torch.zeros(256, 10))
    assert own["trunk.0.weight"].shape != src.state_dict()["trunk.0.weight"].shape
