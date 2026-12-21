"""Tests pour l'ancrage KL vers un réseau de référence figé (`kl_ref_coef`)."""

import threading
from pathlib import Path

import torch

from snakebrain.live.state import LiveState
from snakebrain.train.config import (
    CurriculumConfig,
    EnvConfig,
    LoggingConfig,
    NetworkConfig,
    PPOConfig,
    TrainConfig,
)
from snakebrain.train.ppo import Trainer


def test_kl_ref_anchor_runs_one_update(tmp_path: Path) -> None:
    cfg = TrainConfig(
        name="test-kl-ref",
        device="cpu",
        env=EnvConfig(num_envs=4, max_size=6, encoder="board_v2"),
        network=NetworkConfig(
            arch="resnet_ac_v2", channels=16, dilations=[1, 1, 1, 1, 1], hidden=32
        ),
        ppo=PPOConfig(
            rollout_steps=8,
            epochs=1,
            minibatch_size=16,
            kl_ref_coef=0.05,
            total_steps=32,
            amp=False,
            compile=False,
        ),
        curriculum=CurriculumConfig(start=(5, 6), end=(5, 6)),
        logging=LoggingConfig(
            checkpoint_every_updates=10,
            eval_every_updates=10,
            eval_sizes=[5],
            eval_episodes=2,
            eval_max_steps=100,
        ),
    )
    run_dir = tmp_path / "run"
    live = LiveState(run_dir.name, {}, cfg.ppo.total_steps, "cpu")
    trainer = Trainer(cfg, run_dir, live, resume=False)
    assert trainer.ref_net is not None
    assert all(not p.requires_grad for p in trainer.ref_net.parameters())
    ref_before = [p.detach().clone() for p in trainer.ref_net.parameters()]

    stop = threading.Event()
    trainer.run(stop)

    assert trainer.update == 1
    for before, param in zip(ref_before, trainer.ref_net.parameters(), strict=True):
        assert torch.equal(before, param)
