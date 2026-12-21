"""Tests pour l'encodeur `board_v2`, le réseau `resnet_ac_v2`, l'invariance au padding,
les tailles arbitraires sans plafond et le replay conscient des pièges."""

from pathlib import Path

import torch

from snakebrain import SnakeBrain
from snakebrain.env.actions import Action, Direction
from snakebrain.env.reference import SnakeGame
from snakebrain.env.vec_env import VecSnakeEnv
from snakebrain.model.encoder import BoardEncoderV2, board_from_games, board_from_states
from snakebrain.model.network import ResNetActorCriticV2
from snakebrain.model.snk_format import make_manifest, read_snk, save_snk
from snakebrain.train.runner import run_training


def test_board_v2_rotation_and_flow_channels() -> None:
    """Dans les 4 directions, la tête regarde toujours vers le haut (−y) dans le tenseur,
    et next/prev relient exactement les segments du serpent."""
    enc = BoardEncoderV2(max_size=None, device="cpu")
    for d in Direction:
        g = SnakeGame(9, 7, seed=int(d) + 1)
        # On fait quelques pas valides pour avoir un serpent coudé
        for a in (Action.STRAIGHT, Action.RIGHT, Action.STRAIGHT):
            if not g.done:
                g.step(a)
        obs, sc = enc.encode(board_from_games([g]))
        assert obs.shape == (1, 12, 11, 11)  # max(9, 7) + 2 = 11
        assert sc.shape == (1, 9)
        inside = obs[0, 0]
        head = obs[0, 1]
        tail = obs[0, 2]
        body = obs[0, 3]
        assert int(inside.sum()) == g.width * g.height
        assert int(head.sum()) == 1
        assert int(tail.sum()) == 1
        assert int(body.sum()) == g.length
        # La case derrière la tête (+y dans le repère tourné) doit contenir le cou (segment 1)
        hy, hx = (head == 1).nonzero()[0].tolist()
        assert body[hy + 1, hx].item() == 1.0
        # Le cou pointe vers la tête : next_dy == -1, next_dx == 0
        assert obs[0, 6, hy + 1, hx].item() == 0.0
        assert obs[0, 7, hy + 1, hx].item() == -1.0
        # La tête pointe en arrière vers le cou : prev_dy == +1, prev_dx == 0
        assert obs[0, 8, hy, hx].item() == 0.0
        assert obs[0, 9, hy, hx].item() == 1.0
        # Hors-plateau : tous les canaux strictement à 0
        assert obs[0, :, inside == 0].abs().max().item() == 0.0


def test_resnet_v2_exact_padding_invariance() -> None:
    """Des grilles variées (impaires, paires, rectangulaires) encodées en tenseur serré
    ou dans un lot paddé (26×26) doivent produire les mêmes logits et valeurs."""
    torch.manual_seed(0)
    net = ResNetActorCriticV2(channels=32, dilations=(2, 2, 2, 1, 1), hidden=64).eval()
    enc_tight = BoardEncoderV2(max_size=None, device="cpu")
    enc_pad = BoardEncoderV2(max_size=24, device="cpu")
    for w, h, seed in ((7, 5, 42), (6, 6, 7), (17, 15, 13), (8, 11, 99)):
        g = SnakeGame(w, h, seed=seed)
        g.step(Action.RIGHT)
        obs_t, sc_t = enc_tight.encode(board_from_games([g]))
        env = VecSnakeEnv(1, 24, fixed_sizes=[(w, h)], seed=seed)
        env.grid.zero_()
        for j, (x, y) in enumerate(g.snake):
            env.grid[0, y, x] = g.length - j
        env.head_x[0], env.head_y[0] = g.head
        env.direction[0] = int(g.direction)
        env.length[0] = g.length
        assert g.food is not None
        env.food_x[0], env.food_y[0] = g.food
        obs_p, sc_p = enc_pad.encode(env.board())
        with torch.inference_mode():
            logits_t, val_t = net(obs_t, sc_t)
            logits_p, val_p = net(obs_p, sc_p)
        assert torch.allclose(sc_t, sc_p, atol=1e-6), (w, h)
        assert torch.allclose(logits_t, logits_p, atol=1e-5), (w, h)
        assert torch.allclose(val_t, val_p, atol=1e-5), (w, h)


def test_v2_snk_roundtrip_and_arbitrary_grid_sizes(tmp_path: Path) -> None:
    """Un fichier .snk v2 accepte n'importe quelle taille de grille ≥ 5×5 (ex. 24×21, 35×28)
    ainsi que plusieurs pommes."""
    torch.manual_seed(1)
    net = ResNetActorCriticV2(channels=32, dilations=(1, 2, 4), hidden=64).eval()
    manifest = make_manifest(
        name="test-v2",
        max_size=24,
        hidden=64,
        encoder_id="board_v2",
        network_id="resnet_ac_v2",
        channels=32,
        dilations=[1, 2, 4],
        se_every=2,
    )
    path = tmp_path / "v2.snk"
    save_snk(path, manifest, net.state_dict(), {"global_step": 0})
    snk = read_snk(path)
    assert snk.max_size is None

    brain = SnakeBrain.load(path, device="cpu")
    for w, h in ((5, 5), (17, 15), (24, 21), (35, 28)):
        sess = brain.init(width=w, height=h)
        res = sess.act(
            {
                "snake": [[3, 2], [2, 2], [1, 2]],
                "food": [[w - 1, h - 1], [0, h - 1]],
            }
        )
        assert res["action"] in ("left", "straight", "right")
        assert abs(sum(res["probs"].values()) - 1.0) < 1e-4
        sess.close()


def test_v2_multi_food_encoding() -> None:
    enc = BoardEncoderV2(max_size=None, device="cpu")
    b = board_from_states(
        sizes=[(10, 8)],
        snakes=[[(5, 4), (4, 4), (3, 4)]],
        foods=[(7, 4)],
        directions=[Direction.RIGHT],
        steps_since_food=[0],
        starve_limits=[100],
        all_foods=[[(7, 4), (1, 1), (9, 7)]],
    )
    obs, _ = enc.encode(b)
    assert int(obs[0, 10].sum()) == 3


def test_trap_aware_replay_never_captures_trapped_states() -> None:
    env = VecSnakeEnv(64, 8, seed=7, size_range=(6, 8), track_trap=True)
    env.enable_replay(256, prob=0.5, fail_lookback=4)
    gen = torch.Generator().manual_seed(0)
    for step in range(300):
        env.step(torch.randint(0, 3, (64,), generator=gen))
        if step % 30 == 29:
            env.capture(32, min_fill=0.1)
    assert env.replay_count > 0
    # Vérifie que les états restaurés depuis le replay ont la queue atteignable
    env.replay_prob = 0.999
    env.reset_mask(torch.ones(64, dtype=torch.bool))
    rep = env.replayed
    assert bool(rep.any())
    assert bool(env.tail_reachable(check_every=1)[rep].all())


def test_v2_tiny_training_loop(tmp_path: Path) -> None:
    cfg_path = tmp_path / "tiny_v2.yaml"
    cfg_path.write_text(
        """
name: tiny-v2
seed: 0
device: cpu
env:
  num_envs: 8
  max_size: 8
  encoder: board_v2
  random_start: true
  start_length: [3, 4]
  square_prob: 0.5
  observe_hunger: false
  replay_prob: 0.3
  replay_min_fill: 0.4
  replay_capacity: 64
  replay_capture: 8
  replay_fail_lookback: 4
network:
  arch: resnet_ac_v2
  channels: 16
  dilations: [1, 2]
  se_every: 1
  hidden: 32
ppo:
  rollout_steps: 16
  epochs: 2
  minibatch_size: 64
  total_steps: 256
  amp: false
rewards:
  trap: -2.0
  trap_fill_penalty: 5.0
curriculum:
  start: [5, 8]
  end: [5, 8]
  adaptive: true
logging:
  checkpoint_every_updates: 2
  eval_every_updates: 2
  eval_sizes: [6, [7, 5]]
  eval_episodes: 4
  eval_max_steps: 100
  best_by: win_rate
stop:
  win_streak: 0
"""
    )
    run_dir = tmp_path / "run_v2"
    assert run_training(config_path=cfg_path, run_dir=run_dir, ui=False) == 0
    brain = SnakeBrain.load(run_dir / "checkpoints" / "last.snk", device="cpu")
    sess = brain.init(width=15, height=13)  # plus grand que max_size=8 d'entraînement !
    r = sess.act({"snake": [[5, 5], [5, 6], [5, 7]], "food": [[10, 10]]})
    assert r["action"] in ("left", "straight", "right")
