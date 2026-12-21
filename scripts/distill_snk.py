"""Distillation DAgger on-policy Net2Net d'un modèle `.snk` vers une architecture V3 approfondie."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from snakebrain.env.vec_env import VecSnakeEnv
from snakebrain.model.encoder import BoardEncoderV2
from snakebrain.model.network import ResNetActorCriticV2
from snakebrain.model.snk_format import make_manifest, read_snk, save_snk
from snakebrain.train.evaluate import evaluate
from snakebrain.train.ppo import resolve_device

EVAL_14_SIZES: list[int | list[int]] = [
    5,
    6,
    7,
    [10, 9],
    11,
    13,
    15,
    16,
    [17, 15],
    19,
    20,
    21,
    [24, 21],
    24,
]


def _save_student(
    path: Path,
    student: ResNetActorCriticV2,
    channels: int,
    depths: list[int],
    hidden: int,
    update: int,
    win_rate: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = make_manifest(
        name=path.parent.parent.name,
        max_size=24,
        hidden=hidden,
        encoder_id=BoardEncoderV2.id,
        network_id=ResNetActorCriticV2.id,
        channels=channels,
        dilations=depths,
        se_every=1,
    )
    training = {"update": update, "best_win_rate": win_rate, "method": "net2net_dagger"}
    save_snk(path, manifest, student.state_dict(), training)


def _init_net2net(student: ResNetActorCriticV2, teacher_weights: dict[str, torch.Tensor]) -> int:
    sd = student.state_dict()
    copied = 0
    for k, v in sd.items():
        tw = teacher_weights.get(k)
        if tw is not None and tw.shape == v.shape:
            sd[k].copy_(tw.to(device=v.device, dtype=v.dtype))
            copied += 1
        elif any(k.startswith(p) for p in ("enc1.1.", "mid.2.", "dec2.1.", "dec1.1.")) and (
            "conv2" in k or ".se." in k
        ):
            sd[k].zero_()
    student.load_state_dict(sd)
    return copied


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Distillation DAgger Net2Net vers ResNetActorCriticV2 V3"
    )
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/snake-v3-distill"))
    ap.add_argument("--updates", type=int, default=80)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--depths", default="2,2,3,2,2")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=40)
    args = ap.parse_args()

    depths = [int(x) for x in args.depths.split(",")]
    dev = resolve_device("cuda")
    torch.manual_seed(2027)

    teacher_snk = read_snk(args.teacher)
    teacher, _ = teacher_snk.build(dev)
    if dev.type == "cuda":
        teacher.to(memory_format=torch.channels_last)
    teacher.eval()

    student = ResNetActorCriticV2(
        channels=args.channels,
        dilations=depths,
        hidden=args.hidden,
        se_every=1,
    ).to(dev)
    copied = _init_net2net(student, teacher_snk.weights)
    if dev.type == "cuda":
        student.to(memory_format=torch.channels_last)

    n_params = sum(p.numel() for p in student.parameters())
    print(
        f"Student V3 : {n_params:,} params (ch={args.channels}, depths={depths}, "
        f"hidden={args.hidden}), Net2Net={copied}/{len(student.state_dict())} tenseurs"
    )

    num_envs = 512
    rollout_steps = 32
    env = VecSnakeEnv(
        num_envs,
        24,
        seed=2027,
        device=dev,
        size_range=(5, 24),
        square=False,
        square_prob=0.35,
        random_start=True,
        start_length=(1, 5),
        starve_factor=2,
    )
    env.enable_replay(capacity=4096, prob=0.40, fail_lookback=24)
    enc = BoardEncoderV2(max_size=24, device=dev)
    eval_enc = BoardEncoderV2(max_size=None, device=dev)

    lr_max, lr_min = 3.0e-4, 1.0e-5
    opt = torch.optim.AdamW(student.parameters(), lr=lr_max, weight_decay=1e-4)
    mb_size = 1024
    total_batch = num_envs * rollout_steps

    best_wr = -1.0
    t_start = time.perf_counter()
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.no_grad()
    )

    for u in range(1, args.updates + 1):
        frac = (u - 1) / max(1, args.updates - 1)
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr

        beta = max(0.2, 1.0 - (u - 1) / max(1.0, args.updates * 0.6))

        obs_buf = torch.empty(
            (rollout_steps, num_envs, 12, 26, 26), dtype=torch.bfloat16, device=dev
        )
        sc_buf = torch.empty((rollout_steps, num_envs, 9), dtype=torch.float32, device=dev)
        tp_buf = torch.empty((rollout_steps, num_envs, 3), dtype=torch.float32, device=dev)
        tv_buf = torch.empty((rollout_steps, num_envs), dtype=torch.float32, device=dev)

        student.eval()
        with torch.inference_mode():
            for t in range(rollout_steps):
                obs, sc = enc.encode(env.board())
                obs_in = obs.to(memory_format=torch.channels_last) if dev.type == "cuda" else obs
                with amp_ctx:
                    t_logits, t_val = teacher(obs_in, sc)
                    s_logits, _ = student(obs_in, sc)
                t_probs = torch.softmax(t_logits.float(), dim=1)
                obs_buf[t] = obs.to(torch.bfloat16)
                sc_buf[t] = sc
                tp_buf[t] = t_probs
                tv_buf[t] = t_val.float()

                t_act = t_probs.argmax(1)
                s_lf = s_logits.float()
                s_greedy = s_lf.argmax(1)
                s_noisy = torch.multinomial(torch.softmax(s_lf / 0.2, dim=1), 1).squeeze(1)
                use_noisy = torch.rand(num_envs, device=dev) < 0.10
                s_act = torch.where(use_noisy, s_noisy, s_greedy)
                use_teacher = torch.rand(num_envs, device=dev) < beta
                act = torch.where(use_teacher, t_act, s_act)
                env.step(act)

        env.capture(max_new=64, min_fill=0.40, fill_power=1.0)

        b_obs = obs_buf.reshape(total_batch, 12, 26, 26)
        b_sc = sc_buf.reshape(total_batch, 9)
        b_tp = tp_buf.reshape(total_batch, 3)
        b_tv = tv_buf.reshape(total_batch)

        student.train()
        kl_sum = 0.0
        vl_sum = 0.0
        agree_sum = 0.0
        n_mb = 0
        for _ in range(4):
            perm = torch.randperm(total_batch, device=dev)
            for i in range(0, total_batch, mb_size):
                idx = perm[i : i + mb_size]
                mb_obs = b_obs[idx].float()
                if dev.type == "cuda":
                    mb_obs = mb_obs.to(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    s_logits, s_val = student(mb_obs, b_sc[idx])
                s_lf = s_logits.float()
                kl = F.kl_div(
                    F.log_softmax(s_lf, dim=1),
                    b_tp[idx],
                    reduction="batchmean",
                )
                vl = F.smooth_l1_loss(s_val.float(), b_tv[idx], beta=2.0)
                loss = kl + 0.5 * vl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
                kl_sum += float(kl.detach())
                vl_sum += float(vl.detach())
                agree_sum += float((s_lf.argmax(1) == b_tp[idx].argmax(1)).float().mean())
                n_mb += 1

        if u % 10 == 0 or u == 1:
            dt = time.perf_counter() - t_start
            print(
                f"u={u:3d}/{args.updates} beta={beta:.2f} lr={lr:.2e} "
                f"kl={kl_sum/n_mb:.4f} vl={vl_sum/n_mb:.4f} "
                f"agree={agree_sum/n_mb*100:.2f}% ({dt:.0f}s)"
            )

        if u % args.eval_every == 0 or u == args.updates:
            student.eval()
            res = evaluate(
                student,
                eval_enc,
                EVAL_14_SIZES,
                episodes=50,
                device=dev,
                starve_factor=2,
                max_steps=30000,
                amp=(dev.type == "cuda"),
            )
            wr = float(res["win_rate"])
            per = {k: round(v["win_rate"] * 100) for k, v in res["per_size"].items()}
            print(f"  EVAL u={u:3d} : {wr*100:.2f}%  {per}")
            _save_student(
                args.out_dir / "checkpoints" / "last.snk",
                student,
                args.channels,
                depths,
                args.hidden,
                u,
                max(best_wr, wr),
            )
            if wr > best_wr:
                best_wr = wr
                _save_student(
                    args.out_dir / "checkpoints" / "best.snk",
                    student,
                    args.channels,
                    depths,
                    args.hidden,
                    u,
                    best_wr,
                )
                print(f"  -> nouveau best.snk ({best_wr*100:.2f}%)")


if __name__ == "__main__":
    main()
