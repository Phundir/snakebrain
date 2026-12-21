"""Greedy Model Soup : moyenne itérative de checkpoints `.snk` ne gardant que les gains."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from snakebrain.model.encoder import BoardEncoderV2
from snakebrain.model.network import ResNetActorCriticV2
from snakebrain.model.snk_format import read_snk, save_snk
from snakebrain.train.evaluate import EVAL_SEED, evaluate
from snakebrain.train.throttle import GpuThrottle

EVAL_SIZES: list[int | tuple[int, int]] = [
    5,
    6,
    7,
    (10, 9),
    11,
    13,
    15,
    16,
    (17, 15),
    19,
    20,
    21,
    (24, 21),
    24,
]


def _average_weights(paths: list[Path]) -> tuple[dict[str, object], dict[str, torch.Tensor], dict]:
    base = read_snk(paths[0])
    accum: dict[str, torch.Tensor] = {}
    dtypes: dict[str, torch.dtype] = {}
    for key, tensor in base.weights.items():
        dtypes[key] = tensor.dtype
        accum[key] = (
            tensor.detach().to(torch.float32).clone()
            if tensor.is_floating_point()
            else tensor.detach().clone()
        )
    for path in paths[1:]:
        snk = read_snk(path)
        for key, tensor in snk.weights.items():
            if tensor.is_floating_point():
                accum[key] += tensor.detach().to(torch.float32)
    n = float(len(paths))
    merged = {
        key: (val / n).to(dtypes[key]) if val.is_floating_point() else val
        for key, val in accum.items()
    }
    return base.manifest, merged, dict(base.training)


def _score_weights(
    manifest: dict[str, object],
    weights: dict[str, torch.Tensor],
    *,
    device: torch.device,
    episodes: int,
    seed: int,
    throttle: GpuThrottle,
) -> tuple[float, float]:
    net_cfg = manifest["network"]
    assert isinstance(net_cfg, dict)
    enc = BoardEncoderV2(None, device)
    net = ResNetActorCriticV2(
        channels=int(net_cfg["channels"]),
        dilations=list(net_cfg["dilations"]),
        hidden=int(net_cfg["hidden"]),
        in_channels=enc.n_channels,
        n_scalars=enc.n_scalars,
        se_every=int(net_cfg.get("se_every", 1)),
    )
    net.load_state_dict(weights)
    net.eval()
    if device.type == "cuda":
        net.to(device, memory_format=torch.channels_last)
    else:
        net.to(device)
    throttle.reset()
    res = evaluate(
        net,
        enc,
        EVAL_SIZES,
        episodes,
        device=device,
        max_steps=30000,
        amp=(device.type == "cuda"),
        seed=seed,
        tick=throttle.tick,
    )
    per = res["per_size"]
    mean_fill = sum(v["fill"] for v in per.values()) / len(per)
    return float(res["win_rate"]), float(mean_fill)


def main() -> None:
    parser = argparse.ArgumentParser(description="Construit un Greedy Model Soup de .snk.")
    parser.add_argument("output", type=Path, help="Chemin du fichier .snk de sortie")
    parser.add_argument("inputs", type=Path, nargs="+", help="Checkpoints .snk candidats")
    parser.add_argument("--episodes", type=int, default=50, help="Parties par taille")
    parser.add_argument("--seed", type=int, default=EVAL_SEED, help="Graine d'évaluation")
    parser.add_argument("--gpu-max-util", type=float, default=80.0, help="Plafond GPU (%)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    throttle = GpuThrottle(0.75, device, args.gpu_max_util)
    try:
        selected = [args.inputs[0]]
        manifest, weights, training = _average_weights(selected)
        best_score = _score_weights(
            manifest,
            weights,
            device=device,
            episodes=args.episodes,
            seed=args.seed,
            throttle=throttle,
        )
        print(
            f"[init] {args.inputs[0]} -> win={best_score[0]:.4%}, fill={best_score[1]:.4%}",
            flush=True,
        )

        for cand in args.inputs[1:]:
            trial = [*selected, cand]
            m, w, t = _average_weights(trial)
            score = _score_weights(
                m,
                w,
                device=device,
                episodes=args.episodes,
                seed=args.seed,
                throttle=throttle,
            )
            keep = score > best_score
            tag = "GARDÉ" if keep else "rejeté"
            print(
                f"[{tag}] +{cand} ({len(trial)}) -> win={score[0]:.4%}, fill={score[1]:.4%}",
                flush=True,
            )
            if keep:
                selected = trial
                best_score = score
                manifest, weights, training = m, w, t

        training["soup_sources"] = [str(p) for p in selected]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_snk(args.output, manifest, weights, training)
        print(
            f"Greedy soup écrit : {args.output} ({len(selected)} checkpoints, "
            f"win={best_score[0]:.4%}, fill={best_score[1]:.4%})"
        )
    finally:
        throttle.close()


if __name__ == "__main__":
    main()
