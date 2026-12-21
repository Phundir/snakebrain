"""Évaluation gloutonne (argmax) sur des tailles fixes, entièrement vectorisée."""

import random
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Any

import torch
from torch import nn

from snakebrain.env.vec_env import CAUSE_LABELS, CAUSE_WIN, VecSnakeEnv
from snakebrain.model.snk_format import Encoder

EVAL_SEED = 20261125


EVAL_CHUNK = 512  # parties simulées en même temps (borne la mémoire GPU)


def _play_fixed(
    net: nn.Module,
    encoder: Encoder,
    fixed: list[tuple[int, int]],
    *,
    device: torch.device,
    starve_factor: int,
    max_steps: int,
    amp: bool,
    seed: int,
    tick: Callable[[], None] | None = None,
) -> tuple[list[int], list[int]]:
    """Joue une partie gloutonne par taille de `fixed` ; retourne (scores, causes, −1 = timeout)."""
    n = len(fixed)
    max_dim = max(max(w, h) for w, h in fixed)
    env_max = encoder.max_size if encoder.max_size is not None else max_dim
    env = VecSnakeEnv(
        n,
        env_max,
        seed=seed,
        device=device,
        fixed_sizes=fixed,
        starve_factor=starve_factor,
    )
    finished = torch.zeros(n, dtype=torch.bool, device=device)
    score = torch.zeros(n, dtype=torch.int64, device=device)
    cause = torch.full((n,), -1, dtype=torch.int64, device=device)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext()
    nhwc = device.type == "cuda"
    prev_bench = torch.backends.cudnn.benchmark
    if nhwc:
        torch.backends.cudnn.benchmark = False
    active: torch.Tensor | None = None
    actions = torch.ones(n, dtype=torch.int64, device=device)
    try:
        for step in range(max_steps):
            obs, sc = encoder.encode(env.board())
            if active is not None:
                obs_in = obs[active]
                sc_in = sc[active]
            else:
                obs_in, sc_in = obs, sc
            if nhwc:
                obs_in = obs_in.to(memory_format=torch.channels_last)
            with ctx:
                logits, _ = net(obs_in, sc_in)
            if active is not None:
                actions[active] = logits.float().argmax(1)
                step_act = actions
            else:
                step_act = logits.float().argmax(1)
            info = env.step(step_act)
            new = info.done & ~finished
            score = torch.where(new, info.score, score)
            cause = torch.where(new, info.death_cause, cause)
            finished |= info.done
            if tick is not None and step % 8 == 7:
                tick()
            if step % 64 == 63:
                rem = (~finished).nonzero(as_tuple=True)[0]
                if rem.numel() == 0:
                    break
                active = rem if rem.numel() < n else None
    finally:
        if nhwc:
            torch.backends.cudnn.benchmark = prev_bench
    score = torch.where(finished, score, env.length - 3)
    return score.tolist(), cause.tolist()


@torch.inference_mode()
def evaluate(
    net: nn.Module,
    encoder: Encoder,
    sizes: Sequence[int | Sequence[int]],
    episodes: int,
    *,
    device: torch.device,
    starve_factor: int = 2,
    max_steps: int = 5000,
    amp: bool = False,
    seed: int = EVAL_SEED,
    chunk: int = EVAL_CHUNK,
    tick: Callable[[], None] | None = None,
) -> dict[str, Any]:
    dims = [(s, s) if isinstance(s, int) else (int(s[0]), int(s[1])) for s in sizes]
    fixed = [d for d in dims for _ in range(episodes)]
    score_l: list[int] = []
    cause_l: list[int] = []
    for i in range(0, len(fixed), chunk):
        sl, cl = _play_fixed(
            net,
            encoder,
            fixed[i : i + chunk],
            device=device,
            starve_factor=starve_factor,
            max_steps=max_steps,
            amp=amp,
            seed=seed + i,
            tick=tick,
        )
        score_l += sl
        cause_l += cl

    per_size: dict[str, dict[str, Any]] = {}
    for k, (w, h) in enumerate(dims):
        sl = score_l[k * episodes : (k + 1) * episodes]
        cl = cause_l[k * episodes : (k + 1) * episodes]
        deaths = {label: 0.0 for label in (*CAUSE_LABELS[1:], "timeout")}
        for c in cl:
            deaths["timeout" if c < 0 else CAUSE_LABELS[c]] += 1 / episodes
        per_size[str(w) if w == h else f"{w}x{h}"] = {
            "mean": sum(sl) / episodes,
            "max": max(sl),
            "fill": sum((x + 3) / (w * h) for x in sl) / episodes,
            "win_rate": sum(1 for c in cl if c == CAUSE_WIN) / episodes,
            "deaths": deaths,
        }
    mean = sum(v["mean"] for v in per_size.values()) / len(per_size)
    win_rate = sum(v["win_rate"] for v in per_size.values()) / len(per_size)
    return {"per_size": per_size, "mean": mean, "win_rate": win_rate}


@torch.inference_mode()
def validate_win_streak(
    net: nn.Module,
    encoder: Encoder,
    n_games: int,
    size_range: tuple[int, int],
    *,
    device: torch.device,
    seed: int,
    starve_factor: int = 2,
    amp: bool = False,
    max_steps: int | None = None,
    max_losses: int = 0,
    square: bool = False,
    tick: Callable[[], None] | None = None,
) -> tuple[int, bool]:
    """Critère d'arrêt : `n_games` parties gloutonnes, tailles aléatoires dans `size_range`
    (rectangulaires comprises, sauf si `square`) ; au plus `max_losses` peuvent
    ne pas remplir la grille.

    S'arrête dès que le nombre de défaites dépasse `max_losses`.
    Retourne (victoires au moment de l'arrêt, réussite).
    """
    rng = random.Random(seed)
    lo, hi = size_range
    sizes = []
    for _ in range(n_games):
        w = rng.randint(lo, hi)
        sizes.append((w, w if square else rng.randint(lo, hi)))
    env_max = encoder.max_size if encoder.max_size is not None else hi
    env = VecSnakeEnv(
        n_games,
        env_max,
        seed=seed,
        device=device,
        fixed_sizes=sizes,
        starve_factor=starve_factor,
    )
    if max_steps is None:
        max_steps = (hi * hi) ** 2  # largement assez pour gagner, la faim borne chaque partie
    finished = torch.zeros(n_games, dtype=torch.bool, device=device)
    wins = torch.zeros((), dtype=torch.int64, device=device)
    losses = torch.zeros((), dtype=torch.int64, device=device)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext()
    nhwc = device.type == "cuda"
    prev_bench = torch.backends.cudnn.benchmark
    if nhwc:
        torch.backends.cudnn.benchmark = False
    active: torch.Tensor | None = None
    actions = torch.ones(n_games, dtype=torch.int64, device=device)
    try:
        for step in range(max_steps):
            obs, sc = encoder.encode(env.board())
            if active is not None:
                obs_in, sc_in = obs[active], sc[active]
            else:
                obs_in, sc_in = obs, sc
            if nhwc:
                obs_in = obs_in.to(memory_format=torch.channels_last)
            with ctx:
                logits, _ = net(obs_in, sc_in)
            if active is not None:
                actions[active] = logits.float().argmax(1)
                step_act = actions
            else:
                step_act = logits.float().argmax(1)
            info = env.step(step_act)
            new = info.done & ~finished
            won = new & (info.death_cause == CAUSE_WIN)
            wins += won.sum()
            losses += (new & ~won).sum()
            finished |= info.done
            if tick is not None and step % 8 == 7:
                tick()
            if step % 8 == 7:
                n_won, n_lost, all_done = torch.stack(
                    [wins, losses, finished.all().long()]
                ).tolist()
                if n_lost > max_losses:
                    return n_won, False
                if all_done:
                    return n_won, True
                if step % 64 == 63:
                    rem = (~finished).nonzero(as_tuple=True)[0]
                    active = rem if rem.numel() < n_games else None
    finally:
        if nhwc:
            torch.backends.cudnn.benchmark = prev_bench
    return int(wins), False
