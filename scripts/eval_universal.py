"""Évaluation universelle d'un modèle `.snk` : grilles paires, impaires, rectangulaires,
tailles Google Snake (10×9, 17×15, 24×21), hors-distribution (28×28, 30×20),
départ aléatoire (longueur 1–5), avec et sans faim, plus latence CPU.

Usage :
    uv run python scripts/eval_universal.py runs/snake-v2/checkpoints/best.snk
    uv run python scripts/eval_universal.py runs/snake-v2/checkpoints/best.snk --no-starve --ood
"""

import argparse
import time

import torch

from snakebrain.env.vec_env import CAUSE_LABELS, CAUSE_WIN, VecSnakeEnv
from snakebrain.model.snk_format import read_snk
from snakebrain.train.ppo import resolve_device

DEFAULT_SIZES: list[tuple[int, int]] = [
    (5, 5),
    (6, 6),
    (7, 7),
    (10, 9),
    (11, 11),
    (13, 13),
    (15, 15),
    (16, 16),
    (17, 15),
    (19, 19),
    (20, 20),
    (21, 21),
    (24, 21),
    (24, 24),
]
OOD_SIZES: list[tuple[int, int]] = [(28, 28), (30, 20)]
NO_STARVE_FACTOR = 10**6
LOOP_FACTOR = 10


@torch.inference_mode()
def eval_size(
    net: torch.nn.Module,
    enc: object,
    w: int,
    h: int,
    episodes: int,
    *,
    device: torch.device,
    seed: int,
    starve: bool,
    random_start: bool,
    max_steps: int,
    temperature: float = 0.0,
) -> dict[str, object]:
    max_s = getattr(enc, "max_size", None)
    env_max = max_s if max_s is not None else max(w, h)
    env = VecSnakeEnv(
        episodes,
        env_max,
        seed=seed,
        device=device,
        fixed_sizes=[(w, h)] * episodes,
        starve_factor=2 if starve else NO_STARVE_FACTOR,
        random_start=random_start,
        start_length=(1, 5) if random_start else (3, 3),
    )
    loop_cap = LOOP_FACTOR * w * h
    done = torch.zeros(episodes, dtype=torch.bool, device=device)
    length = torch.zeros(episodes, dtype=torch.int64, device=device)
    cause = torch.full((episodes,), -1, dtype=torch.int64, device=device)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
    nhwc = device.type == "cuda"
    active: torch.Tensor | None = None
    actions = torch.ones(episodes, dtype=torch.int64, device=device)
    for step in range(max_steps):
        obs, sc = enc.encode(env.board())  # type: ignore[attr-defined]
        if active is not None:
            obs_in, sc_in = obs[active], sc[active]
        else:
            obs_in, sc_in = obs, sc
        if nhwc:
            obs_in = obs_in.to(memory_format=torch.channels_last)
        with ctx:
            logits, _ = net(obs_in, sc_in)
        lf = logits.float()
        if temperature > 0:
            chosen = torch.multinomial(torch.softmax(lf / temperature, 1), 1).squeeze(1)
        else:
            chosen = lf.argmax(1)
        if active is not None:
            actions[active] = chosen
            step_act = actions
        else:
            step_act = chosen
        info = env.step(step_act)
        new = info.done & ~done
        length = torch.where(new, info.length, length)
        cause = torch.where(new, info.death_cause, cause)
        done |= info.done
        if not starve:
            looping = ~done & (env.steps_since_food > loop_cap)
            length = torch.where(looping, env.length, length)
            cause = torch.where(looping, -2, cause)
            done |= looping
        if step % 64 == 63:
            rem = (~done).nonzero(as_tuple=True)[0]
            if rem.numel() == 0:
                break
            active = rem if rem.numel() < episodes else None
    length = torch.where(done, length, env.length)
    cl = cause.tolist()
    ll = length.tolist()
    area = w * h
    deaths = {k: 0.0 for k in (*CAUSE_LABELS[1:], "loop", "timeout")}
    for c in cl:
        key = "loop" if c == -2 else ("timeout" if c < 0 else CAUSE_LABELS[c])
        deaths[key] += 1 / episodes
    return {
        "fill": sum(x / area for x in ll) / episodes,
        "win_rate": sum(1 for c in cl if c == CAUSE_WIN) / episodes,
        "deaths": deaths,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Évaluation universelle d'un modèle SnakeBrain")
    ap.add_argument("model")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--no-starve", action="store_true", help="désactiver la faim (mode Google Snake)"
    )
    ap.add_argument("--random-start", action="store_true", help="départ aléatoire longueur 1–5")
    ap.add_argument(
        "--ood", action="store_true", help="inclure tailles hors-distribution (28×28, 30×20)"
    )
    ap.add_argument("--max-steps", type=int, default=40000)
    ap.add_argument(
        "--temperature", type=float, default=0.0, help="0 = glouton, >0 = échantillonnage"
    )
    ap.add_argument("--sizes", default="", help="ex. 5x5,7x7,21x21 (défaut : toutes)")
    args = ap.parse_args()

    device = resolve_device(args.device)
    snk = read_snk(args.model)
    net, enc = snk.build(device)
    if device.type == "cuda":
        net.to(memory_format=torch.channels_last)
    net.eval()

    sizes = [
        (w, h)
        for w, h in DEFAULT_SIZES
        if snk.max_size is None or (w <= snk.max_size and h <= snk.max_size)
    ]
    if args.ood and snk.max_size is None:
        sizes += OOD_SIZES
    if args.sizes:
        sizes = [
            (int(a), int(b)) for a, b in (s.lower().split("x") for s in args.sizes.split(","))
        ]
    torch.manual_seed(args.seed)

    print(
        f"Modèle : {args.model}  (arch={snk.manifest['network']['id']}, "
        f"enc={snk.manifest['encoder']['id']}, max_size={snk.max_size or '∞'})"
    )
    print(
        f"Config : {args.episodes} parties/taille | faim={'NON' if args.no_starve else 'OUI'} | "
        f"départ={'aléatoire 1–5' if args.random_start else 'standard'}"
    )
    print(f"{'taille':>8} {'rempl.':>8} {'victoires':>10}  morts")
    print("-" * 64)
    win_rates: list[float] = []
    t0 = time.perf_counter()
    for i, (w, h) in enumerate(sizes):
        r = eval_size(
            net,
            enc,
            w,
            h,
            args.episodes,
            device=device,
            seed=args.seed + i * 997,
            starve=not args.no_starve,
            random_start=args.random_start,
            max_steps=args.max_steps,
            temperature=args.temperature,
        )
        wr = float(r["win_rate"])  # type: ignore[arg-type]
        fill = float(r["fill"])  # type: ignore[arg-type]
        deaths: dict[str, float] = r["deaths"]  # type: ignore[assignment]
        win_rates.append(wr)
        d_str = " ".join(f"{k}:{v:.0%}" for k, v in deaths.items() if v > 0)
        label = f"{w}×{h}"
        print(f"{label:>8} {fill:8.2%} {wr:10.1%}  {d_str}", flush=True)
    print("-" * 64)
    print(
        f"Moyenne ({len(sizes)} tailles) : {sum(win_rates) / len(win_rates):.2%} victoires"
        f"  | min : {min(win_rates):.1%}  ({time.perf_counter() - t0:.1f} s)"
    )


if __name__ == "__main__":
    main()
