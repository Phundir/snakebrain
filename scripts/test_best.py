"""Teste un modèle .snk sur quelques tailles carrées et affiche chaque partie.

Usage (faim désactivée par défaut, --starve pour la remettre) :
    uv run python scripts/test_best.py                       # best.snk, 6/13/21, 10 parties
    uv run python scripts/test_best.py --sizes 6,13,21 --runs 10 --seed 1
    uv run python scripts/test_best.py runs/snake-square/checkpoints/last.snk
"""

import argparse
import random
import time

import torch

from snakebrain.env.vec_env import CAUSE_LABELS, CAUSE_WIN, VecSnakeEnv
from snakebrain.model.snk_format import read_snk
from snakebrain.train.ppo import resolve_device

DEFAULT_MODEL = "runs/snake-square/checkpoints/best.snk"
DEATHS = {"wall": "mur", "self": "s'est mordu", "starve": "faim"}
NO_STARVE_FACTOR = 10**6  # faim désactivée : limite « infinie »
LOOP_FACTOR = 20  # sans faim : arrêt si aucune pomme pendant 20 × cases coups
LOOP = -2


@torch.inference_mode()
def play(
    model: str, size: int, runs: int, seed: int, device: torch.device, starve: bool
) -> list[dict]:
    snk = read_snk(model)
    net, enc = snk.build(device)
    net.eval()
    fixed = [(size, size)] * runs
    env = VecSnakeEnv(
        runs,
        enc.max_size if enc.max_size is not None else size,
        seed=seed,
        device=device,
        fixed_sizes=fixed,
        starve_factor=2 if starve else NO_STARVE_FACTOR,
    )
    loop_cap = LOOP_FACTOR * size * size
    done = torch.zeros(runs, dtype=torch.bool, device=device)
    length = torch.zeros(runs, dtype=torch.int64, device=device)
    cause = torch.full((runs,), -1, dtype=torch.int64, device=device)
    steps = torch.zeros(runs, dtype=torch.int64, device=device)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
    for t in range(1, (LOOP_FACTOR + 1) * (size * size) ** 2 + 1):
        obs, sc = enc.encode(env.board())
        with amp:
            logits, _ = net(obs, sc)
        info = env.step(logits.float().argmax(1))
        new = info.done & ~done
        length = torch.where(new, info.length, length)
        cause = torch.where(new, info.death_cause, cause)
        steps = torch.where(new, t, steps)
        done |= info.done
        if not starve:  # serpent qui tourne en rond sans jamais manger : partie arrêtée
            looping = ~done & (env.steps_since_food > loop_cap)
            length = torch.where(looping, env.length, length)
            cause = torch.where(looping, LOOP, cause)
            steps = torch.where(looping, t, steps)
            done |= looping
        if t % 64 == 0 and bool(done.all()):
            break
    return [
        {"length": int(n), "cause": int(c), "steps": int(s)}
        for n, c, s in zip(length.tolist(), cause.tolist(), steps.tolist(), strict=True)
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Tester un modèle SnakeBrain")
    ap.add_argument("model", nargs="?", default=DEFAULT_MODEL)
    ap.add_argument("--sizes", default="6,13,21")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--seed", type=int, help="graine (par défaut : nouvelle à chaque lancement)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--starve", action="store_true", help="activer la mort de faim (désactivée)")
    args = ap.parse_args()

    device = resolve_device(args.device)
    seed = args.seed if args.seed is not None else random.randrange(1 << 30)
    sizes = [int(s) for s in args.sizes.split(",")]
    print(f"modèle {args.model}  —  {args.runs} parties par taille  —  graine {seed}  —  {device}")
    print("faim : " + ("activée" if args.starve else "désactivée"))
    print()

    summary = []
    for size in sizes:
        t0 = time.perf_counter()
        results = play(args.model, size, args.runs, seed + size, device, args.starve)
        cells = size * size
        wins = sum(r["cause"] == CAUSE_WIN for r in results)
        print(f"── {size}×{size} ({cells} cases) " + "─" * 40)
        for i, r in enumerate(results, 1):
            if r["cause"] == CAUSE_WIN:
                verdict = "✔ VICTOIRE"
            elif r["cause"] == LOOP:
                verdict = f"✘ boucle sans manger, {cells - r['length']} cases libres"
            elif r["cause"] < 0:
                verdict = "✘ pas finie"
            else:
                label = CAUSE_LABELS[r["cause"]]
                verdict = f"✘ {DEATHS.get(label, label)}, {cells - r['length']} cases libres"
            print(
                f"  partie {i:>2} : {verdict:<42} longueur {r['length']:>3}/{cells}"
                f"  ({r['length'] / cells:5.1%})  {r['steps']:>6} coups"
            )
        print(f"  → {wins}/{args.runs} réussies   ({time.perf_counter() - t0:.1f} s)\n")
        summary.append((size, wins))

    print("Résumé : " + "   ".join(f"{s}×{s} : {w}/{args.runs}" for s, w in summary))


if __name__ == "__main__":
    main()
