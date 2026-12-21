"""Commande `snakebrain`."""

import argparse
import contextlib
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from snakebrain import __version__

FOREVER_STEPS = 10**15


def _dim(key: str) -> str:
    """Clé d'éval ("12" ou "17x15") → "12×12" / "17×15"."""
    return key.replace("x", "×") if "x" in key else f"{key}×{key}"


def _cmd_debug_play(args: argparse.Namespace) -> int:
    from snakebrain.debug_play import run_debug_play

    if min(args.width, args.height) < 5:
        print("taille minimale : 5×5", file=sys.stderr)
        return 2
    if not sys.stdin.isatty():
        print("debug-play nécessite un terminal interactif", file=sys.stderr)
        return 2
    run_debug_play(args.width, args.height, args.seed, args.fps, args.turn)
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    # avant toute allocation CUDA : limite la fragmentation (utile avec gpu_max_vram_gb)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if not os.access(Path.home(), os.W_OK):
        os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/inductor_cache")
    from snakebrain.train.runner import run_training

    if args.resume is not None:
        run_dir, config = Path(args.resume), None
        if not (run_dir / "state.json").exists():
            print(f"aucun run à reprendre dans {run_dir}", file=sys.stderr)
            return 2
    else:
        run_dir, config = Path(args.runs_dir) / args.run, Path(args.config)
    return run_training(
        config_path=config,
        run_dir=run_dir,
        fresh=args.fresh,
        total_steps=FOREVER_STEPS if args.forever else args.total_steps,
        init_from=Path(args.init_from) if args.init_from else None,
        init_only=tuple(x for x in (args.init_only or "").split(",") if x),
        device=args.device,
        ui=not args.no_ui,
        games=args.games,
        fps=args.fps,
    )


def _cmd_play(args: argparse.Namespace) -> int:
    import random

    from snakebrain.live.console import ConsoleViewer
    from snakebrain.model.snk_format import read_snk

    snk = read_snk(args.model)
    net, encoder = snk.build("cpu")
    m = snk.max_size
    trained_max = int(snk.training.get("config", {}).get("env", {}).get("max_size", 24))
    if (args.width is None) != (args.height is None):
        print("donner --width et --height ensemble", file=sys.stderr)
        return 2
    if args.width is not None and (
        args.width < 5 or args.height < 5 or (m is not None and (args.width > m or args.height > m))
    ):
        hi_s = "∞" if m is None else str(m)
        print(f"grid_out_of_range : ce modèle accepte 5 à {hi_s}", file=sys.stderr)
        return 2
    if not sys.stdin.isatty():
        print("play nécessite un terminal interactif", file=sys.stderr)
        return 2

    hi_pick = m if m is not None else trained_max

    def pick(rng: random.Random) -> tuple[int, int]:
        if args.width is not None:
            return args.width, args.height
        return rng.randint(5, hi_pick), rng.randint(5, hi_pick)

    tr = snk.training
    ev = tr.get("last_eval") or {}
    info = {
        "modèle": f"{snk.manifest['name']}  ({args.model})",
        "entraîné": f"{tr.get('global_step', 0):,} pas, update {tr.get('update', '?')}",
        "faim": "activée (règle d'entraînement)" if args.starve else "désactivée",
        "grilles": f"5 à {'∞' if m is None else m}"
        + (f"  (jouées : {args.width}×{args.height})" if args.width else "  (tailles aléatoires)"),
        "dernière éval": "  ".join(
            f"{_dim(k)} {v['mean']:.1f}" for k, v in ev.get("per_size", {}).items()
        )
        or "—",
    }
    ConsoleViewer(
        net,
        hi_pick,
        live=None,
        stop=None,
        n_games=args.games,
        fps=args.fps,
        greedy=not args.sample,
        size_picker=pick,
        starve_factor=2 if args.starve else 0,
        title="SnakeBrain",
        info=info,
        encoder=encoder,
    ).run()
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from snakebrain.model.snk_format import read_snk
    from snakebrain.train.evaluate import evaluate
    from snakebrain.train.ppo import resolve_device

    device = resolve_device(args.device)
    snk = read_snk(args.model)
    net, encoder = snk.build(device)
    if args.sizes in ("all", "tout"):
        hi = snk.max_size or int(snk.training.get("config", {}).get("env", {}).get("max_size", 24))
        sizes: list[int | tuple[int, ...]] = list(range(5, hi + 1))
    else:
        sizes = [
            tuple(int(v) for v in x.split("x")) if "x" in x else int(x)
            for x in args.sizes.split(",")
        ]
    res = evaluate(
        net,
        encoder,
        sizes,
        args.episodes,
        device=device,
        max_steps=args.max_steps,
        amp=device.type == "cuda",
    )
    print(f"{'taille':>7} {'moyen':>7} {'max':>5} {'rempl.':>7} {'victoires':>9}  morts")
    for k, v in res["per_size"].items():
        deaths = " ".join(f"{d}:{p:.0%}" for d, p in v["deaths"].items() if p)
        print(
            f"{_dim(k):>7} {v['mean']:7.2f} {v['max']:5d} {v['fill']:7.1%} "
            f"{v['win_rate']:9.1%}  {deaths}"
        )
    print(f"moyenne toutes tailles : {res['mean']:.2f}  victoires {res['win_rate']:.1%}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    from snakebrain.model.snk_format import read_snk

    snk = read_snk(args.model)
    n_params = sum(t.numel() for t in snk.weights.values())
    print(
        json.dumps(
            {"manifest": snk.manifest, "parameters": n_params, "training": snk.training},
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_bench_env(args: argparse.Namespace) -> int:
    import time

    import torch

    from snakebrain.env.vec_env import VecSnakeEnv
    from snakebrain.train.ppo import resolve_device

    device = resolve_device(args.device)
    env = VecSnakeEnv(args.envs, args.size, device=device, size_range=(5, args.size))
    actions = torch.randint(0, 3, (args.steps, args.envs), device=device)
    for t in range(20):
        env.step(actions[t])
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for t in range(args.steps):
        env.step(actions[t])
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(
        f"{device}: {args.envs} parties × {args.steps} pas en {dt:.2f} s → "
        f"{args.envs * args.steps / dt:,.0f} pas/s"
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from snakebrain.model.brain import SnakeBrain
    from snakebrain.protocol import serve_stdio, serve_ws

    brain = SnakeBrain.load(args.model, device=args.device)
    if args.stdio:
        serve_stdio(brain)
        return 0
    print(f"modèle {brain.manifest['name']} ({args.model}) sur {brain.device}", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        serve_ws(brain, args.host, args.ws)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="snakebrain", description="SnakeBrain")
    parser.add_argument("--version", action="version", version=f"snakebrain {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<commande>")

    p = sub.add_parser("train", help="lancer ou reprendre un entraînement (vue live console)")
    p.add_argument("--run", default="snake-v1", help="nom du run (dossier runs/<nom>)")
    p.add_argument(
        "--config",
        default="configs/default.yaml",
        help="config YAML (utilisée seulement pour un nouveau run)",
    )
    p.add_argument("--resume", metavar="RUN_DIR", help="reprendre le run de ce dossier")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--fresh", action="store_true", help="refuser de reprendre un run existant")
    p.add_argument("--total-steps", type=int, help="remplace ppo.total_steps (ex. prolonger)")
    p.add_argument(
        "--init-from",
        metavar="SNK",
        help="nouveau run : reprendre les poids compatibles de ce modèle",
    )
    p.add_argument(
        "--init-only",
        metavar="PRÉFIXES",
        help="avec --init-from : ne reprendre que ces couches (ex. conv)",
    )
    p.add_argument(
        "--forever",
        action="store_true",
        help="tourner jusqu'à l'arrêt manuel (lr constant, pas de fin prévue)",
    )
    p.add_argument("--device", help="cuda, cpu… (remplace la config)")
    p.add_argument("--no-ui", action="store_true", help="sortie texte au lieu de la vue live")
    p.add_argument("--games", type=int, help="nombre de parties affichées en direct")
    p.add_argument("--fps", type=float, help="vitesse des parties affichées (pas/s)")
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("play", help="regarder un modèle .snk jouer dans le terminal")
    p.add_argument("model")
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--games", type=int, default=4)
    p.add_argument("--fps", type=float, default=12.0)
    p.add_argument("--sample", action="store_true", help="échantillonner au lieu d'argmax")
    p.add_argument("--starve", action="store_true", help="activer la mort de faim (désactivée)")
    p.set_defaults(func=_cmd_play)

    p = sub.add_parser("eval", help="évaluation gloutonne d'un .snk")
    p.add_argument("model")
    p.add_argument("--sizes", default="8,12,16,20", help="liste (ex. 6,11,21) ou all")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--device", default="cuda")
    p.set_defaults(func=_cmd_eval)

    p = sub.add_parser("inspect", help="afficher le manifest et training.json d'un .snk")
    p.add_argument("model")
    p.set_defaults(func=_cmd_inspect)

    p = sub.add_parser("serve", help="servir un .snk en JSON (WebSocket ou stdio)")
    p.add_argument("model")
    p.add_argument("--ws", type=int, default=8766, metavar="PORT", help="port WebSocket (8766)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument(
        "--stdio", action="store_true", help="un message JSON par ligne sur stdin/stdout"
    )
    p.add_argument("--device", default="cpu", help="cpu (défaut, latence faible) ou cuda")
    p.set_defaults(func=_cmd_serve)

    p = sub.add_parser("bench-env", help="débit de l'environnement vectorisé seul")
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--size", type=int, default=20)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--device", default="cuda")
    p.set_defaults(func=_cmd_bench_env)

    p = sub.add_parser("debug-play", help="jouer au clavier dans le terminal (règles de référence)")
    p.add_argument("--width", type=int, default=12)
    p.add_argument("--height", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=float, default=7.0, help="pas par seconde (temps réel)")
    p.add_argument("--turn", action="store_true", help="tour par tour au lieu du temps réel")
    p.set_defaults(func=_cmd_debug_play)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    from snakebrain.errors import SnakeBrainError

    try:
        result: int = args.func(args)
    except SnakeBrainError as e:
        print(f"erreur {e.code} : {e.message}", file=sys.stderr)
        return 2
    return result


if __name__ == "__main__":
    raise SystemExit(main())
