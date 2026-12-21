"""Lancement / reprise d'un run, avec vue live console ou sortie texte."""

import random
import sys
import threading
import time
from pathlib import Path

import torch

from snakebrain.live.state import LiveState
from snakebrain.train.config import TrainConfig, dump_config, load_config
from snakebrain.train.ppo import Trainer, param_count, resolve_device


def prepare_run(
    *, config_path: Path | None, run_dir: Path, fresh: bool
) -> tuple[TrainConfig, bool]:
    """Retourne (config, reprise ?). Un run existant est toujours repris avec sa config."""
    state_file = run_dir / "state.json"
    if state_file.exists():
        if fresh:
            raise SystemExit(f"{run_dir} existe déjà : choisis un autre --run ou supprime-le")
        return load_config(run_dir / "config.yaml"), True
    if config_path is None:
        raise SystemExit(f"aucun run dans {run_dir} et pas de --config pour en créer un")
    cfg = load_config(config_path)
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, run_dir / "config.yaml")
    return cfg, False


def run_training(
    *,
    config_path: Path | None,
    run_dir: Path,
    fresh: bool = False,
    total_steps: int | None = None,
    device: str | None = None,
    ui: bool = True,
    games: int | None = None,
    fps: float | None = None,
    init_from: Path | None = None,
    init_only: tuple[str, ...] = (),
) -> int:
    cfg, resume = prepare_run(config_path=config_path, run_dir=run_dir, fresh=fresh)
    if total_steps is not None:
        cfg.ppo.total_steps = total_steps
    if device is not None:
        cfg.device = device
    if resolve_device(cfg.device).type != torch.device(cfg.device).type:
        print(f"⚠ {cfg.device} indisponible, entraînement sur CPU", file=sys.stderr)
    dump_config(cfg, run_dir / "config.yaml")

    print(f"{'Reprise' if resume else 'Nouveau run'} : {run_dir}")
    live = LiveState(run_dir.name, {}, cfg.ppo.total_steps, str(resolve_device(cfg.device)))
    if resume and init_from is not None:
        print("--init-from ignoré : le run existe déjà, il est repris tel quel")
        init_from = None
    trainer = Trainer(cfg, run_dir, live, resume=resume, init_from=init_from, init_only=init_only)
    live.manifest = trainer.manifest
    if trainer.global_step >= cfg.ppo.total_steps:
        print(
            f"déjà {trainer.global_step:,} pas ≥ total_steps ({cfg.ppo.total_steps:,}) : "
            f"utilise --total-steps pour continuer"
        )
        return 0
    print(
        f"réseau {param_count(trainer.net):,} paramètres, {cfg.env.num_envs} parties, "
        f"grilles max {cfg.env.max_size}×{cfg.env.max_size}"
    )

    stop = threading.Event()
    thread = threading.Thread(target=trainer.run, args=(stop,), name="trainer", daemon=True)
    use_ui = ui and sys.stdout.isatty() and sys.stdin.isatty()
    if trainer.device.type == "cuda":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    thread.start()
    try:
        if use_ui:
            _run_console(cfg, live, stop, games, fps)
        else:
            _run_plain(live, stop, trainer.update)
    except KeyboardInterrupt:
        stop.set()
    if thread.is_alive():
        print("arrêt : fin de l'update en cours puis sauvegarde…")
        stop.set()
        try:
            thread.join()
        except KeyboardInterrupt:
            print("interruption forcée : last.snk du dernier checkpoint conservé")
            return 130
    _print_summary(live, run_dir)
    return 1 if live.error else 0


def _run_console(
    cfg: TrainConfig,
    live: LiveState,
    stop: threading.Event,
    games: int | None,
    fps: float | None,
) -> None:
    from snakebrain.live.console import ConsoleViewer
    from snakebrain.model.encoder import BoardEncoderV2, EgocentricEncoderV1
    from snakebrain.model.network import CnnActorCriticV1, ResNetActorCriticV2
    from snakebrain.model.snk_format import Encoder

    enc: Encoder
    if cfg.env.encoder == BoardEncoderV2.id:
        enc = BoardEncoderV2(cfg.env.max_size, "cpu")
    else:
        enc = EgocentricEncoderV1(cfg.env.max_size, "cpu")
    if cfg.network.arch == ResNetActorCriticV2.id:
        net: torch.nn.Module = ResNetActorCriticV2(
            channels=cfg.network.channels,
            dilations=cfg.network.dilations,
            hidden=cfg.network.hidden,
            se_every=cfg.network.se_every,
        )
    else:
        net = CnnActorCriticV1(2 * cfg.env.max_size - 1, cfg.network.conv, cfg.network.hidden)

    def pick(rng: random.Random) -> tuple[int, int]:
        lo, hi = live.curriculum
        w = rng.randint(lo, hi)
        return w, w if cfg.env.square else rng.randint(lo, hi)

    viewer = ConsoleViewer(
        net,
        cfg.env.max_size,
        live=live,
        stop=stop,
        n_games=games or cfg.live.console_games,
        fps=fps or cfg.live.console_fps,
        greedy=True,
        size_picker=pick,
        starve_factor=cfg.env.starve_limit_factor,
        encoder=enc,
    )
    viewer.run()


def _run_plain(live: LiveState, stop: threading.Event, start_update: int) -> None:
    last_update = start_update
    seen: set[str] = set()
    while not live.finished:
        time.sleep(0.5)
        with live.lock:
            metrics = list(live.metrics)
            events = list(live.events)
        for m in metrics:
            if m["update"] <= last_update:
                continue
            last_update = m["update"]
            ms = m.get("mean_score")
            score = "  —  " if ms is None else f"{ms:6.2f}"
            gpu = ""
            if m.get("gpu_duty") is not None:
                util = m.get("gpu_util")
                gpu = f"  gpu {m['gpu_duty']:.0%} du temps" + (
                    "" if util is None else f" (total {util:.0f} %)"
                )
            print(
                f"update {m['update']:>5}  pas {m['global_step']:>12,}  {m['sps']:>8,.0f} pas/s"
                f"  score {score}  max {m.get('max_score')}  entropie {m['entropy']:.3f}"
                f"  grilles {m['curriculum']}{gpu}",
                flush=True,
            )
        for e in events:
            if e not in seen:
                seen.add(e)
                print(e, flush=True)


def _print_summary(live: LiveState, run_dir: Path) -> None:
    with live.lock:
        events = list(live.events)
        last = live.metrics[-1] if live.metrics else None
    for e in events[-4:]:
        print(e)
    if live.error:
        print(live.error, file=sys.stderr)
    if last:
        print(
            f"update {last['update']}, {last['global_step']:,} pas, "
            f"score moyen {last.get('mean_score')}"
        )
    print(f"checkpoints : {run_dir / 'checkpoints'}")
