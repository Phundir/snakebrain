"""Configuration d'entraînement (YAML validé par pydantic au démarrage)."""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from snakebrain.train.rewards import RewardConfig


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EnvConfig(_Strict):
    num_envs: int = Field(1024, ge=1)
    max_size: int = Field(20, ge=5)
    encoder: Literal["egocentric_v1", "board_v2"] = "egocentric_v1"
    starve_limit_factor: int = Field(2, ge=1)
    square: bool = False  # grilles carrées uniquement (entraînement, validation, vue live)
    # Généralisation à d'autres Snake : départ quelconque, faim invisible pour le modèle
    random_start: bool = False  # position, direction et longueur de départ aléatoires
    start_length: tuple[int, int] = (3, 3)  # longueur de départ (min, max) si random_start
    square_prob: float = Field(0.0, ge=0.0, le=1.0)  # part de grilles carrées (si non square)
    observe_hunger: bool = True  # False : le modèle ne voit jamais le compteur de faim
    # Rejeu d'états avancés : une fraction des nouvelles parties repart d'une position
    # mémorisée en cours de partie (remplissage ≥ replay_min_fill). 0 = désactivé.
    replay_prob: float = Field(0.0, ge=0.0, lt=1.0)
    replay_min_fill: float = Field(0.5, gt=0.0, lt=1.0)
    replay_capacity: int = Field(8192, ge=1)
    replay_capture: int = Field(256, ge=0)  # états mémorisés par rollout
    replay_fill_power: float = Field(0.0, ge=0.0)  # tirage ∝ remplissage^p (0 = uniforme)
    replay_fail_lookback: int = Field(0, ge=0)  # rejouer la position ~N–2N pas avant une défaite


class NetworkConfig(_Strict):
    arch: Literal["cnn_ac_v1", "resnet_ac_v2"] = "cnn_ac_v1"
    conv: list[int] = [32, 64, 64, 128]
    channels: int = Field(64, ge=16)
    dilations: list[int] = [2, 2, 3, 1, 2]
    se_every: int = Field(1, ge=0)
    hidden: int = 512


class PPOConfig(_Strict):
    rollout_steps: int = Field(128, ge=1)
    epochs: int = Field(4, ge=1)
    minibatch_size: int = Field(8192, ge=1)
    lr: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    kl_ref_coef: float = Field(0.0, ge=0.0)
    max_grad_norm: float = 0.5
    total_steps: int = Field(200_000_000, ge=1)
    amp: bool = True  # bf16 autocast sur CUDA
    compile: bool = False  # torch.compile sur CUDA (fusionne les noyaux ResNet)


class CurriculumConfig(_Strict):
    start: tuple[int, int] = (6, 8)
    end: tuple[int, int] = (5, 20)
    promote_when_fill_ratio: float = 0.5
    window: int = 200
    step: int = 2
    # Tirage adaptatif : chaque taille est tirée en proportion de son taux d'échec récent
    # (1 − victoires, moyenne glissante), avec un plancher pour ne pas oublier les acquis.
    adaptive: bool = False
    adaptive_floor: float = Field(0.05, ge=0.0, le=1.0)
    adaptive_ema: float = Field(0.02, gt=0.0, le=1.0)


class LoggingConfig(_Strict):
    checkpoint_every_updates: int = Field(50, ge=1)
    eval_every_updates: int = Field(25, ge=1)
    eval_sizes: list[int | tuple[int, int]] = [8, 12, 16, 20]  # 12 = 12×12, [17, 15] = 17×15
    eval_episodes: int = Field(32, ge=1)
    eval_max_steps: int = Field(5000, ge=10)
    # critère de best.snk : score moyen ou taux de victoire moyen (toutes tailles d'éval)
    best_by: Literal["mean", "win_rate"] = "mean"


class LiveConfig(_Strict):
    enabled: bool = True
    port: int = 8765
    spectator_envs: int = 6
    console_games: int = Field(4, ge=1, le=16)
    console_fps: float = Field(12.0, gt=0)


class StopConfig(_Strict):
    """Arrêt automatique : sur `win_streak` parties gloutonnes de validation (tailles
    aléatoires dans `sizes`, rectangulaires comprises), au moins `min_win_rate` doivent être
    gagnées (grille remplie à 100 %). 1.0 = toutes, d'affilée. win_streak 0 = désactivé."""

    win_streak: int = Field(150, ge=0)  # nombre de parties de validation
    min_win_rate: float = Field(1.0, gt=0.0, le=1.0)
    sizes: tuple[int, int] | None = None  # défaut : (5, env.max_size)

    @property
    def max_losses(self) -> int:
        return int(self.win_streak * (1.0 - self.min_win_rate) + 1e-9)


class TrainConfig(_Strict):
    name: str = "snake-ppo-v1"
    seed: int = 42
    device: str = "cuda"
    gpu_duty: float = Field(1.0, gt=0.0, le=1.0)  # part du temps où le GPU calcule (départ)
    gpu_max_util: float | None = Field(None, gt=0.0, le=100.0)  # % GPU total visé (auto)
    gpu_max_vram_gb: float | None = Field(None, gt=0.0)  # mémoire GPU max de l'entraînement
    env: EnvConfig = EnvConfig()
    network: NetworkConfig = NetworkConfig()
    ppo: PPOConfig = PPOConfig()
    rewards: RewardConfig = RewardConfig()
    curriculum: CurriculumConfig = CurriculumConfig()
    logging: LoggingConfig = LoggingConfig()
    live: LiveConfig = LiveConfig()
    stop: StopConfig = StopConfig()

    @property
    def stop_sizes(self) -> tuple[int, int]:
        return self.stop.sizes or (5, self.env.max_size)

    @model_validator(mode="after")
    def _check_sizes(self) -> "TrainConfig":
        m = self.env.max_size
        for lo, hi in (self.curriculum.start, self.curriculum.end):
            if not (5 <= lo <= hi <= m):
                raise ValueError(f"curriculum {lo}–{hi} hors de [5, max_size={m}]")
        lo, hi = self.stop_sizes
        if not (5 <= lo <= hi <= m):
            raise ValueError(f"stop.sizes {lo}–{hi} hors de [5, {m}]")
        for s in self.logging.eval_sizes:
            w, h = (s, s) if isinstance(s, int) else s
            if not (5 <= w <= m and 5 <= h <= m):
                raise ValueError(f"taille d'éval {s} hors de [5, {m}]")
        return self


def load_config(path: str | Path) -> TrainConfig:
    data: Any = yaml.safe_load(Path(path).read_text()) or {}
    return TrainConfig.model_validate(data)


def dump_config(cfg: TrainConfig, path: str | Path) -> None:
    Path(path).write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
    )
