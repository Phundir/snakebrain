"""Seul endroit où les récompenses sont calculées (valeurs : section `rewards` du YAML)."""

import torch
from pydantic import BaseModel, ConfigDict, field_validator
from torch import Tensor

from snakebrain.env.vec_env import CAUSE_SELF, CAUSE_STARVE, CAUSE_WALL, CAUSE_WIN, StepInfo


class RewardConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    eat: float = 1.0
    death: float = -1.0
    starve: float = -0.5
    win: float = 10.0
    step: float = 0.0
    shaping_distance: float = 0.0
    # Termes qui croissent avec le remplissage (fill = longueur / cases), 0 = désactivé :
    eat_fill_bonus: float = 0.0  # manger rapporte eat × (1 + eat_fill_bonus × fill)
    win_per_cell: float = 0.0  # victoire : win + win_per_cell × (largeur × hauteur)
    death_fill_penalty: float = 0.0  # mort (mur/corps) : death − death_fill_penalty × fill
    starve_fill_penalty: float = 0.0  # faim : starve − starve_fill_penalty × fill
    # Multiplie la récompense totale. Les avantages PPO sont normalisés, donc l'échelle ne
    # change pas la politique visée ; elle garde les valeurs du critique dans une plage saine.
    # Coup qui enferme le serpent (la tête ne peut plus rejoindre la queue) : pénalité
    # immédiate, au lieu d'attendre la mort qui arrive souvent des centaines de pas après.
    trap: float = 0.0  # 0 = désactivé (et non calculé)
    trap_fill_penalty: float = 0.0  # trap − trap_fill_penalty × fill
    scale: float = 1.0
    shaping_decay_steps: int = 0
    mask_suicide: bool = False

    @field_validator("mask_suicide")
    @classmethod
    def _no_mask(cls, v: bool) -> bool:
        if v:
            raise ValueError("mask_suicide n'est pas encore implémenté")
        return v


def shaping_coef(cfg: RewardConfig, global_step: int) -> float:
    if cfg.shaping_distance == 0.0:
        return 0.0
    if cfg.shaping_decay_steps <= 0:
        return cfg.shaping_distance
    return cfg.shaping_distance * max(0.0, 1.0 - global_step / cfg.shaping_decay_steps)


def compute_rewards(info: StepInfo, cfg: RewardConfig, global_step: int = 0) -> Tensor:
    cause = info.death_cause
    r = torch.full(info.ate.shape, cfg.step, dtype=torch.float32, device=info.ate.device)
    cells = (info.width * info.height).float()
    fill = info.length.float() / cells
    crash = ((cause == CAUSE_WALL) | (cause == CAUSE_SELF)).float()
    r = r + cfg.eat * (1.0 + cfg.eat_fill_bonus * fill) * info.ate.float()
    r = r + (cfg.death - cfg.death_fill_penalty * fill) * crash
    r = r + (cfg.starve - cfg.starve_fill_penalty * fill) * (cause == CAUSE_STARVE).float()
    r = r + (cfg.win + cfg.win_per_cell * cells) * (cause == CAUSE_WIN).float()
    if info.trapped is not None and (cfg.trap != 0.0 or cfg.trap_fill_penalty != 0.0):
        r = r + (cfg.trap - cfg.trap_fill_penalty * fill) * info.trapped.float()
    coef = shaping_coef(cfg, global_step)
    if coef != 0.0:
        r = r + coef * info.dist_delta
    return r * cfg.scale if cfg.scale != 1.0 else r
