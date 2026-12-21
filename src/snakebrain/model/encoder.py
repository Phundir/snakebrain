"""Encodeur `egocentric_v1` : état de jeu -> fenêtre égocentrée de taille fixe.

Fenêtre window × window (window = 2 × max_size − 1) centrée sur la tête et tournée
pour que la direction du serpent pointe vers le haut. Canaux : head, body_age,
food, wall. Scalaires : length_ratio, hunger_ratio, w_norm, h_norm.

Une seule implémentation vectorisée ; la version « unitaire » (état JSON ou partie
de référence) construit un `Board` de taille 1 et passe par le même code, ce qui
garantit des tenseurs identiques.
"""

from collections.abc import Sequence

import torch
from torch import Tensor

from snakebrain.env.actions import Direction
from snakebrain.env.reference import SnakeGame
from snakebrain.env.vec_env import Board

CHANNELS: tuple[str, ...] = ("head", "body_age", "food", "wall")
SCALARS: tuple[str, ...] = ("length_ratio", "hunger_ratio", "w_norm", "h_norm")

CHANNELS_V2: tuple[str, ...] = (
    "inside",
    "head",
    "tail",
    "body_mask",
    "body_age",
    "tail_soon",
    "next_dx",
    "next_dy",
    "prev_dx",
    "prev_dy",
    "food",
    "parity",
)
SCALARS_V2: tuple[str, ...] = (
    "fill_ratio",
    "free_cells_log",
    "is_odd_area",
    "food_parity",
    "food_dx_norm",
    "food_dy_norm",
    "w_inv",
    "h_inv",
    "aspect",
)


class EgocentricEncoderV1:
    id = "egocentric_v1"

    def __init__(self, max_size: int, device: str | torch.device = "cpu") -> None:
        self.max_size = max_size
        self.hide_hunger = False  # True : scalaire de faim toujours 0 (Snake sans faim)
        self.window = 2 * max_size - 1
        self.device = torch.device(device)
        r = max_size - 1
        coords = torch.arange(-r, r + 1)
        ey, ex = torch.meshgrid(coords, coords, indexing="ij")
        off_x, off_y = [], []
        x, y = ex, ey
        for _ in range(4):  # rotation horaire de 90° par direction (UP, RIGHT, DOWN, LEFT)
            off_x.append(x)
            off_y.append(y)
            x, y = -y, x
        self.off_x = torch.stack(off_x).to(self.device)  # [4, S, S]
        self.off_y = torch.stack(off_y).to(self.device)
        self._head = torch.zeros(self.window, self.window, device=self.device)
        self._head[r, r] = 1.0

    @property
    def n_channels(self) -> int:
        return len(CHANNELS)

    @property
    def n_scalars(self) -> int:
        return len(SCALARS)

    def manifest(self) -> dict[str, object]:
        return {
            "id": self.id,
            "window": self.window,
            "max_size": self.max_size,
            "channels": list(CHANNELS),
            "scalars": list(SCALARS),
        }

    def encode(self, b: Board) -> tuple[Tensor, Tensor]:
        """Retourne (obs float32 [N, 4, S, S], scalaires float32 [N, 4])."""
        n, m = b.grid.shape[0], b.grid.shape[-1]
        s = self.window
        ax = b.head_x[:, None, None] + self.off_x[b.direction]
        ay = b.head_y[:, None, None] + self.off_y[b.direction]
        inside = (
            (ax >= 0) & (ax < b.width[:, None, None]) & (ay >= 0) & (ay < b.height[:, None, None])
        )
        flat = ay.clamp(0, m - 1) * m + ax.clamp(0, m - 1)
        vals = b.grid.reshape(n, -1).gather(1, flat.reshape(n, -1)).reshape(n, s, s)
        body = torch.where(inside, vals, 0).float() / b.length[:, None, None].float()
        food = inside & (ax == b.food_x[:, None, None]) & (ay == b.food_y[:, None, None])
        obs = torch.stack(
            [self._head.expand(n, s, s), body, food.float(), (~inside).float()], dim=1
        )
        area = (b.width * b.height).float()
        scalars = torch.stack(
            [
                b.length.float() / area,
                b.steps_since_food.float() / b.starve_limit.float() * (not self.hide_hunger),
                b.width.float() / self.max_size,
                b.height.float() / self.max_size,
            ],
            dim=1,
        )
        return obs, scalars


class BoardEncoderV2:
    """Encodeur `board_v2` : plateau complet tourné tête-en-haut, taille arbitraire.

    Le plateau (W × H) est tourné de sorte que la direction du serpent pointe toujours
    vers le haut (−y), puis entouré d'un anneau de 1 case hors-plateau (`inside = 0`).
    Aucun plafond de taille figé : à l'inférence, fonctionne sur n'importe quelle grille ≥ 5×5.
    """

    id = "board_v2"
    tail_decay = 16.0

    def __init__(self, max_size: int | None = None, device: str | torch.device = "cpu") -> None:
        self.max_size = max_size
        self.hide_hunger = True
        self.window = (max_size + 2) if max_size is not None else 0
        self.device = torch.device(device)
        self._coord_cache: dict[int, tuple[Tensor, Tensor]] = {}

    @property
    def n_channels(self) -> int:
        return len(CHANNELS_V2)

    @property
    def n_scalars(self) -> int:
        return len(SCALARS_V2)

    def manifest(self) -> dict[str, object]:
        return {
            "id": self.id,
            "max_size": self.max_size,
            "channels": list(CHANNELS_V2),
            "scalars": list(SCALARS_V2),
        }

    def _coords(self, s: int, device: torch.device) -> tuple[Tensor, Tensor]:
        cached = self._coord_cache.get(s)
        if cached is not None and cached[0].device == device:
            return cached
        c = torch.arange(s, device=device, dtype=torch.int64) - 1
        ry, rx = torch.meshgrid(c, c, indexing="ij")
        pair = (rx[None], ry[None])
        self._coord_cache[s] = pair
        return pair

    def encode(self, b: Board) -> tuple[Tensor, Tensor]:
        """Retourne (obs float32 [N, 12, M+2, M+2], scalaires float32 [N, 9])."""
        n, m = b.grid.shape[0], b.grid.shape[-1]
        s = m + 2
        dev = b.grid.device
        rx, ry = self._coords(s, dev)

        w = b.width[:, None, None]
        h = b.height[:, None, None]
        d = b.direction[:, None, None]

        d0, d1, d2 = d == 0, d == 1, d == 2
        rw = torch.where(d0 | d2, w, h)
        rh = torch.where(d0 | d2, h, w)
        ax = torch.where(d0, rx, torch.where(d1, (w - 1) - ry, torch.where(d2, (w - 1) - rx, ry)))
        ay = torch.where(d0, ry, torch.where(d1, rx, torch.where(d2, (h - 1) - ry, (h - 1) - rx)))

        inside = (rx >= 0) & (rx < rw) & (ry >= 0) & (ry < rh)
        flat = ay.clamp(0, m - 1) * m + ax.clamp(0, m - 1)
        vals = b.grid.reshape(n, -1).gather(1, flat.reshape(n, -1)).reshape(n, s, s)
        vals = torch.where(inside, vals, 0)

        d_s = b.direction
        d0s, d1s, d2s = d_s == 0, d_s == 1, d_s == 2
        rw_s = torch.where(d0s | d2s, b.width, b.height)
        rh_s = torch.where(d0s | d2s, b.height, b.width)
        hx_r = torch.where(
            d0s,
            b.head_x,
            torch.where(
                d1s,
                b.head_y,
                torch.where(d2s, (b.width - 1) - b.head_x, (b.height - 1) - b.head_y),
            ),
        )
        hy_r = torch.where(
            d0s,
            b.head_y,
            torch.where(
                d1s,
                (b.width - 1) - b.head_x,
                torch.where(d2s, (b.height - 1) - b.head_y, b.head_x),
            ),
        )

        inside_f = inside.float()
        head_f = (inside & (rx == hx_r[:, None, None]) & (ry == hy_r[:, None, None])).float()
        tail_f = (vals == 1).float()
        occ = vals > 0
        body_mask_f = occ.float()
        length_f = b.length[:, None, None].float().clamp(min=1.0)
        body_age_f = vals.float() / length_f
        tail_soon_f = torch.where(
            occ, torch.exp(-(vals.float() - 1.0) / self.tail_decay), torch.zeros_like(body_age_f)
        )

        next_dx = torch.zeros(n, s, s, device=dev, dtype=torch.float32)
        next_dy = torch.zeros(n, s, s, device=dev, dtype=torch.float32)
        prev_dx = torch.zeros(n, s, s, device=dev, dtype=torch.float32)
        prev_dy = torch.zeros(n, s, s, device=dev, dtype=torch.float32)
        v = vals[:, 1:-1, 1:-1]
        v_up = vals[:, :-2, 1:-1]
        v_dn = vals[:, 2:, 1:-1]
        v_lt = vals[:, 1:-1, :-2]
        v_rt = vals[:, 1:-1, 2:]
        v_occ = v > 0
        v_has_prev = v > 1
        vp = v + 1
        vm = v - 1
        next_dx[:, 1:-1, 1:-1] = (v_occ & (v_rt == vp)).float() - (v_occ & (v_lt == vp)).float()
        next_dy[:, 1:-1, 1:-1] = (v_occ & (v_dn == vp)).float() - (v_occ & (v_up == vp)).float()
        prev_dx[:, 1:-1, 1:-1] = (v_has_prev & (v_rt == vm)).float() - (
            v_has_prev & (v_lt == vm)
        ).float()
        prev_dy[:, 1:-1, 1:-1] = (v_has_prev & (v_dn == vm)).float() - (
            v_has_prev & (v_up == vm)
        ).float()

        if b.food_grid is not None:
            fg = b.food_grid.reshape(n, -1).gather(1, flat.reshape(n, -1)).reshape(n, s, s)
            food_f = (inside & fg).float()
        else:
            food_f = (
                inside & (ax == b.food_x[:, None, None]) & (ay == b.food_y[:, None, None])
            ).float()

        parity_f = (
            inside & ((((rx - hx_r[:, None, None]) + (ry - hy_r[:, None, None])) & 1) == 1)
        ).float()

        obs = torch.stack(
            [
                inside_f,
                head_f,
                tail_f,
                body_mask_f,
                body_age_f,
                tail_soon_f,
                next_dx,
                next_dy,
                prev_dx,
                prev_dy,
                food_f,
                parity_f,
            ],
            dim=1,
        )

        area = (b.width * b.height).float()
        has_food = (b.food_x >= 0) & (b.food_y >= 0)
        fx_r = torch.where(
            d0s,
            b.food_x,
            torch.where(
                d1s,
                b.food_y,
                torch.where(d2s, (b.width - 1) - b.food_x, (b.height - 1) - b.food_y),
            ),
        )
        fy_r = torch.where(
            d0s,
            b.food_y,
            torch.where(
                d1s,
                (b.width - 1) - b.food_x,
                torch.where(d2s, (b.height - 1) - b.food_y, b.food_x),
            ),
        )
        fdx = torch.where(has_food, (fx_r - hx_r).float() / rw_s.float(), 0.0)
        fdy = torch.where(has_food, (fy_r - hy_r).float() / rh_s.float(), 0.0)
        fpar = torch.where(
            has_food, (((fx_r - hx_r).abs() + (fy_r - hy_r).abs()) & 1).float(), 0.0
        )
        free = (area - b.length.float()).clamp(min=0.0)
        rw_f, rh_f = rw_s.float(), rh_s.float()
        scalars = torch.stack(
            [
                b.length.float() / area,
                torch.log1p(free) / 6.0,
                ((b.width * b.height) & 1).float(),
                fpar,
                fdx,
                fdy,
                1.0 / rw_f,
                1.0 / rh_f,
                (rw_f - rh_f) / (rw_f + rh_f),
            ],
            dim=1,
        )
        return obs, scalars


def flip_board_v2(
    obs: Tensor, scalars: Tensor, actions: Tensor, mask: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Symétrie miroir gauche/droite sur un lot `board_v2` (selon `mask` bool [B])."""
    obs_f = obs.flip(-1)
    obs_f[:, 6] = -obs_f[:, 6]  # next_dx
    obs_f[:, 8] = -obs_f[:, 8]  # prev_dx
    sc_f = scalars.clone()
    sc_f[:, 4] = -sc_f[:, 4]  # food_dx_norm
    act_f = 2 - actions  # left(0) <-> right(2), straight(1) -> straight(1)
    m4 = mask[:, None, None, None]
    m2 = mask[:, None]
    return (
        torch.where(m4, obs_f, obs),
        torch.where(m2, sc_f, scalars),
        torch.where(mask, act_f, actions),
    )


def board_from_states(
    sizes: Sequence[tuple[int, int]],
    snakes: Sequence[Sequence[tuple[int, int]]],
    foods: Sequence[tuple[int, int] | None],
    directions: Sequence[Direction],
    steps_since_food: Sequence[int],
    starve_limits: Sequence[int],
    device: str | torch.device = "cpu",
    all_foods: Sequence[Sequence[tuple[int, int]]] | None = None,
) -> Board:
    """Construit un `Board` depuis des états en coordonnées absolues.

    L'âge du corps se déduit de l'ordre des segments : segment i = longueur − i.
    """
    n = len(sizes)
    m = max(max(w, h) for w, h in sizes)
    grid = torch.zeros(n, m, m, dtype=torch.int16)
    for i, cells in enumerate(snakes):
        length = len(cells)
        for j, (x, y) in enumerate(cells):
            grid[i, y, x] = length - j

    food_grid: Tensor | None = None
    if all_foods is not None and any(len(fs) > 1 for fs in all_foods):
        fg = torch.zeros(n, m, m, dtype=torch.bool)
        for i, fs in enumerate(all_foods):
            for fx, fy in fs:
                fg[i, fy, fx] = True
        food_grid = fg.to(device)

    def t(values: Sequence[int]) -> Tensor:
        return torch.tensor(list(values), dtype=torch.int64, device=device)

    return Board(
        grid=grid.to(device),
        head_x=t([c[0][0] for c in snakes]),
        head_y=t([c[0][1] for c in snakes]),
        direction=t([int(d) for d in directions]),
        length=t([len(c) for c in snakes]),
        width=t([w for w, _ in sizes]),
        height=t([h for _, h in sizes]),
        steps_since_food=t(steps_since_food),
        starve_limit=t(starve_limits),
        food_x=t([f[0] if f is not None else -1 for f in foods]),
        food_y=t([f[1] if f is not None else -1 for f in foods]),
        food_grid=food_grid,
    )


def board_from_games(games: Sequence[SnakeGame], device: str | torch.device = "cpu") -> Board:
    return board_from_states(
        [(g.width, g.height) for g in games],
        [list(g.snake) for g in games],
        [g.food for g in games],
        [g.direction for g in games],
        [g.steps_since_food for g in games],
        [g.starve_limit for g in games],
        device,
    )
