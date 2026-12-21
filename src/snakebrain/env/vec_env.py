"""N parties de Snake en parallèle (torch, GPU ou CPU).

Chaque partie est une grille `int16` max_size × max_size où chaque case du corps
contient sa durée de vie restante (tête = longueur, queue = 1, vide = 0). Un pas :
décrémenter toutes les cases > 0 (sauf si on mange), puis écrire la longueur sur la
nouvelle tête. Les tailles sont mélangeables dans un lot : les cases hors de la
grille propre à chaque partie sont simplement hors limites.

Toutes les opérations sont masquées (aucun `nonzero`, aucun `.item()`), donc aucune
synchronisation CPU/GPU dans `step`. Les tirages aléatoires reproduisent bit à bit
ceux de `reference.py` (voir `snakebrain.rng`).
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from snakebrain.env.reference import START_LENGTH
from snakebrain.rng import (
    M1,
    M2,
    MASK32,
    MIX_INIT,
    TAG_DIRECTION,
    TAG_EPISODE,
    TAG_FOOD,
    TAG_REPLAY,
    TAG_SIZE,
    TAG_START,
)

CAUSE_NONE, CAUSE_WALL, CAUSE_SELF, CAUSE_STARVE, CAUSE_WIN = range(5)
CAUSE_LABELS: tuple[str, ...] = ("none", "wall", "self", "starve", "win")

_DX = (0, 1, 0, -1)
_DY = (-1, 0, 1, 0)


def hash32_t(x: Tensor) -> Tensor:
    """Version torch int64 de `snakebrain.rng.hash32` (bit-à-bit identique)."""
    x = x & MASK32
    x = x ^ (x >> 16)
    x = (x * M1) & MASK32
    x = x ^ (x >> 15)
    x = (x * M2) & MASK32
    return x ^ (x >> 16)


def mix_t(*values: Tensor | int) -> Tensor:
    """Version torch de `snakebrain.rng.mix` ; au moins une valeur doit être un tenseur."""
    ref = next(v for v in values if isinstance(v, Tensor))
    h = torch.full_like(ref, MIX_INIT, dtype=torch.int64)
    for v in values:
        h = hash32_t(h ^ (v & MASK32))
    return h


@dataclass
class Board:
    """Vue d'un lot de parties, ce que l'encodeur consomme."""

    grid: Tensor  # int16 [N, M, M] durée de vie restante
    head_x: Tensor  # int64 [N]
    head_y: Tensor
    direction: Tensor
    length: Tensor
    width: Tensor
    height: Tensor
    steps_since_food: Tensor
    starve_limit: Tensor
    food_x: Tensor  # -1 si pas de nourriture
    food_y: Tensor
    food_grid: Tensor | None = None  # bool [N, M, M], optionnel si plusieurs nourritures


@dataclass
class StepInfo:
    ate: Tensor  # bool [N]
    done: Tensor  # bool [N] (mort, victoire ou faim)
    truncated: Tensor  # bool [N] (faim)
    death_cause: Tensor  # int64 [N], index dans CAUSE_LABELS
    score: Tensor  # int64 [N], score après le pas (final si done)
    length: Tensor  # int64 [N]
    width: Tensor  # int64 [N], taille de la partie qui vient d'être jouée
    height: Tensor
    dist_delta: Tensor  # float [N], rapprochement de la nourriture (0 si mange/meurt)
    replayed: Tensor | None = None  # bool [N], la partie jouée était repartie d'un état mémorisé
    # bool [N] : ce pas a coupé la tête de la queue (elle l'atteignait au pas précédent).
    # Le serpent est alors enfermé ; la mort suit souvent bien plus tard. None si non suivi.
    trapped: Tensor | None = None


class VecSnakeEnv:
    def __init__(
        self,
        num_envs: int,
        max_size: int,
        *,
        seed: int = 0,
        device: str | torch.device = "cpu",
        size_range: tuple[int, int] | None = None,
        fixed_sizes: list[tuple[int, int]] | None = None,
        starve_factor: int = 2,
        square: bool = False,
        random_start: bool = False,
        start_length: tuple[int, int] = (START_LENGTH, START_LENGTH),
        track_trap: bool = False,
        square_prob: float = 0.0,
    ) -> None:
        self.n = num_envs
        self.square = square
        # départ aléatoire : position, direction et longueur (body droit derrière la tête)
        self.random_start = random_start
        self.start_length = start_length
        self.max_size = max_size
        self.device = torch.device(device)
        self.run_seed = seed
        self.starve_factor = starve_factor
        dev = self.device
        self.ar = torch.arange(num_envs, device=dev)
        self.dx = torch.tensor(_DX, device=dev)
        self.dy = torch.tensor(_DY, device=dev)
        self._xs = torch.arange(max_size, device=dev)

        self.fixed_w: Tensor | None = None
        self.fixed_h: Tensor | None = None
        if fixed_sizes is not None:
            if len(fixed_sizes) != num_envs:
                raise ValueError("fixed_sizes doit avoir une entrée par environnement")
            for w, h in fixed_sizes:
                self._check_size(w, h)
            self.fixed_w = torch.tensor([s[0] for s in fixed_sizes], device=dev)
            self.fixed_h = torch.tensor([s[1] for s in fixed_sizes], device=dev)
        self.size_range = (max_size, max_size)
        self.size_cdf: Tensor | None = None  # tirage pondéré de la largeur (voir set_size_weights)
        self.set_size_range(*(size_range or (max_size, max_size)))

        def zeros() -> Tensor:
            return torch.zeros(num_envs, dtype=torch.int64, device=dev)

        self.grid = torch.zeros(num_envs, max_size, max_size, dtype=torch.int16, device=dev)
        self.head_x, self.head_y, self.direction, self.length = zeros(), zeros(), zeros(), zeros()
        self.width, self.height = zeros(), zeros()
        self.steps_since_food, self.starve_limit = zeros(), zeros()
        self.food_x, self.food_y, self.food_draws = zeros(), zeros(), zeros()
        self.ep_seed = zeros()
        self.episode = zeros() - 1
        self.replayed = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        self.track_trap = track_trap
        # fraction des parties (hors `square`) où la hauteur égale la largeur : sans cela une
        # grille carrée n×n ne sort qu'une fois sur (taille de la plage) parties de largeur n
        self.square_prob = square_prob
        self.tail_ok = torch.ones(num_envs, dtype=torch.bool, device=dev)
        self.replay_prob = 0.0
        self.replay_count = 0
        self._replay_ptr = 0
        self._replay: dict[str, Tensor] = {}
        self.fail_lookback = 0
        self.reset_mask(torch.ones(num_envs, dtype=torch.bool, device=dev))

    def _check_size(self, w: int, h: int) -> None:
        if not (5 <= w <= self.max_size and 5 <= h <= self.max_size):
            raise ValueError(f"taille {w}×{h} hors de [5, {self.max_size}]")

    def set_size_range(self, lo: int, hi: int) -> None:
        """Plage de tailles (width et height tirés indépendamment) des prochaines parties."""
        self._check_size(lo, hi)
        if lo > hi:
            raise ValueError(f"plage invalide {lo}–{hi}")
        self.size_range = (lo, hi)
        self.size_cdf = None

    def set_size_weights(self, weights: list[float] | None) -> None:
        """Poids relatifs des largeurs lo..hi de la plage courante (None = uniforme).
        La hauteur suit la largeur si `square`, sinon elle reste uniforme."""
        if weights is None:
            self.size_cdf = None
            return
        lo, hi = self.size_range
        if len(weights) != hi - lo + 1 or min(weights) < 0 or sum(weights) <= 0:
            raise ValueError("un poids positif par taille de la plage")
        w = torch.tensor(weights, dtype=torch.float64, device=self.device)
        self.size_cdf = (w.cumsum(0) / w.sum()).float()

    def board(self) -> Board:
        return Board(
            grid=self.grid,
            head_x=self.head_x,
            head_y=self.head_y,
            direction=self.direction,
            length=self.length,
            width=self.width,
            height=self.height,
            steps_since_food=self.steps_since_food,
            starve_limit=self.starve_limit,
            food_x=self.food_x,
            food_y=self.food_y,
        )

    # ------------------------------------------------------------- reset

    def reset_mask(self, mask: Tensor) -> None:
        """Démarre une nouvelle partie pour chaque environnement où `mask` est vrai."""
        self.episode = torch.where(mask, self.episode + 1, self.episode)
        new_seed = mix_t(self.run_seed, TAG_EPISODE, self.ar, self.episode)
        self.ep_seed = torch.where(mask, new_seed, self.ep_seed)

        if self.fixed_w is not None and self.fixed_h is not None:
            w, h = self.fixed_w, self.fixed_h
        else:
            lo, hi = self.size_range
            span = hi - lo + 1
            if self.size_cdf is None:
                w = lo + mix_t(self.ep_seed, TAG_SIZE, 0) % span
                h = w if self.square else lo + mix_t(self.ep_seed, TAG_SIZE, 1) % span
            else:
                u = (mix_t(self.ep_seed, TAG_SIZE, 0) % (1 << 24)).float() / (1 << 24)
                idx = torch.searchsorted(self.size_cdf, u, right=True).clamp(max=span - 1)
                w = lo + idx
                if self.square:
                    h = w
                else:
                    u_h = (mix_t(self.ep_seed, TAG_SIZE, 1) % (1 << 24)).float() / (1 << 24)
                    idx_h = torch.searchsorted(self.size_cdf, u_h, right=True).clamp(max=span - 1)
                    h = lo + idx_h
            if not self.square and self.square_prob > 0.0:
                u = (mix_t(self.ep_seed, TAG_SIZE, 2) % (1 << 24)).float() / (1 << 24)
                h = torch.where(u < self.square_prob, w, h)
        self.width = torch.where(mask, w, self.width)
        self.height = torch.where(mask, h, self.height)
        self.starve_limit = self.starve_factor * self.width * self.height

        d = mix_t(self.ep_seed, TAG_DIRECTION) % 4
        self.direction = torch.where(mask, d, self.direction)
        self.grid.masked_fill_(mask[:, None, None], 0)
        if self.random_start:
            smin, smax = self.start_length
            span_l = smax - smin + 1
            length = smin + mix_t(self.ep_seed, TAG_START, 0) % span_l
            length = torch.minimum(length, torch.minimum(self.width, self.height))
            ddx, ddy = self.dx[self.direction], self.dy[self.direction]
            lo_x = torch.where(ddx == 1, length - 1, 0)
            hi_x = torch.where(ddx == -1, self.width - length, self.width - 1)
            lo_y = torch.where(ddy == 1, length - 1, 0)
            hi_y = torch.where(ddy == -1, self.height - length, self.height - 1)
            hx = lo_x + mix_t(self.ep_seed, TAG_START, 1) % (hi_x - lo_x + 1)
            hy = lo_y + mix_t(self.ep_seed, TAG_START, 2) % (hi_y - lo_y + 1)
            n_body = smax
        else:
            length = torch.full_like(self.length, START_LENGTH)
            hx, hy = self.width // 2, self.height // 2
            n_body = START_LENGTH
        self.head_x = torch.where(mask, hx, self.head_x)
        self.head_y = torch.where(mask, hy, self.head_y)
        top = self.max_size - 1
        for i in range(n_body):
            x = (self.head_x - i * self.dx[self.direction]).clamp(0, top)
            y = (self.head_y - i * self.dy[self.direction]).clamp(0, top)
            cur = self.grid[self.ar, y, x]
            val = (length - i).to(torch.int16)
            self.grid[self.ar, y, x] = torch.where(mask & (i < length), val, cur)
        self.length = torch.where(mask, length, self.length)
        self.steps_since_food = torch.where(mask, 0, self.steps_since_food)
        self.food_draws = torch.where(mask, 0, self.food_draws)
        self._place_food(mask)
        self.replayed = self.replayed & ~mask
        if self.replay_prob > 0.0 and self.replay_count > 0:
            self._restore(mask)

    # ------------------------------------------------- rejeu d'états avancés

    _REPLAY_FIELDS = (
        "grid",
        "head_x",
        "head_y",
        "direction",
        "length",
        "width",
        "height",
        "steps_since_food",
        "food_x",
        "food_y",
        "food_draws",
    )

    def enable_replay(self, capacity: int, prob: float, fail_lookback: int = 0) -> None:
        """Une fraction `prob` des nouvelles parties repart d'un état mémorisé par `capture`
        (au lieu d'un serpent de longueur 3) : plus de fins de partie à l'entraînement.

        Avec `fail_lookback` > 0, l'état de chaque partie est photographié tous les
        `fail_lookback` pas ; quand une partie est perdue, la photo prise 1 à 2 fois
        `fail_lookback` pas avant la mort est proposée au rejeu (positions ratées)."""

        def buf(k: str, n: int) -> Tensor:
            t = getattr(self, k)
            return torch.zeros((n, *t.shape[1:]), dtype=t.dtype, device=self.device)

        self.replay_prob = prob
        self._replay = {k: buf(k, capacity) for k in self._REPLAY_FIELDS}
        self.replay_count = 0
        self._replay_ptr = 0
        self.fail_lookback = fail_lookback
        self._t = 0
        if fail_lookback > 0:
            keys = (*self._REPLAY_FIELDS, "episode", "tail_ok")
            self._hist_new = {k: buf(k, self.n) for k in keys}
            self._hist_old = {k: buf(k, self.n) for k in keys}
            self._hist_old["episode"].fill_(-1)
            self._hist_new["episode"].fill_(-1)
            self._hist_old["tail_ok"].fill_(True)
            self._hist_new["tail_ok"].fill_(True)
            self._fail = {k: buf(k, self.n) for k in self._REPLAY_FIELDS}
            self._fail_valid = torch.zeros(self.n, dtype=torch.bool, device=self.device)

    def _push(self, states: dict[str, Tensor], idx: Tensor) -> int:
        if idx.numel() == 0:
            return 0
        cap = next(iter(self._replay.values())).shape[0]
        idx = idx[:cap]
        slots = (self._replay_ptr + torch.arange(idx.numel(), device=self.device)) % cap
        for k in self._REPLAY_FIELDS:
            self._replay[k][slots] = states[k][idx]
        self._replay_ptr = (self._replay_ptr + idx.numel()) % cap
        self.replay_count = min(self.replay_count + idx.numel(), cap)
        return int(idx.numel())

    def capture(self, max_new: int, min_fill: float, fill_power: float = 0.0) -> int:
        """Mémorise jusqu'à `max_new` parties en cours dont le remplissage est ≥ `min_fill`
        (tirées ∝ remplissage^`fill_power`), plus les positions ratées en attente.
        Une synchronisation (appelée une fois par rollout)."""
        if not self._replay:
            return 0
        added = 0
        if self.fail_lookback > 0:
            added += self._push(self._fail, self._fail_valid.nonzero().squeeze(1))
            self._fail_valid.zero_()
        if max_new <= 0:
            return added
        fill = self.length.float() / (self.width * self.height).float()
        ok = (fill >= min_fill) & (fill < 1.0)
        if self.track_trap:
            ok = ok & self.tail_ok
        n_ok = int(ok.sum())
        if n_ok == 0:
            return added
        weights = torch.where(ok, fill.clamp(min=1e-6) ** fill_power, 0.0)
        cand = torch.multinomial(weights, min(max_new, n_ok), replacement=False)
        state = {k: getattr(self, k) for k in self._REPLAY_FIELDS}
        return added + self._push(state, cand)

    def _record_history(self, lost: Tensor) -> None:
        """Photos périodiques et mise de côté des positions qui ont mené à une défaite
        ou à un enfermement (uniquement si la position mémorisée était encore récupérable)."""
        old = self._hist_old
        usable = lost & (old["episode"] == self.episode) & (old["length"] > START_LENGTH)
        if self.track_trap:
            usable = usable & old["tail_ok"]
        for k in self._REPLAY_FIELDS:
            cur = self._fail[k]
            m = usable.view(-1, *([1] * (cur.dim() - 1)))
            self._fail[k] = torch.where(m, old[k], cur)
        self._fail_valid |= usable
        self._t += 1
        if self._t % self.fail_lookback == 0:
            self._hist_old, self._hist_new = self._hist_new, self._hist_old
            for k in self._hist_new:
                self._hist_new[k].copy_(getattr(self, k))

    def _restore(self, mask: Tensor) -> None:
        u = (mix_t(self.ep_seed, TAG_REPLAY, 0) % (1 << 24)).float() / (1 << 24)
        use = mask & (u < self.replay_prob)
        src = mix_t(self.ep_seed, TAG_REPLAY, 1) % self.replay_count
        for k in self._REPLAY_FIELDS:
            cur = getattr(self, k)
            val = self._replay[k][src]
            m = use.view(-1, *([1] * (cur.dim() - 1)))
            setattr(self, k, torch.where(m, val, cur))
        self.starve_limit = self.starve_factor * self.width * self.height
        self.replayed = self.replayed | use
        if self.track_trap:
            self.tail_ok = torch.where(use, True, self.tail_ok)

    def _place_food(self, mask: Tensor) -> None:
        xs = self._xs
        valid = (xs[None, None, :] < self.width[:, None, None]) & (
            xs[None, :, None] < self.height[:, None, None]
        )
        free = ((self.grid == 0) & valid).view(self.n, -1)
        nfree = free.sum(1)
        k = mix_t(self.ep_seed, TAG_FOOD, self.food_draws) % nfree.clamp(min=1)
        # rang k parmi les cases libres, dans l'ordre ligne par ligne (y puis x)
        pos = (free.cumsum(1) <= k[:, None]).sum(1)
        apply = mask & (nfree > 0)
        self.food_x = torch.where(apply, pos % self.max_size, self.food_x)
        self.food_y = torch.where(apply, pos // self.max_size, self.food_y)
        self.food_draws = torch.where(apply, self.food_draws + 1, self.food_draws)

    # -------------------------------------------------------------- step

    def step(self, actions: Tensor) -> StepInfo:
        """Applique une action relative (0=left, 1=straight, 2=right) à chaque partie.

        Les parties terminées sont relancées automatiquement ; `StepInfo` décrit le
        pas qui vient d'être joué (avant le reset).
        """
        a = actions.to(device=self.device, dtype=torch.int64)
        d = (self.direction + a - 1) % 4
        nx = self.head_x + self.dx[d]
        ny = self.head_y + self.dy[d]
        out = (nx < 0) | (nx >= self.width) | (ny < 0) | (ny >= self.height)
        top = self.max_size - 1
        nxc, nyc = nx.clamp(0, top), ny.clamp(0, top)
        cell = self.grid[self.ar, nyc, nxc]

        eating = ~out & (nx == self.food_x) & (ny == self.food_y)
        # sans manger, la queue (valeur 1) libère sa case au même pas
        hit_self = ~out & torch.where(eating, cell > 0, cell > 1)
        alive = ~(out | hit_self)
        grow = alive & eating
        shrink = alive & ~eating

        self.grid -= (shrink[:, None, None] & (self.grid > 0)).to(torch.int16)
        length = self.length + grow.long()
        cur = self.grid[self.ar, nyc, nxc]
        self.grid[self.ar, nyc, nxc] = torch.where(alive, length.to(torch.int16), cur)

        old_dist = (self.head_x - self.food_x).abs() + (self.head_y - self.food_y).abs()
        new_dist = (nx - self.food_x).abs() + (ny - self.food_y).abs()
        dist_delta = torch.where(shrink, (old_dist - new_dist).float(), 0.0)

        self.direction = d
        self.head_x = torch.where(alive, nx, self.head_x)
        self.head_y = torch.where(alive, ny, self.head_y)
        self.length = length
        self.steps_since_food = torch.where(grow, 0, self.steps_since_food + 1)

        win = grow & (length == self.width * self.height)
        starve = shrink & (self.steps_since_food >= self.starve_limit)
        self._place_food(grow & ~win)

        cause = torch.zeros_like(length)
        cause = torch.where(out, CAUSE_WALL, cause)
        cause = torch.where(hit_self, CAUSE_SELF, cause)
        cause = torch.where(starve, CAUSE_STARVE, cause)
        cause = torch.where(win, CAUSE_WIN, cause)
        done = ~alive | win | starve

        info = StepInfo(
            ate=grow,
            done=done,
            truncated=starve,
            death_cause=cause,
            score=length - START_LENGTH,
            length=length,
            width=self.width,
            height=self.height,
            dist_delta=dist_delta,
            replayed=self.replayed,
        )
        if self.track_trap:
            ok = self.tail_reachable()
            info.trapped = alive & ~win & ~starve & self.tail_ok & ~ok
            self.tail_ok = ok | done
        if self.fail_lookback > 0:
            failed = done & ~win
            if info.trapped is not None:
                failed = failed | info.trapped
            self._record_history(failed)
        self.reset_mask(done)
        return info

    # --------------------------------------------------------- utilitaires

    def tail_reachable(self, check_every: int = 8) -> Tensor:
        """bool [N] : la tête peut rejoindre la queue par des cases libres (4-voisinage).

        Propagation depuis la tête, vectorisée sur toutes les parties ; s'arrête quand
        chaque partie a touché sa queue ou ne progresse plus.
        """
        g = self.grid
        inside = (self._xs[None, None, :] < self.width[:, None, None]) & (
            self._xs[None, :, None] < self.height[:, None, None]
        )
        passable = inside & (g <= 1)  # cases libres + queue (valeur 1)
        tail = g == 1
        reach = torch.zeros_like(passable)
        reach[self.ar, self.head_y, self.head_x] = True
        done = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        found = done.clone()
        for it in range(self.max_size * self.max_size):
            grown = reach.clone()
            grown[:, 1:, :] |= reach[:, :-1, :]
            grown[:, :-1, :] |= reach[:, 1:, :]
            grown[:, :, 1:] |= reach[:, :, :-1]
            grown[:, :, :-1] |= reach[:, :, 1:]
            grown &= passable | reach
            if it % check_every == check_every - 1:
                found = (grown & tail).flatten(1).any(1)
                stalled = (grown == reach).flatten(1).all(1)
                if bool((found | stalled).all()):
                    return found
            reach = grown
        return (reach & tail).flatten(1).any(1)

    def snake_cells(self, i: int) -> list[tuple[int, int]]:
        """Segments de la partie i, tête en premier (pour tests et affichage)."""
        g = self.grid[i].cpu()
        ys, xs = torch.nonzero(g, as_tuple=True)
        vals = g[ys, xs]
        order = torch.argsort(vals, descending=True)
        return [(int(xs[j]), int(ys[j])) for j in order]
