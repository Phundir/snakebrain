"""Vue live dans le terminal (curses).

Plusieurs parties jouées en direct par une copie CPU du réseau, rafraîchie après
chaque update du trainer, à une vitesse lisible ; au-dessus, les métriques et les
courbes (sparklines) de l'entraînement. Sert aussi à `snakebrain play` (sans trainer).
"""

import contextlib
import curses
import locale
import os
import random
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from snakebrain.env.actions import Action
from snakebrain.env.reference import DeathCause, SnakeGame
from snakebrain.live.state import LiveState
from snakebrain.model.encoder import EgocentricEncoderV1, board_from_games
from snakebrain.model.snk_format import Encoder

SPEEDS = (1, 2, 4, 8, 12, 20, 30, 60, 120)
SPARK = "▁▂▃▄▅▆▇█"
DEATH_FR = {
    DeathCause.WALL: "✖ mur",
    DeathCause.SELF: "✖ corps",
    DeathCause.STARVE: "✖ faim",
    DeathCause.WIN: "★ VICTOIRE",
    DeathCause.NONE: "",
}
QUIT_KEYS = {27, ord("x"), ord("X"), 3}
HEADER_ROWS = 11
UNLIMITED_THRESHOLD = 10**10  # au-delà : run sans limite, pas de barre ni de temps restant
NO_STARVE = 10**9  # limite de faim « infinie » (faim désactivée)


@dataclass
class DemoGame:
    game: SnakeGame
    probs: list[float] | None = None
    value: float | None = None
    action: int | None = None
    ended_at: float | None = None
    trail: list[float] = field(default_factory=list)


def _dim(key: str) -> str:
    """Clé d'éval ("12" ou "17x15") → "12×12" / "17×15"."""
    return key.replace("x", "×") if "x" in key else f"{key}×{key}"


def fmt_steps(n: float) -> str:
    # k = mille, M = million, Md = milliard (de pas de jeu, pas d'octets)
    for unit, div in ((" Md", 1e9), (" M", 1e6), (" k", 1e3)):
        if abs(n) >= div:
            return f"{n / div:.1f}{unit}"
    return f"{n:.0f}"


def fmt_duration(sec: float) -> str:
    sec = int(max(sec, 0))
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}h{m:02d}" if h else f"{m}m{s:02d}s"


def sparkline(values: Sequence[float | None], width: int) -> str:
    vals = [v for v in values if v is not None]
    if not vals or width <= 0:
        return ""
    if len(vals) > width:  # moyenne par paquets pour tenir dans la largeur
        step = len(vals) / width
        vals = [
            sum(vals[int(i * step) : max(int((i + 1) * step), int(i * step) + 1)])
            / max(int((i + 1) * step) - int(i * step), 1)
            for i in range(width)
        ]
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    return "".join(SPARK[min(7, int((v - lo) / span * 7.999))] for v in vals)


class ConsoleViewer:
    def __init__(
        self,
        net: nn.Module,
        max_size: int,
        *,
        live: LiveState | None,
        stop: threading.Event | None,
        n_games: int,
        fps: float,
        greedy: bool,
        size_picker: Callable[[random.Random], tuple[int, int]],
        starve_factor: int = 2,
        title: str = "SnakeBrain",
        info: dict[str, Any] | None = None,
        encoder: Encoder | None = None,
    ) -> None:
        self.net = net.cpu().eval()
        self.encoder: Encoder = (
            encoder if encoder is not None else EgocentricEncoderV1(max_size, "cpu")
        )
        self.live = live
        self.stop = stop
        self.n_games = n_games
        self.speed_idx = min(range(len(SPEEDS)), key=lambda i: abs(SPEEDS[i] - fps))
        self.greedy = greedy
        self.size_picker = size_picker
        self.starve_factor = starve_factor
        self.title = title
        self.info = info or {}
        self.played = 0
        self.won = 0
        self.rng = random.Random()
        self.weights_version = 0
        self.paused = False
        self.quit_requested = False
        self.games: list[DemoGame] = []
        self.colors: dict[str, int] = {}
        self.body_colors: list[int] = []
        self.weights_loaded_at: float | None = None

    @property
    def fps(self) -> int:
        return SPEEDS[self.speed_idx]

    # ------------------------------------------------------------- parties

    def _new_game(self) -> DemoGame:
        w, h = self.size_picker(self.rng)
        limit = self.starve_factor * w * h if self.starve_factor > 0 else NO_STARVE
        g = SnakeGame(w, h, seed=self.rng.getrandbits(31), starve_limit=limit)
        return DemoGame(g)

    def _reset_games(self) -> None:
        self.games = [self._new_game() for _ in range(self.n_games)]

    def _sync_weights(self) -> None:
        if self.live is None:
            return
        got = self.live.weights_since(self.weights_version)
        if got is not None:
            self.weights_version, weights = got
            self.net.load_state_dict(weights)
            self.weights_loaded_at = time.monotonic()

    def _advance(self, now: float) -> None:
        active = [d for d in self.games if not d.game.done]
        if active:
            with torch.inference_mode():
                obs, sc = self.encoder.encode(board_from_games([d.game for d in active]))
                logits, values = self.net(obs, sc)
                probs = torch.softmax(logits.float(), dim=1)
                actions = probs.argmax(1) if self.greedy else torch.multinomial(probs, 1).squeeze(1)
            for d, p, v, a in zip(
                active, probs.tolist(), values.tolist(), actions.tolist(), strict=True
            ):
                d.probs, d.value, d.action = p, v, a
                if d.game.step(Action(a)).done:
                    d.ended_at = now
                    self.played += 1
                    self.won += d.game.death_cause == DeathCause.WIN
        hold = max(0.6, min(2.0, 8 / self.fps))
        for i, d in enumerate(self.games):
            if d.ended_at is not None and now - d.ended_at > hold:
                self.games[i] = self._new_game()

    # ---------------------------------------------------------- boucle

    def run(self) -> None:
        locale.setlocale(locale.LC_ALL, "")
        os.environ.setdefault("ESCDELAY", "25")
        curses.wrapper(self._main)

    def _main(self, scr: "curses.window") -> None:
        curses.curs_set(0)
        scr.keypad(True)
        self._init_colors()
        self._sync_weights()
        self._reset_games()
        next_tick = time.monotonic()
        while True:
            try:
                if self._loop_once(scr, next_tick):
                    return
                now = time.monotonic()
                if not self.paused:
                    n = 0
                    while now >= next_tick and n < 8:
                        self._advance(now)
                        next_tick += 1.0 / self.fps
                        n += 1
                    if now - next_tick > 0.5:
                        next_tick = now
                else:
                    next_tick = now
            except KeyboardInterrupt:
                if self._request_quit():
                    return

    def _request_quit(self) -> bool:
        """Retourne True si on peut quitter tout de suite."""
        if self.live is None:
            return True
        if not self.quit_requested:
            self.quit_requested = True
            if self.stop is not None:
                self.stop.set()
            self.live.log("arrêt demandé : fin de l'update puis sauvegarde…")
        return self.live.finished

    def _loop_once(self, scr: "curses.window", next_tick: float) -> bool:
        self._sync_weights()
        self._draw(scr)
        wait = 0.05 if self.paused else min(0.05, max(0.0, next_tick - time.monotonic()))
        scr.timeout(int(wait * 1000))
        key = scr.getch()
        if key in QUIT_KEYS and self._request_quit():
            return True
        if self.quit_requested and self.live is not None and self.live.finished:
            self._draw(scr)
            return True
        if key in (ord("+"), ord("="), curses.KEY_UP):
            self.speed_idx = min(self.speed_idx + 1, len(SPEEDS) - 1)
        elif key in (ord("-"), curses.KEY_DOWN):
            self.speed_idx = max(self.speed_idx - 1, 0)
        elif key in (ord("g"), ord("G")):
            self.greedy = not self.greedy
        elif key in (ord("p"), ord("P"), ord(" ")):
            self.paused = not self.paused
        elif key in (ord("n"), ord("N")):
            self._reset_games()
        elif key == curses.KEY_RIGHT and self.paused:
            self._advance(time.monotonic())
        elif key == curses.KEY_RESIZE:
            scr.erase()
        return False

    # ------------------------------------------------------------ dessin

    def _init_colors(self) -> None:
        names = {
            "head": curses.COLOR_YELLOW,
            "food": curses.COLOR_RED,
            "wall": curses.COLOR_BLUE,
            "dim": curses.COLOR_WHITE,
            "good": curses.COLOR_GREEN,
            "bad": curses.COLOR_RED,
            "accent": curses.COLOR_CYAN,
            "body": curses.COLOR_GREEN,
        }
        self.colors = {k: curses.A_NORMAL for k in names}
        self.body_colors = [curses.A_NORMAL]
        if not curses.has_colors():
            return
        curses.start_color()
        curses.use_default_colors()
        for i, (name, color) in enumerate(names.items(), start=1):
            curses.init_pair(i, color, -1)
            self.colors[name] = curses.color_pair(i)
        self.colors["head"] |= curses.A_BOLD
        self.colors["dim"] |= curses.A_DIM
        self.colors["accent"] |= curses.A_BOLD
        if curses.COLORS >= 256:
            self.body_colors = []
            for j, c in enumerate((46, 41, 35, 29, 23)):
                curses.init_pair(20 + j, c, -1)
                self.body_colors.append(curses.color_pair(20 + j))
        else:
            self.body_colors = [self.colors["body"] | curses.A_BOLD, self.colors["body"]]

    def _draw(self, scr: "curses.window") -> None:
        scr.erase()
        rows, cols = scr.getmaxyx()

        def put(y: int, x: int, text: str, attr: int = curses.A_NORMAL) -> int:
            if y < 0 or y >= rows or x >= cols - 1:
                return x
            text = text[: max(cols - 1 - x, 0)]
            with contextlib.suppress(curses.error):
                scr.addstr(y, x, text, attr)
            return x + len(text)

        if rows < 14 or cols < 50:
            put(0, 0, f"Terminal trop petit ({cols}×{rows}), minimum 50×14")
            scr.refresh()
            return
        if self.live is not None:
            self._draw_training_header(put, cols)
        else:
            self._draw_play_header(put, cols)
        self._draw_games(put, rows, cols)
        self._draw_footer(put, rows)
        scr.refresh()

    def _draw_training_header(self, put: Callable[..., int], cols: int) -> None:
        live = self.live
        assert live is not None
        with live.lock:
            metrics = list(live.metrics)
            evals = list(live.evals)
            events = list(live.events)
            status = live.status
            validation = dict(live.validation)
        last = metrics[-1] if metrics else {}
        c = self.colors

        status_attr = (
            c["good"]
            if status in ("entraînement", "évaluation", "validation") or status.startswith("validé")
            else c["accent"]
        )
        if live.error:
            status, status_attr = "ERREUR", c["bad"] | curses.A_BOLD
        x = put(0, 1, self.title, c["accent"])
        x = put(0, x, f"  ─  run {live.run}  ─  {live.device}  ─  ", c["dim"])
        put(0, x, f"● {status}", status_attr)

        step = last.get("global_step", 0)
        total = live.total_steps
        frac = min(step / total, 1.0) if total else 0.0
        bar_w = 20
        filled = int(frac * bar_w)
        recent_sps = [m["sps"] for m in metrics[-10:] if "sps" in m]
        sps = sum(recent_sps) / len(recent_sps) if recent_sps else 0.0
        eta = (total - step) / sps if sps > 0 else 0.0
        x = put(1, 1, f"update {last.get('update', 0)}", curses.A_BOLD)
        if total >= UNLIMITED_THRESHOLD:  # run « jusqu'à ce que je l'arrête »
            x = put(1, x, f"  │  {fmt_steps(step)} pas (sans limite, x pour arrêter)")
            put(1, x, f"  │  {fmt_steps(sps)} pas/s  │  {fmt_duration(live.elapsed())}")
        else:
            x = put(1, x, f"  │  {fmt_steps(step)} / {fmt_steps(total)} pas  ")
            x = put(1, x, "█" * filled, c["good"])
            x = put(1, x, "░" * (bar_w - filled), c["dim"])
            put(
                1,
                x,
                f" {frac:5.1%}  │  {fmt_steps(sps)} pas/s  │  {fmt_duration(live.elapsed())}"
                f"  │  reste ~{fmt_duration(eta)}",
            )

        def num(key: str, spec: str, default: str = "—") -> str:
            v = last.get(key)
            return format(v, spec) if isinstance(v, int | float) else default

        lo, hi = live.curriculum
        if live.best_eval is None:
            best = "—"
        elif live.best_by == "win_rate":
            best = f"{live.best_eval:.1%} victoires"
        else:
            best = f"{live.best_eval:.1f}"
        x = put(2, 1, "score moyen ", c["dim"])
        x = put(2, x, num("mean_score", ".1f"), curses.A_BOLD)
        x = put(2, x, "  max ", c["dim"])
        x = put(2, x, num("max_score", "d"), curses.A_BOLD)
        x = put(2, x, "  remplissage ", c["dim"])
        x = put(2, x, num("fill_ratio", ".0%"), curses.A_BOLD)
        x = put(2, x, f"  │  grilles {lo}–{hi}", c["dim"])
        x = put(2, x, "  │  meilleure éval ", c["dim"])
        put(2, x, best, c["head"])

        deaths = last.get("deaths") or {}
        x = put(3, 1, "morts ", c["dim"])
        for label, key in (
            ("mur", "wall"),
            ("corps", "self"),
            ("faim", "starve"),
            ("victoire", "win"),
        ):
            x = put(3, x, f" {label} {deaths.get(key, 0.0):.0%}")
        x = put(3, x, "  │  ", c["dim"])
        put(
            3,
            x,
            f"entropie {num('entropy', '.2f')}  kl {num('approx_kl', '.4f')}  "
            f"v.loss {num('value_loss', '.3f')}  lr {num('lr', '.1e')}",
        )

        spark_w = max(cols - 30, 10)
        for row, label, key in ((4, "score moy.", "mean_score"), (5, "remplissage", "fill_ratio")):
            series = [m.get(key) for m in metrics]
            vals = [v for v in series if v is not None]
            x = put(row, 1, f"{label:<12}", c["dim"])
            x = put(row, x, sparkline(series, spark_w), c["good"])
            if vals:
                fmt = ".0%" if key == "fill_ratio" else ".1f"
                put(row, x + 1, f"{format(min(vals), fmt)}→{format(vals[-1], fmt)}", c["dim"])

        if evals:
            e = evals[-1]
            parts = "  ".join(
                f"{_dim(k)} {v['mean']:.1f} (max {v['max']})" for k, v in e["per_size"].items()
            )
            x = put(6, 1, f"éval u{e['update']}  ", c["dim"])
            put(6, x, parts)
        else:
            put(6, 1, "éval : pas encore", c["dim"])
        if validation.get("target"):
            target = validation["target"]
            best_v = validation.get("best", 0)
            x = put(7, 1, "arrêt auto  ", c["dim"])
            rate = validation.get("min_win_rate", 1.0)
            goal = (
                f"{target} parties d'affilée remplies à 100 %"
                if rate >= 1.0
                else f"≥ {rate:.0%} de victoires sur {target} parties"
            )
            x = put(7, x, goal, c["dim"])
            lo_v, hi_v = validation.get("sizes", [5, 20])
            kind = "carrées " if validation.get("square") else ""
            x = put(7, x, f" (grilles {kind}{lo_v}–{hi_v})  │  record ", c["dim"])
            x = put(7, x, f"{best_v}/{target}", c["head"] if best_v else curses.A_BOLD)
            if validation.get("last") is not None:
                put(
                    7,
                    x,
                    f"  │  dernier essai u{validation['update']} : {validation['last']}/{target}",
                    c["dim"],
                )
            if status.startswith("validé"):
                status_line = f"✔ MODÈLE VALIDÉ : {goal}  → checkpoints/final.snk"
                put(7, 1, status_line.ljust(cols - 3), c["good"] | curses.A_BOLD)
        for i, ev in enumerate(events[-2:]):
            put(8 + i, 1, ev, c["bad"] if "ERREUR" in ev else c["dim"])

    def _draw_play_header(self, put: Callable[..., int], cols: int) -> None:
        c = self.colors
        x = put(0, 1, self.title, c["accent"])
        put(0, x, "  ─  mode jeu (pas d'entraînement)", c["dim"])
        items = list(self.info.items())[: HEADER_ROWS - 3]
        for i, (k, v) in enumerate(items):
            x = put(1 + i, 1, f"{k:<14}", c["dim"])
            put(1 + i, x, str(v))
        y = 1 + len(items)
        x = put(y, 1, f"{'bilan':<14}", c["dim"])
        if self.played:
            x = put(y, x, f"{self.won}/{self.played} victoires", c["head"] | curses.A_BOLD)
            put(y, x, f"  ({self.won / self.played:.0%})", c["dim"])
        else:
            put(y, x, "aucune partie terminée", c["dim"])

    def _draw_footer(self, put: Callable[..., int], rows: int) -> None:
        c = self.colors
        mode = "glouton" if self.greedy else "échantillonné"
        if self.quit_requested:
            put(
                rows - 1,
                1,
                "Arrêt demandé : fin de l'update en cours puis sauvegarde de last.snk…",
                c["head"],
            )
            return
        done = self.live is not None and self.live.finished
        quit_txt = "x quitter" if self.live is None or done else "x arrêter+sauver"
        put(
            rows - 1,
            1,
            f"{quit_txt} │ +/- vitesse ({self.fps} pas/s) │ g {mode} │ "
            f"p pause{' (→ pas à pas)' if self.paused else ''} │ n nouvelles "
            f"parties",
            c["dim"],
        )

    def _draw_games(self, put: Callable[..., int], rows: int, cols: int) -> None:
        c = self.colors
        top = HEADER_ROWS if self.live is not None else HEADER_ROWS - 1
        bottom = rows - 2
        put(top - 1, 1, "─" * (cols - 3), c["dim"])
        x0, y0, row_h = 1, top, 0
        for d in self.games:
            g = d.game
            block_w = max(2 * g.width + 2, 28)
            block_h = g.height + 4
            if x0 + block_w > cols - 1:
                x0, y0 = 1, y0 + row_h + 1
                row_h = 0
            if y0 + block_h > bottom + 1:
                break
            self._draw_game(put, d, y0, x0)
            x0 += block_w + 3
            row_h = max(row_h, block_h)

    def _draw_game(self, put: Callable[..., int], d: DemoGame, y: int, x: int) -> None:
        c, g = self.colors, d.game
        x1 = put(y, x, f"{g.width}×{g.height}", c["dim"])
        x1 = put(y, x1 + 2, f"score {g.score}", curses.A_BOLD)
        if g.done:
            attr = c["head"] if g.death_cause == DeathCause.WIN else c["bad"] | curses.A_BOLD
            put(y, x1 + 2, DEATH_FR[g.death_cause], attr)
        else:
            if g.starve_limit >= NO_STARVE:
                if g.steps_since_food > 4 * g.width * g.height:
                    put(y, x1 + 2, f"sans manger depuis {g.steps_since_food} coups", c["bad"])
            elif (hunger := g.steps_since_food / g.starve_limit) > 0.5:
                put(y, x1 + 2, f"faim {hunger:.0%}", c["bad"])

        wall = c["wall"]
        put(y + 1, x, "┌" + "──" * g.width + "┐", wall)
        for row in range(g.height):
            put(y + 2 + row, x, "│", wall)
            put(y + 2 + row, x + 1, " ·" * g.width, c["dim"])
            put(y + 2 + row, x + 1 + 2 * g.width, "│", wall)
        put(y + 2 + g.height, x, "└" + "──" * g.width + "┘", wall)
        if g.food is not None:
            fx, fy = g.food
            put(y + 2 + fy, x + 1 + 2 * fx, "◆", c["food"] | curses.A_BOLD)
        n = len(g.snake)
        nb = len(self.body_colors)
        for i, (sx, sy) in reversed(list(enumerate(g.snake))):
            if i == 0:
                attr = (
                    c["bad"] | curses.A_BOLD
                    if g.done and g.death_cause != DeathCause.WIN
                    else c["head"]
                )
                put(y + 2 + sy, x + 1 + 2 * sx, "██", attr)
            else:
                put(
                    y + 2 + sy,
                    x + 1 + 2 * sx,
                    "██",
                    self.body_colors[min(nb - 1, (i - 1) * nb // max(n - 1, 1))],
                )

        info_y = y + 3 + g.height
        if d.probs is not None:
            xx = x
            for k, (sym, p) in enumerate(zip(("↰", "↑", "↱"), d.probs, strict=True)):
                attr = c["accent"] if k == d.action else c["dim"]
                xx = put(info_y, xx, f"{sym}{p * 100:3.0f}%", attr) + 1
            if d.value is not None:
                put(info_y, xx + 1, f"V {d.value:+.2f}", c["dim"])
