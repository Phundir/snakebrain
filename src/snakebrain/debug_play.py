"""`snakebrain debug-play` : jouer à Snake au clavier dans le terminal (curses).

Sert à valider les règles de `reference.py` à la main. Touches :
flèches, ZQSD (AZERTY) ou WASD pour diriger ; espace = pas suivant en mode
tour par tour ; p = pause ; r = nouvelle partie ; Échap ou x = quitter.
"""

import curses
import os
import time
from collections import deque

from snakebrain.env.actions import Action, Direction, relative_from_absolute
from snakebrain.env.reference import SnakeGame

_KEYMAP: dict[int, Direction] = {
    curses.KEY_UP: Direction.UP,
    curses.KEY_DOWN: Direction.DOWN,
    curses.KEY_LEFT: Direction.LEFT,
    curses.KEY_RIGHT: Direction.RIGHT,
}
for _chars, _dir in (
    ("zw", Direction.UP),
    ("s", Direction.DOWN),
    ("qa", Direction.LEFT),
    ("d", Direction.RIGHT),
):
    for _c in _chars:
        _KEYMAP[ord(_c)] = _dir
        _KEYMAP[ord(_c.upper())] = _dir

_QUIT_KEYS = {27, ord("x"), ord("X")}


def run_debug_play(width: int, height: int, seed: int, fps: float, turn_based: bool) -> None:
    os.environ.setdefault("ESCDELAY", "25")
    curses.wrapper(_main, width, height, seed, fps, turn_based)


def _main(
    stdscr: "curses.window", width: int, height: int, seed: int, fps: float, turn_based: bool
) -> None:
    curses.curs_set(0)
    stdscr.keypad(True)
    colors = _init_colors()

    episode = 0
    game = SnakeGame(width, height, seed=seed)
    pending: deque[Direction] = deque(maxlen=2)
    paused = False
    tick = 1.0 / max(fps, 0.1)
    next_tick = time.monotonic() + tick
    best = 0

    while True:
        _draw(stdscr, game, colors, episode, seed, best, paused, turn_based)

        if turn_based or paused or game.done:
            stdscr.timeout(-1)
        else:
            stdscr.timeout(max(0, int((next_tick - time.monotonic()) * 1000)))
        key = stdscr.getch()

        if key in _QUIT_KEYS:
            return
        if key in (ord("r"), ord("R")):
            episode += 1
            game.reset(seed + episode)
            pending.clear()
            next_tick = time.monotonic() + tick
            continue
        if key in (ord("p"), ord("P")) and not turn_based:
            paused = not paused
            next_tick = time.monotonic() + tick
            continue
        if game.done or paused:
            continue

        if key in _KEYMAP:
            pending.append(_KEYMAP[key])
            if not turn_based:
                continue
        elif key != (ord(" ") if turn_based else -1):  # espace (tour par tour) ou timeout
            continue

        if not turn_based and time.monotonic() < next_tick:
            continue

        action = Action.STRAIGHT
        while pending:
            rel = relative_from_absolute(game.direction, pending.popleft())
            if rel is not None and rel != Action.STRAIGHT:
                action = rel
                break
        game.step(action)
        best = max(best, game.score)
        next_tick += tick
        if next_tick < time.monotonic():
            next_tick = time.monotonic() + tick


def _init_colors() -> dict[str, int]:
    names = {
        "head": curses.COLOR_YELLOW,
        "body": curses.COLOR_GREEN,
        "food": curses.COLOR_RED,
        "wall": curses.COLOR_BLUE,
    }
    out = {k: curses.A_NORMAL for k in names}
    if curses.has_colors():
        curses.start_color()
        curses.use_default_colors()
        for i, (name, color) in enumerate(names.items(), start=1):
            curses.init_pair(i, color, -1)
            out[name] = curses.color_pair(i)
    out["head"] |= curses.A_BOLD
    return out


def _draw(
    stdscr: "curses.window",
    game: SnakeGame,
    colors: dict[str, int],
    episode: int,
    seed: int,
    best: int,
    paused: bool,
    turn_based: bool,
) -> None:
    stdscr.erase()
    rows, cols = stdscr.getmaxyx()
    need_rows, need_cols = game.height + 6, game.width * 2 + 4
    if rows < need_rows or cols < need_cols:
        stdscr.addstr(
            0,
            0,
            f"Terminal trop petit ({cols}×{rows}, il faut {need_cols}×{need_rows})"[
                : max(cols - 1, 0)
            ],
        )
        stdscr.refresh()
        return

    def put(y: int, x: int, text: str, attr: int = curses.A_NORMAL) -> None:
        stdscr.addstr(y, x, text, attr)

    wall = colors["wall"]
    put(0, 0, "┌" + "──" * game.width + "┐", wall)
    for y in range(game.height):
        put(y + 1, 0, "│", wall)
        put(y + 1, game.width * 2 + 1, "│", wall)
        for x in range(game.width):
            put(y + 1, 1 + 2 * x, " ·")
    put(game.height + 1, 0, "└" + "──" * game.width + "┘", wall)

    if game.food is not None:
        fx, fy = game.food
        put(fy + 1, 1 + 2 * fx, "◆ ", colors["food"])
    for i, (x, y) in reversed(list(enumerate(game.snake))):
        if 0 <= x < game.width and 0 <= y < game.height:
            put(y + 1, 1 + 2 * x, "██" if i == 0 else "▓▓", colors["head" if i == 0 else "body"])

    status = (
        f"{game.width}×{game.height}  graine {seed + episode}  score {game.score}  "
        f"record {best}  faim {game.steps_since_food}/{game.starve_limit}"
    )
    put(game.height + 2, 0, status[: cols - 1])
    if game.done:
        msg = f"FIN : {game.death_cause.value}  —  r : rejouer, x : quitter"
    elif paused:
        msg = "PAUSE  —  p : reprendre"
    elif turn_based:
        msg = "tour par tour : direction ou espace = 1 pas"
    else:
        msg = "flèches/ZQSD/WASD  p : pause  r : recommencer  x/Échap : quitter"
    put(game.height + 3, 0, msg[: cols - 1])
    stdscr.refresh()
