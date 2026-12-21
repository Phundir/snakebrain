import pytest

from snakebrain.env.actions import (
    Action,
    Direction,
    direction_from_segments,
    relative_from_absolute,
    turn,
)

U, R, D, L = Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT

# (direction courante, action relative) -> direction absolue
# fmt: off
TABLE: dict[tuple[Direction, Action], Direction] = {
    (U, Action.LEFT): L, (U, Action.STRAIGHT): U, (U, Action.RIGHT): R,
    (R, Action.LEFT): U, (R, Action.STRAIGHT): R, (R, Action.RIGHT): D,
    (D, Action.LEFT): R, (D, Action.STRAIGHT): D, (D, Action.RIGHT): L,
    (L, Action.LEFT): D, (L, Action.STRAIGHT): L, (L, Action.RIGHT): U,
}
# fmt: on


@pytest.mark.parametrize(("current", "action"), list(TABLE))
def test_relative_to_absolute(current: Direction, action: Action) -> None:
    assert turn(current, action) == TABLE[(current, action)]


@pytest.mark.parametrize(("current", "action"), list(TABLE))
def test_absolute_to_relative_roundtrip(current: Direction, action: Action) -> None:
    assert relative_from_absolute(current, TABLE[(current, action)]) == action


@pytest.mark.parametrize("current", list(Direction))
def test_reversal_is_impossible(current: Direction) -> None:
    opposite = Direction((current + 2) % 4)
    assert relative_from_absolute(current, opposite) is None
    assert all(turn(current, a) != opposite for a in Action)


def test_deltas_match_screen_axes() -> None:
    # origine en haut à gauche, y vers le bas
    assert U.delta == (0, -1)
    assert D.delta == (0, 1)
    assert L.delta == (-1, 0)
    assert R.delta == (1, 0)


@pytest.mark.parametrize("d", list(Direction))
def test_direction_from_segments(d: Direction) -> None:
    neck = (5, 5)
    head = (neck[0] + d.delta[0], neck[1] + d.delta[1])
    assert direction_from_segments(head, neck) == d


def test_direction_from_non_adjacent_segments() -> None:
    with pytest.raises(ValueError):
        direction_from_segments((0, 0), (2, 0))


def test_parse_labels() -> None:
    assert Action.parse("left") is Action.LEFT
    assert Action.parse("STRAIGHT") is Action.STRAIGHT
    assert Action.parse(2) is Action.RIGHT
    assert Direction.parse("down") is Direction.DOWN
    with pytest.raises(ValueError):
        Action.parse("back")
    with pytest.raises(ValueError):
        Direction.parse("north")
