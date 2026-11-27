import pytest

from arm.path_planning import a_star


def test_a_star_finds_straight_path_without_obstacles():
    path = a_star((0, 0), (2, 0), set(), width=3, height=1)

    assert path == [(0, 0), (1, 0), (2, 0)]


def test_a_star_routes_around_blocked_cell():
    blocked = {(1, 0)}

    path = a_star((0, 0), (2, 0), blocked, width=3, height=2)

    assert path is not None
    assert path[0] == (0, 0)
    assert path[-1] == (2, 0)
    assert not blocked.intersection(path)
    assert len(path) == 5


def test_a_star_returns_none_when_no_route_exists():
    path = a_star((0, 0), (2, 0), {(1, 0)}, width=3, height=1)

    assert path is None


def test_a_star_rejects_points_outside_grid():
    with pytest.raises(ValueError, match="inside the grid"):
        a_star((-1, 0), (2, 0), set(), width=3, height=1)
