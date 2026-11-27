"""Grid-based A* path planning for the robot arm."""
from heapq import heappop, heappush

GridPoint = tuple[int, int]


def a_star(
    start: GridPoint,
    goal: GridPoint,
    blocked: set[GridPoint],
    width: int,
    height: int,
) -> list[GridPoint] | None:
    """Return a path from start to goal, or None when no path exists."""
    if width <= 0 or height <= 0:
        raise ValueError("grid dimensions must be positive")

    def in_bounds(point: GridPoint) -> bool:
        x, y = point
        return 0 <= x < width and 0 <= y < height

    if not in_bounds(start) or not in_bounds(goal):
        raise ValueError("start and goal must be inside the grid")
    if start in blocked or goal in blocked:
        return None

    def heuristic(point: GridPoint) -> int:
        return abs(point[0] - goal[0]) + abs(point[1] - goal[1])

    open_set: list[tuple[int, int, GridPoint]] = []
    heappush(open_set, (heuristic(start), 0, start))
    came_from: dict[GridPoint, GridPoint] = {}
    cost_so_far = {start: 0}

    while open_set:
        _, current_cost, current = heappop(open_set)
        if current_cost != cost_so_far[current]:
            continue
        if current == goal:
            path = [goal]
            while path[-1] != start:
                path.append(came_from[path[-1]])
            path.reverse()
            return path

        x, y = current
        for neighbor in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if not in_bounds(neighbor) or neighbor in blocked:
                continue

            new_cost = current_cost + 1
            if new_cost >= cost_so_far.get(neighbor, float("inf")):
                continue

            cost_so_far[neighbor] = new_cost
            came_from[neighbor] = current
            priority = new_cost + heuristic(neighbor)
            heappush(open_set, (priority, new_cost, neighbor))

    return None
