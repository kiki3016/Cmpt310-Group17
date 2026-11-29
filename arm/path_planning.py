"""Grid-based A* path planning for the robot arm."""
from heapq import heappop, heappush
from math import ceil

import numpy as np

from sim.render import object_mask
from sim.scene import Scene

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


def plan_to_object(
    scene: Scene, target_id: int, cell_size: int = 20
) -> list[tuple[float, float]] | None:
    """Plan a claw-center route to an object using scene ground truth.

    Other objects' rendered pixels and boxes block cells they touch. This does
    not account for the size of the claw or collisions involving arm links.
    """
    if cell_size <= 0:
        raise ValueError("cell_size must be positive")

    target = scene.get(target_id)
    start = scene.arm.claw_point()
    goal = target.center

    def inside(point: tuple[float, float]) -> bool:
        return 0 <= point[0] < scene.width and 0 <= point[1] < scene.height

    if not inside(start) or not inside(goal):
        return None
    if scene.arm.distance_to(*start) > scene.arm.reach + 1e-9:
        return None
    if scene.arm.distance_to(*goal) > scene.arm.reach:
        return None

    width = ceil(scene.width / cell_size)
    height = ceil(scene.height / cell_size)

    def cell_for(point: tuple[float, float]) -> GridPoint:
        return int(point[0] // cell_size), int(point[1] // cell_size)

    def bounds(cell: GridPoint) -> tuple[int, int, int, int]:
        x, y = cell
        left, top = x * cell_size, y * cell_size
        return left, top, min(left + cell_size, scene.width), min(top + cell_size, scene.height)

    def center(cell: GridPoint) -> tuple[float, float]:
        left, top, right, bottom = bounds(cell)
        return (left + right) / 2, (top + bottom) / 2

    obstacle_pixels = np.zeros((scene.height, scene.width), dtype=bool)
    for obj in scene.objects:
        if obj.id != target_id:
            obstacle_pixels |= object_mask(obj, scene.width, scene.height)

    blocked: set[GridPoint] = set()
    for y in range(height):
        for x in range(width):
            cell = (x, y)
            left, top, right, bottom = bounds(cell)
            if scene.arm.distance_to(*center(cell)) > scene.arm.reach:
                blocked.add(cell)
                continue
            if obstacle_pixels[top:bottom, left:right].any():
                blocked.add(cell)
                continue
            for box in scene.boxes:
                if (left <= box.x + box.w and right >= box.x
                        and top <= box.y + box.h and bottom >= box.y):
                    blocked.add(cell)
                    break

    grid_path = a_star(cell_for(start), cell_for(goal), blocked, width, height)
    if grid_path is None:
        return None

    return [start, *(center(cell) for cell in grid_path), goal]
