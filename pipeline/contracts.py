"""What pipeline gives each module and needs back"""
from dataclasses import dataclass
from typing import Protocol

import numpy as np

# any class with these fields/methods works, no need to import this file


# ===================== SEEING: Jiachen =====================
#
# TODO(Jiachen): one class in your package with look(image) -> SeenScene-like object
# TODO(Jiachen): image = sim.render(scene), HxWx3 uint8 RGB, nothing else given
# TODO(Jiachen): each object needs colour + shape as exact sim label strings
#                ("red", "square"...), so run your classifier inside look()
# TODO(Jiachen): report EVERY box with its side; scenes now have 1-3 boxes,
#                find_box() only returns one and no side
# TODO(Jiachen): pixels, origin top-left, x right, y down

class SeenObject(Protocol):
    colour: str    # sim COLOURS
    shape: str     # sim SHAPES
    x: float       # centre, px
    y: float
    size: float    # radius, px


class SeenBox(Protocol):
    side: str      # "top" | "bottom" | "left" | "right"
    x: float       # drop point, px
    y: float


class SeenScene(Protocol):
    objects: list[SeenObject]
    boxes: list[SeenBox]


class Seeing(Protocol):
    def look(self, image: np.ndarray) -> SeenScene: ...


# ===================== ARM: Jassie =====================
#
# TODO(Jassie): one class in your package with plan(task: ArmTask) -> list of steps
# TODO(Jassie): steps the sim plays, in order:
#               ("move", shoulder, elbow)   target joint angles, rad
#               ("grab",)                   picks up object under claw
#               ("release",)                drops held object at claw
# TODO(Jassie): for each pick: move to it, grab, move to drop, release
# TODO(Jassie): angles like sim Arm: shoulder from +x, elbow relative to upper arm,
#               0 = straight, +angle clockwise on screen
# TODO(Jassie): every point is reachable, sim keeps table inside arm reach

@dataclass(frozen=True)
class ArmState:
    base_x: float      # px
    base_y: float
    upper: float       # shoulder to elbow, px
    fore: float        # elbow to claw, px
    shoulder: float    # now, rad
    elbow: float       # now, rad


@dataclass(frozen=True)
class ArmTask:
    arm: ArmState
    picks: tuple[tuple[float, float], ...]    # object centres, in order
    drop: tuple[float, float]                 # box drop point


class ArmPlanner(Protocol):
    def plan(self, task: ArmTask) -> list[tuple]: ...
