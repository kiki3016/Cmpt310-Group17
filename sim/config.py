"""Constants and tunable settings for the scene generator."""
from __future__ import annotations

from dataclasses import dataclass

SHAPES = ("square", "circle", "triangle")
# box edges, one box per edge
BOX_SIDES = ("top", "bottom", "left", "right")

# Base RGB for each colour label. Red/orange and blue/purple are deliberately
# close so the colour classifier has hard cases to learn from.
COLOURS: dict[str, tuple[int, int, int]] = {
    "red": (205, 45, 45),
    "orange": (235, 125, 35),
    "yellow": (230, 200, 45),
    "green": (55, 160, 75),
    "blue": (45, 85, 205),
    "purple": (135, 65, 175),
}

TABLE_RGB = (196, 186, 166)
BOX_WALL_RGB = (95, 68, 45)
BOX_FLOOR_RGB = (150, 125, 95)

# arm drawing, overlay only, not in camera image
ARM_RGB = (75, 78, 88)
ARM_JOINT_RGB = (40, 42, 48)
ARM_WIDTH = 10
CLAW_LEN = 16
CLAW_SPREAD = 0.5                    # prong angle off forearm, rad

# start menu presets, SceneConfig overrides
CANVAS_PRESETS = {
    "small": {"width": 480, "height": 360, "min_objects": 3, "max_objects": 8},
    "medium": {"width": 640, "height": 480, "min_objects": 6, "max_objects": 12},
    "large": {"width": 800, "height": 600, "min_objects": 8, "max_objects": 16},
}
COMPLEXITY_PRESETS = {
    "easy": {"overlap_prob": 0.0, "max_boxes": 1},
    "normal": {},
}


@dataclass
class SceneConfig:
    # Canvas
    width: int = 640
    height: int = 480

    # Objects
    min_objects: int = 6
    max_objects: int = 12
    shapes: tuple[str, ...] = SHAPES
    colours: tuple[str, ...] = tuple(COLOURS)
    # "size" is the radius of a circle with the same area as the object, so
    # every shape at a given size has (almost) the same pixel area and area
    # alone can't give away the shape label.
    min_size: float = 12.0           # lower breaks detector w/ overlap
    max_size: float = 30.0
    size_tiers: int = 3              # small/medium/large bands, 1 = plain range
    tier_gap: float = 3.0            # empty gap between bands
    colour_jitter: int = 14          # +/- per RGB channel, per object
    rotate: bool = True              # random rotation for squares/triangles

    # Placement
    margin: int = 16                 # keep objects this far from the edge
    gap: int = 6                     # min gap between non-overlapping objects
    overlap_prob: float = 0.25       # chance an object is placed overlapping another
    min_visible: float = 0.55        # every object keeps >= this fraction visible
    max_placement_tries: int = 150

    # Target boxes, each on own edge, side names it
    min_boxes: int = 1
    max_boxes: int = 3
    box_gap: int = 20                # min space between boxes
    box_min: int = 100
    box_max: int = 140
    box_wall: int = 8
    box_margin: int = 10

    # Arm base, random spot, biased to middle
    arm_keepout: int = 50            # clear radius round base
    arm_rest_bend: float = 2.4       # elbow bend at rest, rad, tucked

    # Image corruption (applied when rendering, not part of the labels)
    noise_std: float = 8.0           # Gaussian pixel noise, in 0-255 units
    gradient_max: float = 0.22       # linear lighting gradient amplitude (+/-)
    spotlight_prob: float = 0.5      # chance of an extra bright/dark spot
    spotlight_max: float = 0.25
    table_grain: float = 5.0         # subtle wood-grain stripes on the table

    @classmethod
    def from_presets(cls, canvas: str = "medium", complexity: str = "normal") -> "SceneConfig":
        settings = dict(CANVAS_PRESETS[canvas])
        settings.update(COMPLEXITY_PRESETS[complexity])
        return cls(**settings)
