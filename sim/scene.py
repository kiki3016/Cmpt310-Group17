"""Scene data model shared by every module.

Everything here is plain data with no pygame dependency, so the detector,
parser and planner can import it without touching the renderer. To change a
scene (e.g. the arm moves an object), edit the objects and call
``sim.render.render(scene)`` again.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

_SQRT_PI = math.sqrt(math.pi)
_TRI_K = 3 * math.sqrt(3) / 4  # equilateral triangle area = _TRI_K * R^2


@dataclass
class SceneObject:
    id: int                      # 1..254, also the value in the id/mask map
    shape: str                   # "square" | "circle" | "triangle"
    colour: str                  # colour label, e.g. "red"
    rgb: tuple[int, int, int]    # actual drawn colour (base + jitter)
    x: float                     # centre, pixels
    y: float
    size: float                  # equal-area radius, pixels
    rotation: float = 0.0        # degrees
    z: int = 0                   # draw order; higher is on top

    @property
    def center(self) -> tuple[float, float]:
        return (self.x, self.y)

    @property
    def bounding_radius(self) -> float:
        """Radius of the smallest circle around the object's centre that contains it."""
        if self.shape == "circle":
            return self.size
        if self.shape == "square":
            return self.size * _SQRT_PI / 2 * math.sqrt(2)
        if self.shape == "triangle":
            return self.size * math.sqrt(math.pi / _TRI_K)
        raise ValueError(f"unknown shape {self.shape!r}")

    def polygon(self) -> list[tuple[float, float]] | None:
        """Vertices for squares and triangles; None for circles."""
        if self.shape == "circle":
            return None
        r = self.bounding_radius
        if self.shape == "square":
            start, n = 45.0, 4
        else:  # triangle, pointing up at rotation 0
            start, n = -90.0, 3
        out = []
        for k in range(n):
            a = math.radians(start + self.rotation + k * 360.0 / n)
            out.append((self.x + r * math.cos(a), self.y + r * math.sin(a)))
        return out

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rgb"] = list(self.rgb)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SceneObject":
        d = dict(d)
        d["rgb"] = tuple(d["rgb"])
        return cls(**d)


@dataclass
class Box:
    """The target container. (x, y) is the top-left corner."""
    x: float
    y: float
    w: float
    h: float
    side: str          # which table edge it sits on: "top" | "bottom" | "left" | "right"
    wall: int = 8

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2, self.y + self.h / 2)

    def contains(self, px: float, py: float, pad: float = 0.0) -> bool:
        """True if the point is inside the box's inner floor (shrunk by ``pad``)."""
        m = self.wall + pad
        return (self.x + m <= px <= self.x + self.w - m
                and self.y + m <= py <= self.y + self.h - m)

    def distance_to(self, px: float, py: float) -> float:
        """Distance from a point to the box rectangle (0 if inside)."""
        dx = max(self.x - px, 0.0, px - (self.x + self.w))
        dy = max(self.y - py, 0.0, py - (self.y + self.h))
        return math.hypot(dx, dy)

    def overlaps(self, other: "Box", pad: float = 0.0) -> bool:
        # rects closer than pad
        apart_x = self.x + self.w + pad <= other.x or other.x + other.w + pad <= self.x
        apart_y = self.y + self.h + pad <= other.y or other.y + other.h + pad <= self.y
        return not (apart_x or apart_y)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Arm:
    x: float           # base centre, pixels
    y: float
    reach: float       # max extension, covers whole table
    # radians, screen coords so +angle turns clockwise
    shoulder: float = 0.0    # upper arm, from +x
    elbow: float = 0.0       # forearm, relative to upper arm, 0 = straight

    @property
    def center(self) -> tuple[float, float]:
        return (self.x, self.y)

    @property
    def arm_base(self) -> tuple[float, float]:
        # RobotArm(scene.arm) reads this
        return (self.x, self.y)

    @property
    def upper(self) -> float:
        # equal links, claw reaches 0..reach
        return self.reach / 2

    @property
    def fore(self) -> float:
        return self.reach / 2

    def elbow_point(self) -> tuple[float, float]:
        ex = self.x + self.upper * math.cos(self.shoulder)
        ey = self.y + self.upper * math.sin(self.shoulder)
        return (ex, ey)

    def claw_point(self) -> tuple[float, float]:
        ex, ey = self.elbow_point()
        heading = self.shoulder + self.elbow
        cx = ex + self.fore * math.cos(heading)
        cy = ey + self.fore * math.sin(heading)
        return (cx, cy)

    def distance_to(self, px: float, py: float) -> float:
        return math.hypot(px - self.x, py - self.y)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Lighting:
    """Multiplicative lighting: a linear gradient plus an optional spotlight."""
    angle: float = 0.0       # gradient direction, radians
    gradient: float = 0.0    # gain varies by +/- this across the image
    spot_x: float = 0.0
    spot_y: float = 0.0
    spot_sigma: float = 1.0
    spot_amp: float = 0.0    # >0 brighter spot, <0 shadowy patch, 0 none

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Scene:
    width: int
    height: int
    seed: int
    boxes: list[Box]
    arm: Arm
    objects: list[SceneObject] = field(default_factory=list)
    lighting: Lighting = field(default_factory=Lighting)
    noise_std: float = 0.0
    noise_seed: int = 0
    table_grain: float = 0.0
    # held by claw, off table, not rendered
    carried: SceneObject | None = None

    def grab(self) -> SceneObject | None:
        """Topmost object under claw, None if claw full or nothing there"""
        if self.carried is not None:
            return None

        cx, cy = self.arm.claw_point()
        under = []
        for o in self.objects:
            if math.hypot(o.x - cx, o.y - cy) <= o.size:
                under.append(o)

        if not under:
            return None

        obj = max(under, key=lambda o: o.z)
        self.objects.remove(obj)
        self.carried = obj
        return obj

    def release(self) -> SceneObject | None:
        """Drops held object at claw, lands on top"""
        obj = self.carried
        if obj is None:
            return None

        obj.x, obj.y = self.arm.claw_point()
        heights = [o.z for o in self.objects]
        obj.z = max(heights, default=0) + 1
        self.objects.append(obj)
        self.carried = None
        return obj

    def get(self, obj_id: int) -> SceneObject:
        for o in self.objects:
            if o.id == obj_id:
                return o
        raise KeyError(obj_id)

    def find(self, colour: str | None = None, shape: str | None = None) -> list[SceneObject]:
        """Ground-truth lookup, e.g. ``scene.find("red", "square")``."""
        return [o for o in self.objects
                if (colour is None or o.colour == colour)
                and (shape is None or o.shape == shape)]

    def objects_in_box(self) -> list[SceneObject]:
        # in any box
        return [o for o in self.objects if any(b.contains(o.x, o.y) for b in self.boxes)]

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "seed": self.seed,
            "boxes": [b.to_dict() for b in self.boxes],
            "arm": self.arm.to_dict(),
            "objects": [o.to_dict() for o in self.objects],
            "lighting": self.lighting.to_dict(),
            "noise_std": self.noise_std,
            "noise_seed": self.noise_seed,
            "table_grain": self.table_grain,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Scene":
        return cls(
            width=d["width"],
            height=d["height"],
            seed=d["seed"],
            boxes=[Box(**b) for b in d["boxes"]],
            arm=Arm(**d["arm"]),
            objects=[SceneObject.from_dict(o) for o in d["objects"]],
            lighting=Lighting(**d["lighting"]),
            noise_std=d["noise_std"],
            noise_seed=d["noise_seed"],
            table_grain=d.get("table_grain", 0.0),
        )
