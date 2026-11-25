"""Random tabletop scene generator.

    from sim import SceneGenerator, render
    gen = SceneGenerator(seed=310)
    scene = gen.generate()          # random, but reproducible from gen's seed
    scene = gen.generate(seed=42)   # exactly reproducible on its own
    img = render(scene)             # HxWx3 uint8 camera image
"""
from __future__ import annotations

import math

import numpy as np

from .config import COLOURS, SceneConfig
from .render import object_mask
from .scene import Box, Lighting, Scene, SceneObject


class SceneGenerator:
    def __init__(self, config: SceneConfig | None = None, seed: int | None = None):
        self.config = config or SceneConfig()
        self._rng = np.random.default_rng(seed)

    # ------------------------------------------------------------ public

    def generate(self, seed: int | None = None) -> Scene:
        if seed is None:
            seed = int(self._rng.integers(0, 2**31 - 1))
        rng = np.random.default_rng(seed)
        cfg = self.config

        box = self._place_box(rng)
        lighting = self._sample_lighting(rng)
        n = int(rng.integers(cfg.min_objects, cfg.max_objects + 1))

        objects: list[SceneObject] = []
        id_map = np.zeros((cfg.height, cfg.width), dtype=np.uint8)
        full_area: dict[int, int] = {}
        for _ in range(n):
            obj = self._place_object(rng, objects, box, id_map, full_area)
            if obj is None:  # table too crowded; keep what we have
                break
            objects.append(obj)

        return Scene(
            width=cfg.width,
            height=cfg.height,
            seed=seed,
            box=box,
            objects=objects,
            lighting=lighting,
            noise_std=cfg.noise_std,
            noise_seed=int(rng.integers(0, 2**31 - 1)),
            table_grain=cfg.table_grain,
        )

    # ------------------------------------------------------------ pieces

    def _place_box(self, rng: np.random.Generator) -> Box:
        cfg = self.config
        bw, bh = (int(v) for v in rng.integers(cfg.box_min, cfg.box_max + 1, size=2))
        m = cfg.box_margin
        side = str(rng.choice(["top", "left", "right"]))
        # stay out of the bottom strip where the arm base is
        y_max = cfg.height - m - bh - cfg.arm_keepout
        if side == "top":
            x, y = rng.uniform(m, cfg.width - m - bw), m
        elif side == "left":
            x, y = m, rng.uniform(m, max(m, y_max))
        else:
            x, y = cfg.width - m - bw, rng.uniform(m, max(m, y_max))
        return Box(float(x), float(y), float(bw), float(bh), side, cfg.box_wall)

    def _sample_lighting(self, rng: np.random.Generator) -> Lighting:
        cfg = self.config
        light = Lighting(
            angle=float(rng.uniform(0, 2 * math.pi)),
            gradient=float(rng.uniform(0, cfg.gradient_max)),
        )
        if rng.random() < cfg.spotlight_prob:
            light.spot_x = float(rng.uniform(0, cfg.width))
            light.spot_y = float(rng.uniform(0, cfg.height))
            light.spot_sigma = float(rng.uniform(0.15, 0.35) * cfg.width)
            light.spot_amp = float(rng.uniform(-1, 1) * cfg.spotlight_max)
        return light

    def _sample_rgb(self, rng: np.random.Generator, colour: str) -> tuple[int, int, int]:
        j = self.config.colour_jitter
        base = np.array(COLOURS[colour])
        rgb = np.clip(base + rng.integers(-j, j + 1, size=3), 0, 255)
        return tuple(int(v) for v in rgb)

    def _sample_size(self, rng: np.random.Generator) -> float:
        cfg = self.config
        # split range into equal bands, gap between
        total_gap = cfg.tier_gap * (cfg.size_tiers - 1)
        band = (cfg.max_size - cfg.min_size - total_gap) / cfg.size_tiers
        tier = int(rng.integers(cfg.size_tiers))
        low = cfg.min_size + tier * (band + cfg.tier_gap)
        high = low + band
        return float(rng.uniform(low, high))

    def _place_object(self, rng, objects, box, id_map, full_area) -> SceneObject | None:
        cfg = self.config
        shape = str(rng.choice(cfg.shapes))
        colour = str(rng.choice(cfg.colours))
        obj = SceneObject(
            id=len(objects) + 1,
            shape=shape,
            colour=colour,
            rgb=self._sample_rgb(rng, colour),
            x=0.0,
            y=0.0,
            size=self._sample_size(rng),
            rotation=float(rng.uniform(0, 360)) if (cfg.rotate and shape != "circle") else 0.0,
            z=len(objects),
        )
        rb = obj.bounding_radius
        want_overlap = bool(objects) and rng.random() < cfg.overlap_prob

        for attempt in range(cfg.max_placement_tries):
            # if a deliberate overlap keeps failing, fall back to free placement
            overlap = want_overlap and attempt < cfg.max_placement_tries // 2
            if overlap:
                other = objects[int(rng.integers(len(objects)))]
                ang = rng.uniform(0, 2 * math.pi)
                dist = (rb + other.bounding_radius) * rng.uniform(0.55, 0.95)
                obj.x = float(other.x + dist * math.cos(ang))
                obj.y = float(other.y + dist * math.sin(ang))
            else:
                obj.x = float(rng.uniform(cfg.margin + rb, cfg.width - cfg.margin - rb))
                obj.y = float(rng.uniform(cfg.margin + rb, cfg.height - cfg.margin - rb))

            if not self._valid(obj, objects, box, allow_overlap=overlap):
                continue

            # the new object goes on top: make sure nothing underneath is hidden too much
            mask = object_mask(obj, cfg.width, cfg.height)
            under = np.unique(id_map[mask])
            under = under[under != 0]
            if len(under):
                trial = id_map.copy()
                trial[mask] = obj.id
                if any((trial == u).sum() < cfg.min_visible * full_area[int(u)] for u in under):
                    continue
            id_map[mask] = obj.id
            full_area[obj.id] = int(mask.sum())
            return obj
        return None

    def _valid(self, obj, objects, box, allow_overlap: bool) -> bool:
        cfg = self.config
        rb = obj.bounding_radius
        if not (cfg.margin + rb <= obj.x <= cfg.width - cfg.margin - rb
                and cfg.margin + rb <= obj.y <= cfg.height - cfg.margin - rb):
            return False
        if box.distance_to(obj.x, obj.y) < rb + cfg.gap:
            return False
        ax, ay = cfg.arm_base
        if math.hypot(obj.x - ax, obj.y - ay) < cfg.arm_keepout + rb:
            return False
        if not allow_overlap:
            for o in objects:
                if math.hypot(obj.x - o.x, obj.y - o.y) < rb + o.bounding_radius + cfg.gap:
                    return False
        return True
