"""Draw a Scene to pixels with pygame (works headless, no window needed).

Main entry points:
    render(scene)              -> HxWx3 uint8 RGB image (the "camera" view)
    render(scene, clean=True)  -> same scene with no noise / lighting
    render_id_map(scene)       -> HxW uint8: 0 table, BOX_ID boxes, else object id
    object_labels(scene)       -> per-object ground truth incl. visible area/bbox
    draw_arm(surface, arm)     -> arm overlay on a pygame surface
"""
from __future__ import annotations

import math
import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

from .config import (ARM_JOINT_RGB, ARM_RGB, ARM_WIDTH, BOX_FLOOR_RGB, BOX_WALL_RGB, CLAW_LEN,
                     CLAW_SPREAD, TABLE_RGB)
from .scene import Arm, Box, Lighting, Scene, SceneObject

BOX_ID = 255


# ----------------------------------------------------------------- drawing

def draw_object(surface: pygame.Surface, obj: SceneObject, colour=None) -> None:
    c = obj.rgb if colour is None else colour
    if obj.shape == "circle":
        pygame.draw.circle(surface, c, (round(obj.x), round(obj.y)), max(1, round(obj.size)))
    else:
        pygame.draw.polygon(surface, c, obj.polygon())


def draw_box(surface: pygame.Surface, box: Box, wall=BOX_WALL_RGB, floor=BOX_FLOOR_RGB) -> None:
    rect = pygame.Rect(round(box.x), round(box.y), round(box.w), round(box.h))
    pygame.draw.rect(surface, floor, rect)
    pygame.draw.rect(surface, wall, rect, width=box.wall)


def draw_arm(surface: pygame.Surface, arm: Arm) -> None:
    # overlay, call after blitting camera image
    base = arm.center
    elbow = arm.elbow_point()
    claw = arm.claw_point()
    pygame.draw.line(surface, ARM_RGB, base, elbow, ARM_WIDTH)
    pygame.draw.line(surface, ARM_RGB, elbow, claw, ARM_WIDTH)
    # two prongs off forearm
    heading = arm.shoulder + arm.elbow
    for side in (-1, 1):
        angle = heading + side * CLAW_SPREAD
        tx = claw[0] + CLAW_LEN * math.cos(angle)
        ty = claw[1] + CLAW_LEN * math.sin(angle)
        pygame.draw.line(surface, ARM_RGB, claw, (tx, ty), ARM_WIDTH // 2)
    pygame.draw.circle(surface, ARM_JOINT_RGB, base, ARM_WIDTH)
    pygame.draw.circle(surface, ARM_JOINT_RGB, elbow, ARM_WIDTH // 2 + 2)


def surface_to_array(surface: pygame.Surface) -> np.ndarray:
    """pygame surface -> HxWx3 uint8 (pygame is column-major, so transpose)."""
    return np.ascontiguousarray(pygame.surfarray.array3d(surface).transpose(1, 0, 2))


def array_to_surface(arr: np.ndarray) -> pygame.Surface:
    """HxWx3 uint8 -> pygame surface."""
    return pygame.surfarray.make_surface(np.ascontiguousarray(arr.transpose(1, 0, 2)))


def object_mask(obj: SceneObject, width: int, height: int) -> np.ndarray:
    """Boolean HxW mask of the object drawn on its own (ignores occlusion)."""
    surf = pygame.Surface((width, height))
    surf.fill((0, 0, 0))
    draw_object(surf, obj, (255, 255, 255))
    return pygame.surfarray.array_red(surf).T > 0


# ----------------------------------------------------------------- rendering

def render_id_map(scene: Scene) -> np.ndarray:
    """HxW uint8 instance map in draw order: 0 table, BOX_ID boxes, else object id."""
    surf = pygame.Surface((scene.width, scene.height))
    surf.fill((0, 0, 0))
    for b in scene.boxes:
        draw_box(surf, b, wall=(BOX_ID,) * 3, floor=(BOX_ID,) * 3)
    for o in sorted(scene.objects, key=lambda o: o.z):
        draw_object(surf, o, (o.id,) * 3)
    return np.ascontiguousarray(pygame.surfarray.array_red(surf).T)


def lighting_gain(lighting: Lighting, width: int, height: int) -> np.ndarray:
    """HxW multiplicative gain map for uneven lighting."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    c, s = np.cos(lighting.angle), np.sin(lighting.angle)
    proj = (xx - width / 2) * c + (yy - height / 2) * s
    extent = width / 2 * abs(c) + height / 2 * abs(s)
    gain = 1.0 + lighting.gradient * proj / max(extent, 1e-6)
    if lighting.spot_amp:
        d2 = (xx - lighting.spot_x) ** 2 + (yy - lighting.spot_y) ** 2
        gain += lighting.spot_amp * np.exp(-d2 / (2 * lighting.spot_sigma ** 2))
    return np.clip(gain, 0.4, 1.6)


def render(scene: Scene, clean: bool = False, return_id_map: bool = False):
    """Render the camera image. Same scene -> same image (noise is seeded)."""
    surf = pygame.Surface((scene.width, scene.height))
    surf.fill(TABLE_RGB)
    for b in scene.boxes:
        draw_box(surf, b)
    for o in sorted(scene.objects, key=lambda o: o.z):
        draw_object(surf, o)
    img = surface_to_array(surf)
    id_map = render_id_map(scene) if (return_id_map or not clean) else None

    if not clean:
        rng = np.random.default_rng(scene.noise_seed)
        f = img.astype(np.float32)
        if scene.table_grain:
            ys = np.arange(scene.height, dtype=np.float32)
            p1, p2 = rng.uniform(0, 2 * np.pi, 2)
            grain = scene.table_grain * (np.sin(ys * 0.045 + p1) + 0.5 * np.sin(ys * 0.27 + p2))
            f += np.where(id_map == 0, grain[:, None], 0.0)[..., None]
        f *= lighting_gain(scene.lighting, scene.width, scene.height)[..., None]
        if scene.noise_std:
            f += rng.normal(0.0, scene.noise_std, f.shape).astype(np.float32)
        img = np.clip(f, 0, 255).astype(np.uint8)

    return (img, id_map) if return_id_map else img


# ----------------------------------------------------------------- labels

def object_labels(scene: Scene, id_map: np.ndarray | None = None) -> list[dict]:
    """Ground truth for every object, including how much of it is visible.

    bbox is (x, y, w, h) of the *visible* pixels, which is what a detector
    working from the image can be expected to find.
    """
    if id_map is None:
        id_map = render_id_map(scene)
    out = []
    for o in scene.objects:
        full = int(object_mask(o, scene.width, scene.height).sum())
        ys, xs = np.nonzero(id_map == o.id)
        vis = int(len(xs))
        bbox = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1),
                int(ys.max() - ys.min() + 1)) if vis else (0, 0, 0, 0)
        out.append({
            **o.to_dict(),
            "area_full": full,
            "area_visible": vis,
            "visible_frac": round(vis / full, 4) if full else 0.0,
            "bbox": bbox,
        })
    return out
