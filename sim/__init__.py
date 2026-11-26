"""2D tabletop simulator: scene model, random generator and renderer."""
from .config import COLOURS, SHAPES, SceneConfig
from .generator import SceneGenerator
from .render import BOX_ID, array_to_surface, draw_arm, object_labels, render, render_id_map
from .scene import Arm, Box, Lighting, Scene, SceneObject

__all__ = [
    "COLOURS", "SHAPES", "SceneConfig", "SceneGenerator",
    "BOX_ID", "array_to_surface", "draw_arm", "object_labels", "render", "render_id_map",
    "Arm", "Box", "Lighting", "Scene", "SceneObject",
]
