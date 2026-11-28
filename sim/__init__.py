"""2D tabletop simulator: scene model, random generator and renderer."""
from .config import CANVAS_PRESETS, COLOURS, COMPLEXITY_PRESETS, SHAPES, SceneConfig
from .generator import SceneGenerator
from .motion import ArmMove
from .render import BOX_ID, array_to_surface, draw_arm, draw_object, object_labels, render, render_id_map
from .scene import Arm, Box, Lighting, Scene, SceneObject

__all__ = [
    "CANVAS_PRESETS", "COLOURS", "COMPLEXITY_PRESETS", "SHAPES", "SceneConfig", "SceneGenerator",
    "BOX_ID", "array_to_surface", "draw_arm", "draw_object", "object_labels", "render", "render_id_map",
    "Arm", "ArmMove", "Box", "Lighting", "Scene", "SceneObject",
]
