import numpy as np
import pygame

from interface.perspective import project, render_scene, shade
from interface.scene_view import SceneView
from sim import Arm, Box, Scene, SceneObject, render


def make_scene():
    objects = [
        SceneObject(1, "circle", "red", (200, 20, 20), 45, 70, 12),
        SceneObject(2, "square", "green", (20, 200, 20), 100, 70, 12),
        SceneObject(3, "triangle", "blue", (20, 20, 200), 155, 70, 12),
    ]
    return Scene(200, 180, 310, [Box(70, 115, 60, 40, "bottom")],
                 Arm(100, 175, 100), objects)


def test_perspective_draws_raised_objects_and_preserves_camera():
    scene = make_scene()
    camera = render(scene)
    view = render_scene(scene)

    for obj in scene.objects:
        thickness = max(6, round(obj.size * 0.65))
        assert view.get_at(project(scene, obj.x, obj.y, thickness))[:3] == shade(obj.rgb, 1.12)
    assert view.get_at(project(scene, 70, 115, 12))[:3] == (184, 169, 147)
    np.testing.assert_array_equal(render(scene), camera)


def test_perspective_view_refresh_and_arm_motion():
    scene = make_scene()
    view = SceneView(scene, perspective_view=True)
    first = pygame.Surface((scene.width, scene.height))
    view.draw(first)
    scene.arm.shoulder = 1.0
    moved = pygame.Surface(first.get_size())
    view.draw(moved)
    assert not np.array_equal(pygame.surfarray.array3d(first), pygame.surfarray.array3d(moved))

    scene.objects[0].x += 25
    view.refresh()
    refreshed = pygame.Surface(first.get_size())
    view.draw(refreshed)
    assert not np.array_equal(pygame.surfarray.array3d(moved), pygame.surfarray.array3d(refreshed))


def test_perspective_marks_are_projected():
    scene = make_scene()
    view = SceneView(scene, perspective_view=True)
    view.mark([(45, 70, 12)])
    surface = pygame.Surface((scene.width, scene.height))
    view.draw(surface)
    radius = 15
    x, y = project(scene, 45, 70 - radius)
    assert surface.get_at((x, y))[:3] == (0, 0, 0)


def test_perspective_draws_carried_object_during_motion():
    scene = make_scene()
    scene.carried = scene.objects.pop(0)
    scene.carried.x, scene.carried.y = scene.arm.claw_point()
    view = SceneView(scene, perspective_view=True)
    first = pygame.Surface((scene.width, scene.height))
    view.draw(first)

    scene.arm.shoulder = 0.7
    scene.carried.x, scene.carried.y = scene.arm.claw_point()
    moved = pygame.Surface(first.get_size())
    view.draw(moved)
    assert not np.array_equal(pygame.surfarray.array3d(first), pygame.surfarray.array3d(moved))
