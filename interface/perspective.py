"""A display-only, fixed 2.5D view of the top-down simulation."""
import math

import pygame

from sim import Arm, Scene, SceneObject, array_to_surface, render

DEPTH_SCALE = 0.72
HEIGHT_RATIO = 0.14


def project(scene: Scene, x: float, y: float, height: float = 0) -> tuple[int, int]:
    return round(x), round(scene.height * HEIGHT_RATIO + y * DEPTH_SCALE - height)


def shade(colour: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return tuple(min(255, round(component * factor)) for component in colour)


def draw_object(surface: pygame.Surface, scene: Scene, obj: SceneObject, height: float = 0):
    thickness = max(6, round(obj.size * 0.65))
    top_height = height + thickness
    dark = shade(obj.rgb, 0.65)
    if obj.shape == "circle":
        radius = obj.size
        x, y = project(scene, obj.x - radius, obj.y - radius, height)
        width = max(1, round(2 * radius))
        depth = max(1, round(2 * radius * DEPTH_SCALE))
        bottom = pygame.Rect(x, y, width, depth)
        top = bottom.move(0, -thickness)
        pygame.draw.ellipse(surface, dark, bottom)
        pygame.draw.rect(surface, dark, (x, top.centery, width, thickness))
        pygame.draw.ellipse(surface, shade(obj.rgb, 1.12), top)
    else:
        points = obj.polygon()
        if points is None:
            raise ValueError(f"Cannot draw shape {obj.shape!r}")
        bottom = [project(scene, x, y, height) for x, y in points]
        top = [project(scene, x, y, top_height) for x, y in points]
        for i in range(len(points)):
            j = (i + 1) % len(points)
            pygame.draw.polygon(surface, dark, (bottom[i], bottom[j], top[j], top[i]))
        pygame.draw.polygon(surface, shade(obj.rgb, 1.12), top)


def render_scene(scene: Scene) -> pygame.Surface:
    image = array_to_surface(render(scene))
    surface = pygame.Surface((scene.width, scene.height))
    surface.fill((46, 39, 34))
    table = pygame.transform.scale(image, (scene.width, round(scene.height * DEPTH_SCALE)))
    surface.blit(table, (0, round(scene.height * HEIGHT_RATIO)))

    for box in scene.boxes:
        corners = [(box.x, box.y), (box.x + box.w, box.y),
                   (box.x + box.w, box.y + box.h), (box.x, box.y + box.h)]
        bottom = [project(scene, x, y) for x, y in corners]
        top = [project(scene, x, y, 12) for x, y in corners]
        for i in range(4):
            j = (i + 1) % 4
            pygame.draw.polygon(surface, (78, 70, 63), (bottom[i], bottom[j], top[j], top[i]))
        pygame.draw.lines(surface, (184, 169, 147), True, top, max(2, box.wall // 2))

    for obj in sorted(scene.objects, key=lambda item: item.z):
        draw_object(surface, scene, obj)
    return surface


def draw_arm(surface: pygame.Surface, scene: Scene, arm: Arm):
    base = project(scene, *arm.center, 8)
    elbow = project(scene, *arm.elbow_point(), 20)
    claw = project(scene, *arm.claw_point(), 14)
    for start, end in ((base, elbow), (elbow, claw)):
        pygame.draw.line(surface, (35, 40, 45), start, end, 16)
        pygame.draw.line(surface, (174, 182, 188), start, end, 10)
        pygame.draw.line(surface, (224, 228, 230), start, end, 3)
    for point, radius in ((base, 13), (elbow, 10), (claw, 7)):
        pygame.draw.circle(surface, (40, 45, 50), point, radius)
        pygame.draw.circle(surface, (205, 155, 48), point, max(2, radius // 2))

    heading = arm.shoulder + arm.elbow
    x, y = arm.claw_point()
    for side in (-1, 1):
        angle = heading + side * 0.5
        tip = project(scene, x + 20 * math.cos(angle), y + 20 * math.sin(angle), 14)
        pygame.draw.line(surface, (55, 60, 65), claw, tip, 6)
