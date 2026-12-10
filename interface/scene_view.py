"""Draw a scene, circle seen targets, arm on top"""
import pygame

from sim import Scene, array_to_surface, draw_arm, draw_object, render

from . import perspective

HIGHLIGHT_COLOUR = (0, 0, 0)
OUTLINE_WIDTH = 2
OUTLINE_GAP = 3


class SceneView:

    def __init__(self, scene: Scene, perspective_view: bool = False):
        self.scene = scene
        self._perspective_view = perspective_view
        # (x, y, radius) from seeing module
        self._marks: list[tuple[float, float, float]] = []
        self.refresh()

    def refresh(self):
        # re-render after objects move
        if self._perspective_view:
            self._image = perspective.render_scene(self.scene)
        else:
            image = render(self.scene)
            self._image = array_to_surface(image)

    def mark(self, circles: list[tuple[float, float, float]]):
        self._marks = list(circles)

    def draw(self, surface: pygame.Surface):
        surface.blit(self._image, (0, 0))

        for x, y, radius in self._marks:
            if self._perspective_view:
                r = radius + OUTLINE_GAP
                left, top = perspective.project(self.scene, x - r, y - r)
                rect = pygame.Rect(left, top, round(2 * r), round(2 * r * perspective.DEPTH_SCALE))
                pygame.draw.ellipse(surface, HIGHLIGHT_COLOUR, rect, OUTLINE_WIDTH)
            else:
                pygame.draw.circle(surface, HIGHLIGHT_COLOUR, (x, y), radius + OUTLINE_GAP, OUTLINE_WIDTH)

        # held object not in camera image, draw at claw
        if self.scene.carried is not None:
            if self._perspective_view:
                perspective.draw_object(surface, self.scene, self.scene.carried, height=8)
            else:
                draw_object(surface, self.scene.carried)

        if self._perspective_view:
            perspective.draw_arm(surface, self.scene, self.scene.arm)
        else:
            draw_arm(surface, self.scene.arm)
