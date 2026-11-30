"""Draw a scene, circle seen targets, arm on top"""
import pygame

from sim import Scene, array_to_surface, draw_arm, draw_object, render

HIGHLIGHT_COLOUR = (0, 0, 0)
OUTLINE_WIDTH = 2
OUTLINE_GAP = 3


class SceneView:

    def __init__(self, scene: Scene):
        self.scene = scene
        # (x, y, radius) from seeing module
        self._marks: list[tuple[float, float, float]] = []
        self.refresh()

    def refresh(self):
        # re-render after objects move
        image = render(self.scene)
        self._image = array_to_surface(image)

    def mark(self, circles: list[tuple[float, float, float]]):
        self._marks = list(circles)

    def draw(self, surface: pygame.Surface):
        surface.blit(self._image, (0, 0))

        for x, y, radius in self._marks:
            pygame.draw.circle(surface, HIGHLIGHT_COLOUR, (x, y), radius + OUTLINE_GAP, OUTLINE_WIDTH)

        # held object not in camera image, draw at claw
        if self.scene.carried is not None:
            draw_object(surface, self.scene.carried)

        draw_arm(surface, self.scene.arm)
