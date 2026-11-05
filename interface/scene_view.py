"""Draw a scene, outline correct objects"""
import pygame

from sim import Scene, array_to_surface, object_labels, render

HIGHLIGHT_COLOUR = (0, 0, 0)
OUTLINE_WIDTH = 2
OUTLINE_GAP = 3


class SceneView:

    def __init__(self, scene: Scene):
        self.scene = scene
        self._highlighted: list[int] = []

        image, id_map = render(scene, return_id_map=True)
        self._image = array_to_surface(image)

        labels = object_labels(scene, id_map)
        self._bboxes = {}
        for label in labels:
            self._bboxes[label["id"]] = label["bbox"]

    def highlight(self, object_ids: list[int]):
        self._highlighted = list(object_ids)

    def draw(self, surface: pygame.Surface):
        surface.blit(self._image, (0, 0))

        for object_id in self._highlighted:
            outline = self._outline_for(object_id)
            pygame.draw.rect(surface, HIGHLIGHT_COLOUR, outline, OUTLINE_WIDTH)

    def _outline_for(self, object_id: int) -> pygame.Rect:
        # bbox covers only the visible part of the object
        x, y, width, height = self._bboxes[object_id]
        outline = pygame.Rect(x, y, width, height)

        return outline.inflate(OUTLINE_GAP * 2, OUTLINE_GAP * 2)
