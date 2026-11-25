"""Window showing a scene, highlights objects matching typed commands"""
import pygame

from parser import CommandParser, ParsedCommand
from sim import SceneGenerator, SceneObject

from .scene_view import SceneView
from .text_box import TextBox

TITLE = "Command window"
FONT_SIZE = 22
INPUT_HEIGHT = 28
STATUS_HEIGHT = 28
STATUS_BACKGROUND = (0, 0, 0)
STATUS_COLOUR = (200, 200, 200)
PADDING = 6


class CommandWindow:

    def __init__(self, seed: int | None = None):
        pygame.init()
        self._generator = SceneGenerator(seed=seed)
        self._parser = CommandParser()
        self._font = pygame.font.Font(None, FONT_SIZE)
        self._status = ""

        scene = self._generator.generate()
        self._view = SceneView(scene)

        window_height = scene.height + INPUT_HEIGHT + STATUS_HEIGHT
        self._screen = pygame.display.set_mode((scene.width, window_height))
        pygame.display.set_caption(TITLE)

        input_rect = pygame.Rect(0, scene.height, scene.width, INPUT_HEIGHT)
        self._text_box = TextBox(input_rect, self._font)

        status_top = scene.height + INPUT_HEIGHT
        self._status_rect = pygame.Rect(0, status_top, scene.width, STATUS_HEIGHT)

    def run(self):
        running = True
        while running:
            self._draw()
            event = pygame.event.wait()
            running = self._handle(event)

        pygame.quit()

    def _handle(self, event: pygame.event.Event) -> bool:
        """Returns False when window should close"""
        if event.type == pygame.QUIT:
            return False

        if event.type != pygame.KEYDOWN:
            return True

        if event.key == pygame.K_ESCAPE:
            return False

        if event.key == pygame.K_TAB:
            self._new_scene()
            return True

        text = self._text_box.handle_key(event)
        if text is not None:
            self._run_command(text)

        return True

    def _new_scene(self):
        scene = self._generator.generate()
        self._view = SceneView(scene)
        self._status = ""

    def _run_command(self, text: str):
        command = self._parser.parse(text)
        matches = self._find_matches(command)

        match_ids = [obj.id for obj in matches]
        self._view.highlight(match_ids)

        self._status = self._describe(command, len(matches))

    def _find_matches(self, command: ParsedCommand) -> list[SceneObject]:
        # find(None, None) returns every object
        if not self._has_target(command):
            return []

        return self._view.scene.find(command.colour, command.shape)

    def _has_target(self, command: ParsedCommand) -> bool:
        return command.colour is not None or command.shape is not None

    def _describe(self, command: ParsedCommand, match_count: int) -> str:
        if not self._has_target(command):
            return "no colour or shape recognised"

        words = []
        if command.colour is not None:
            words.append(command.colour)
        if command.shape is not None:
            words.append(command.shape)

        target = " ".join(words)
        if command.destination is not None:
            target = f"{target} -> {command.destination}"

        noun = "match" if match_count == 1 else "matches"
        return f"{target}: {match_count} {noun}"

    def _draw(self):
        self._view.draw(self._screen)
        self._text_box.draw(self._screen)
        self._draw_status()
        pygame.display.flip()

    def _draw_status(self):
        pygame.draw.rect(self._screen, STATUS_BACKGROUND, self._status_rect)

        rendered = self._font.render(self._status, True, STATUS_COLOUR)
        position = (self._status_rect.x + PADDING, self._status_rect.y + PADDING)
        self._screen.blit(rendered, position)
