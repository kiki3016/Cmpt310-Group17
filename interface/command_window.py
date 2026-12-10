"""Window showing a scene, sends commands through pipeline, plays arm steps"""
import pygame

from pipeline import Pipeline, PipelineResult
from sim import SceneConfig, SceneGenerator

from .arm_runner import ArmRunner
from .scene_view import SceneView
from .text_box import TextBox

TITLE = "Command window"
FONT_SIZE = 22
INPUT_HEIGHT = 28
STATUS_HEIGHT = 28
STATUS_BACKGROUND = (0, 0, 0)
STATUS_COLOUR = (200, 200, 200)
PADDING = 6
FPS = 60


class CommandWindow:

    def __init__(self, seed: int | None = None, config: SceneConfig | None = None,
                 perspective_view: bool = False):
        pygame.init()
        self._generator = SceneGenerator(config, seed=seed)
        self._pipeline = Pipeline.connected()
        self._font = pygame.font.Font(None, FONT_SIZE)
        self._status = ""
        self._task: ArmRunner | None = None
        self._clock = pygame.time.Clock()
        self._perspective_view = perspective_view

        scene = self._generator.generate()
        self._view = SceneView(scene, perspective_view=self._perspective_view)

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
            if self._task is not None:
                running = self._animate()
            else:
                event = pygame.event.wait()
                running = self._handle(event)

        pygame.quit()

    def _animate(self) -> bool:
        """One arm frame, only quit keys work while moving"""
        self._task.step()
        if self._task.done:
            self._task = None

        self._clock.tick(FPS)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return False

        return True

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
        self._view = SceneView(scene, perspective_view=self._perspective_view)
        self._status = ""

    def _run_command(self, text: str):
        result = self._pipeline.run(text, self._view.scene)

        circles = []
        for target in result.targets:
            circles.append((target.x, target.y, target.size))
        self._view.mark(circles)

        self._status = self._describe(result)

        if result.steps:
            self.run_arm(result.steps)

    def run_arm(self, steps: list[tuple]):
        # arm module steps, see ArmRunner
        self._task = ArmRunner(self._view, steps)

    def _describe(self, result: PipelineResult) -> str:
        command = result.command
        words = []
        if command.select_all:
            words.append("all")
        if command.colour is not None:
            words.append(command.colour)
        if command.shape is not None:
            words.append(command.shape)

        target = " ".join(words) or "nothing named"
        if command.destination_side is not None:
            target = f"{target} -> {command.destination_side} box"
        elif command.destination is not None:
            target = f"{target} -> {command.destination}"

        if result.problem is not None:
            return f"{target}: {result.problem}"

        count = len(result.targets)
        noun = "target" if count == 1 else "targets"
        return f"{target}: {count} {noun}"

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
