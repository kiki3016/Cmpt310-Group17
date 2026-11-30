"""Pick canvas and complexity before first scene"""
import pygame

from sim import CANVAS_PRESETS, COMPLEXITY_PRESETS

TITLE = "Start"
SIZE = (380, 150)
FONT_SIZE = 26
HINT_SIZE = 20
LINE_HEIGHT = 34
PADDING = 16
BACKGROUND = (30, 30, 30)
TEXT_COLOUR = (150, 150, 150)
SELECTED_COLOUR = (255, 255, 255)
HINT = "up/down pick, left/right change, enter start"
ENTER_KEYS = (pygame.K_RETURN, pygame.K_KP_ENTER)


class MenuOption:

    def __init__(self, label: str, choices: list[str], default: str):
        self.label = label
        self.choices = choices
        self.index = choices.index(default)

    @property
    def value(self) -> str:
        return self.choices[self.index]

    def step(self, delta: int):
        count = len(self.choices)
        self.index = (self.index + delta) % count


class StartMenu:

    def __init__(self):
        pygame.init()
        self._font = pygame.font.Font(None, FONT_SIZE)
        self._hint_font = pygame.font.Font(None, HINT_SIZE)
        self._screen = pygame.display.set_mode(SIZE)
        pygame.display.set_caption(TITLE)

        # labels match SceneConfig.from_presets args
        self._options = [
            MenuOption("canvas", list(CANVAS_PRESETS), "medium"),
            MenuOption("complexity", list(COMPLEXITY_PRESETS), "normal"),
        ]
        self._selected = 0

    def run(self) -> dict[str, str] | None:
        """Returns picked presets, None if closed"""
        while True:
            self._draw()
            event = pygame.event.wait()

            if event.type == pygame.QUIT:
                pygame.quit()
                return None

            if event.type != pygame.KEYDOWN:
                continue

            if event.key == pygame.K_ESCAPE:
                pygame.quit()
                return None

            if event.key in ENTER_KEYS:
                return self._picked()

            self._handle_key(event.key)

    def _picked(self) -> dict[str, str]:
        picked = {}
        for option in self._options:
            picked[option.label] = option.value

        return picked

    def _handle_key(self, key: int):
        count = len(self._options)
        option = self._options[self._selected]

        if key == pygame.K_UP:
            self._selected = (self._selected - 1) % count
        elif key == pygame.K_DOWN:
            self._selected = (self._selected + 1) % count
        elif key == pygame.K_LEFT:
            option.step(-1)
        elif key == pygame.K_RIGHT:
            option.step(1)

    def _draw(self):
        self._screen.fill(BACKGROUND)

        for row, option in enumerate(self._options):
            colour = SELECTED_COLOUR if row == self._selected else TEXT_COLOUR
            text = f"{option.label}:  < {option.value} >"
            rendered = self._font.render(text, True, colour)
            position = (PADDING, PADDING + row * LINE_HEIGHT)
            self._screen.blit(rendered, position)

        hint = self._hint_font.render(HINT, True, TEXT_COLOUR)
        hint_top = SIZE[1] - PADDING - hint.get_height()
        self._screen.blit(hint, (PADDING, hint_top))

        pygame.display.flip()
