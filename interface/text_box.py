"""One-line text input drawn in pygame window"""
import pygame

BACKGROUND = (30, 30, 30)
TEXT_COLOUR = (255, 255, 255)
PADDING = 6
PROMPT = "> "
CURSOR = "_"
ENTER_KEYS = (pygame.K_RETURN, pygame.K_KP_ENTER)


class TextBox:

    def __init__(self, rect: pygame.Rect, font: pygame.font.Font):
        self.rect = rect
        self.font = font
        self.text = ""

    def handle_key(self, event: pygame.event.Event) -> str | None:
        """Returns typed text when Enter is pressed, otherwise None"""
        if event.key in ENTER_KEYS:
            return self._submit()

        if event.key == pygame.K_BACKSPACE:
            self.text = self.text[:-1]
            return None

        # unicode empty for keys like shift and arrows
        typed = event.unicode
        if typed and typed.isprintable():
            self.text += typed

        return None

    def _submit(self) -> str | None:
        submitted = self.text.strip()
        self.text = ""

        # enter on empty box sends nothing
        if not submitted:
            return None

        return submitted

    def draw(self, surface: pygame.Surface):
        pygame.draw.rect(surface, BACKGROUND, self.rect)

        shown = PROMPT + self.text + CURSOR
        rendered = self.font.render(shown, True, TEXT_COLOUR)
        position = (self.rect.x + PADDING, self.rect.y + PADDING)
        surface.blit(rendered, position)
