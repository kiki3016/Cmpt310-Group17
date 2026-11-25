"""The values the parser understands and the result it returns"""
from dataclasses import dataclass

# Match scene generator labels
COLOURS = ("red", "orange", "yellow", "green", "blue", "purple")
SHAPES = ("square", "circle", "triangle")
DESTINATIONS = ("box",)


@dataclass(frozen=True)
class ParsedCommand:
    colour: str | None = None
    shape: str | None = None
    destination: str | None = None
