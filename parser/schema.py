"""The values the parser understands and the result it returns"""
from dataclasses import dataclass

# Match scene generator labels
COLOURS = ("red", "orange", "yellow", "green", "blue", "purple")
SHAPES = ("square", "circle", "triangle")
DESTINATIONS = ("box",)

# pick by size
SIZES = ("largest", "smallest")
# all or count
QUANTITIES = ("all", "1", "2", "3")
# table spot, nearest/farthest from arm
LOCATIONS = ("left", "right", "top", "bottom", "middle", "nearest", "farthest")
# which box, matches sim box.side
BOX_SIDES = ("top", "bottom", "left", "right")

# tagger labels
TAGS = ("COLOUR", "SHAPE", "DEST", "SIZE", "QUANT", "NEG", "LOC", "O")


@dataclass(frozen=True)
class ParsedCommand:
    colour: str | None = None
    shape: str | None = None
    destination: str | None = None

    # optional, old code fine
    size: str | None = None
    quantity: int | None = None
    select_all: bool = False
    exclude_colour: str | None = None
    exclude_shape: str | None = None
    location: str | None = None
    # "left box" -> "left", None = any box
    destination_side: str | None = None
    # shape not in scene, e.g. hexagon
    unsupported_shape: str | None = None
