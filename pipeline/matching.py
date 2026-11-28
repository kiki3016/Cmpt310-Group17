"""Picks targets and box from what seeing found"""
from parser import ParsedCommand

from .contracts import SeenBox, SeenObject


class CommandMatcher:

    def targets(self, command: ParsedCommand, objects: list[SeenObject]) -> list[SeenObject]:
        # nothing asked for
        if not self._asks_for_objects(command):
            return []

        matches = []
        for obj in objects:
            if self._wanted(command, obj):
                matches.append(obj)

        if command.select_all:
            return matches

        count = command.quantity or 1
        return matches[:count]

    def box(self, command: ParsedCommand, boxes: list[SeenBox]) -> SeenBox | None:
        for box in boxes:
            # no side given = any box
            if command.destination_side is None or box.side == command.destination_side:
                return box

        return None

    def _asks_for_objects(self, command: ParsedCommand) -> bool:
        # hexagon etc. can't exist in scene
        if command.unsupported_shape is not None:
            return False

        named = command.colour is not None or command.shape is not None
        return named or command.select_all

    def _wanted(self, command: ParsedCommand, obj: SeenObject) -> bool:
        if command.colour is not None and obj.colour != command.colour:
            return False
        if command.shape is not None and obj.shape != command.shape:
            return False

        return not self._excluded(command, obj)

    def _excluded(self, command: ParsedCommand, obj: SeenObject) -> bool:
        # "not the purple circle" drops purple circles only, not all purple
        if command.exclude_colour is None and command.exclude_shape is None:
            return False
        if command.exclude_colour is not None and obj.colour != command.exclude_colour:
            return False
        if command.exclude_shape is not None and obj.shape != command.exclude_shape:
            return False

        return True
