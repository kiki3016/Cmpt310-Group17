"""Turns a command like "put the red square in the box" into a ParsedCommand"""
from .schema import BOX_SIDES, ParsedCommand
from .tokenizer import Tokenizer
from .vocabulary import Vocabulary


class CommandParser:

    def __init__(self):
        self._tokenizer = Tokenizer()
        self._vocabulary = Vocabulary()

    def parse(self, text: str) -> ParsedCommand:
        words = self._tokenizer.tokenize(text)
        slots = {}

        for position, word in enumerate(words):
            match = self._vocabulary.lookup(word)
            if match is None:
                continue

            slot, label = match

            # first mention wins, so "red then blue" keeps red
            if slot not in slots:
                slots[slot] = label

            # "squares" -> every match
            if slot == "shape" and self._vocabulary.is_plural(word):
                slots["select_all"] = True

            # "left box" -> left
            if slot == "destination" and position > 0:
                previous = words[position - 1]
                if previous in BOX_SIDES and "destination_side" not in slots:
                    slots["destination_side"] = previous

        return ParsedCommand(**slots)
