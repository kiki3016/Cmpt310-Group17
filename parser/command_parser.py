"""Turns a command like "put the red square in the box" into a ParsedCommand"""
from .schema import ParsedCommand
from .tokenizer import Tokenizer
from .vocabulary import Vocabulary


class CommandParser:

    def __init__(self):
        self._tokenizer = Tokenizer()
        self._vocabulary = Vocabulary()

    def parse(self, text: str) -> ParsedCommand:
        words = self._tokenizer.tokenize(text)
        slots = {}

        for word in words:
            match = self._vocabulary.lookup(word)
            if match is None:
                continue

            slot, label = match

            # first mention wins, so "red then blue" keeps red
            if slot not in slots:
                slots[slot] = label

        return ParsedCommand(**slots)
