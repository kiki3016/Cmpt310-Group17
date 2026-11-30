"""Turns a command like "put the red square in the box" into a ParsedCommand"""
from .lexicon import Lexicon
from .schema import BOX_SIDES, ParsedCommand
from .taggers import PerceptronTagger
from .tokenizer import Tokenizer


class CommandParser:

    def __init__(self):
        self._tokenizer = Tokenizer()
        self._lexicon = Lexicon()
        self._tagger = PerceptronTagger.load()

    def parse(self, text: str) -> ParsedCommand:
        words = self._tokenizer.tokenize(text)
        tags = self._tagger.tag(words)
        next_tags = tags[1:] + [None]

        slots = {}
        negated = False
        plural = False

        for word, tag, next_tag in zip(words, tags, next_tags):
            if tag == "O":
                continue

            # model picks the tag, lexicon only gives the value
            entry = self._lexicon.lookup(word)
            known = entry is not None and entry.tag == tag
            value = entry.value if known else word

            if tag == "NEG":
                negated = True
            elif tag == "COLOUR":
                field = "exclude_colour" if negated else "colour"
                slots.setdefault(field, value)
            elif tag == "SHAPE" and not (known and entry.supported):
                slots.setdefault("unsupported_shape", value)
            elif tag == "SHAPE":
                field = "exclude_shape" if negated else "shape"
                slots.setdefault(field, value)
                if not negated and self._lexicon.is_plural(word):
                    plural = True
            elif tag == "DEST":
                slots.setdefault("destination", value)
            elif tag == "LOC" and next_tag == "DEST":
                if value in BOX_SIDES:
                    slots.setdefault("destination_side", value)
            elif tag == "LOC":
                slots.setdefault("location", value)
            elif tag == "SIZE":
                slots.setdefault("size", value)
            elif tag == "QUANT" and value == "all":
                slots["select_all"] = True
            elif tag == "QUANT" and value.isdigit():
                slots.setdefault("quantity", int(value))

        # "two circles" -> two, not all
        if plural and "quantity" not in slots:
            slots["select_all"] = True

        return ParsedCommand(**slots)
