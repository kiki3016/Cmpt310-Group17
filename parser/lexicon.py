"""Known words, tag, value, seen or held out"""
from dataclasses import dataclass

from .schema import COLOURS, DESTINATIONS, LOCATIONS, QUANTITIES, SHAPES, SIZES


@dataclass(frozen=True)
class WordList:
    seen: tuple[str, ...]
    # test_unseen only
    held_out: tuple[str, ...] = ()


# tag -> value -> words
# context decides: "red one" -> O, "right away" -> O
WORDS = {
    "COLOUR": {
        "red": WordList(("red", "crimson", "scarlet"), ("ruby", "cherry")),
        "orange": WordList(("orange", "tangerine"), ("amber", "apricot")),
        "yellow": WordList(("yellow", "golden"), ("lemon", "mustard")),
        "green": WordList(("green", "emerald"), ("jade", "olive")),
        "blue": WordList(("blue", "navy"), ("azure", "cobalt")),
        "purple": WordList(("purple", "violet"), ("lavender", "plum")),
    },
    "SHAPE": {
        "square": WordList(("square", "block", "cube", "tile"), ("cuboid", "brick")),
        "circle": WordList(("circle", "ball", "disc"), ("sphere", "orb", "ring")),
        "triangle": WordList(("triangle", "pyramid", "wedge"), ("cone",)),
    },
    "DEST": {
        "box": WordList(("box", "bin", "container"), ("crate", "basket")),
    },
    "SIZE": {
        "largest": WordList(("big", "large", "biggest", "largest"), ("huge", "giant")),
        "smallest": WordList(("small", "tiny", "smallest"), ("little", "mini")),
    },
    "QUANT": {
        "all": WordList(("all", "every", "each", "everything")),
        "1": WordList(("one",), ("single",)),
        "2": WordList(("two",), ("both", "pair")),
        "3": WordList(("three",)),
    },
    "NEG": {
        "not": WordList(("not", "except"), ("excluding", "without")),
    },
    "LOC": {
        "left": WordList(("left", "leftmost")),
        "right": WordList(("right", "rightmost")),
        "top": WordList(("top", "upper"), ("uppermost",)),
        "bottom": WordList(("bottom", "lower"), ("lowest",)),
        "middle": WordList(("middle", "centre", "center"), ("central",)),
        "nearest": WordList(("nearest", "closest"), ("nearer",)),
        "farthest": WordList(("farthest", "furthest"), ("remotest",)),
    },
}

# shapes not in scene, value = word
UNSUPPORTED_SHAPES = WordList(("hexagon", "star", "pentagon", "heart"), ("octagon", "oval", "crescent"))

# allowed values, NEG none
ALLOWED_VALUES = {
    "COLOUR": COLOURS,
    "SHAPE": SHAPES,
    "DEST": DESTINATIONS,
    "SIZE": SIZES,
    "QUANT": QUANTITIES,
    "LOC": LOCATIONS,
}


@dataclass(frozen=True)
class Entry:
    tag: str
    value: str
    held_out: bool
    # False = unsupported shape
    supported: bool = True


class Lexicon:

    def __init__(self, words: dict = WORDS, unsupported_shapes: WordList = UNSUPPORTED_SHAPES):
        self._entries: dict[str, Entry] = {}

        for tag, values in words.items():
            for value, word_list in values.items():
                self._add_list(word_list, tag, value)

        for word in unsupported_shapes.seen:
            self._add(word, Entry("SHAPE", word, held_out=False, supported=False))
        for word in unsupported_shapes.held_out:
            self._add(word, Entry("SHAPE", word, held_out=True, supported=False))

        self._check_values(words)

    def _add_list(self, word_list: WordList, tag: str, value: str):
        for word in word_list.seen:
            self._add(word, Entry(tag, value, held_out=False))

        for word in word_list.held_out:
            self._add(word, Entry(tag, value, held_out=True))

    def _add(self, word: str, entry: Entry):
        # one meaning per word
        if word in self._entries:
            raise ValueError(f"{word!r} is listed more than once")

        self._entries[word] = entry

    def _check_values(self, words: dict):
        for tag, allowed in ALLOWED_VALUES.items():
            listed = set(words.get(tag, {}))

            unknown = listed - set(allowed)
            if unknown:
                raise ValueError(f"{tag} has values not in schema: {sorted(unknown)}")

            # each value needs words
            missing = set(allowed) - listed
            if missing:
                raise ValueError(f"{tag} has no words for: {sorted(missing)}")

    def lookup(self, word: str) -> Entry | None:
        """Word or plural ("boxes" -> box), else None"""
        for form in self._singular_forms(word):
            entry = self._entries.get(form)
            if entry is not None:
                return entry

        return None

    def is_plural(self, word: str) -> bool:
        return word not in self._entries and self.lookup(word) is not None

    @staticmethod
    def _singular_forms(word: str) -> list[str]:
        forms = [word]

        if word.endswith("s"):
            forms.append(word[:-1])

        if word.endswith("es"):
            forms.append(word[:-2])

        return forms

    def words(self, tag: str, held_out: bool) -> list[str]:
        selected = []
        for word, entry in self._entries.items():
            if entry.tag == tag and entry.held_out == held_out:
                selected.append(word)

        return selected
