"""Words the parser recognises and the label each one maps to"""

# slot -> label -> words that mean it
SYNONYMS = {
    "colour": {
        "red": ("red", "crimson", "scarlet"),
        "orange": ("orange", "tangerine"),
        "yellow": ("yellow", "golden"),
        "green": ("green", "emerald"),
        "blue": ("blue", "navy"),
        "purple": ("purple", "violet"),
    },
    "shape": {
        "square": ("square", "block", "cube"),
        "circle": ("circle", "ball", "disc"),
        "triangle": ("triangle", "pyramid"),
    },
    "destination": {
        "box": ("box", "bin", "container"),
    },
}


class Vocabulary:

    def __init__(self, synonyms: dict = SYNONYMS):
        self._lookup: dict[str, tuple[str, str]] = {}

        for slot, labels in synonyms.items():
            for label, words in labels.items():
                for word in words:
                    self._add(word, slot, label)

    def _add(self, word: str, slot: str, label: str):
        # a word with two meanings would make parsing ambiguous
        if word in self._lookup:
            raise ValueError(f"{word!r} is listed more than once")

        self._lookup[word] = (slot, label)

    def lookup(self, word: str) -> tuple[str, str] | None:
        """Returns (slot, label) for a known word, or None"""
        return self._lookup.get(word)
