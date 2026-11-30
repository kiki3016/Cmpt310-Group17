"""Makes labelled commands from templates and lexicon words"""
import random

from ..features import UNKNOWN
from ..lexicon import Lexicon, WordList
from .dataset import LabelledCommand

UNKNOWN_RATE = 0.1

# placeholder -> tag
SLOTS = {
    "colour": "COLOUR",
    "shape": "SHAPE",
    "shapes": "SHAPE",
    "destination": "DEST",
    "size": "SIZE",
    "quantity": "QUANT",
    "neg": "NEG",
    "location": "LOC",
}

# placeholder words tagged O
FILLERS = {
    "verb": WordList(("put", "place", "move", "drop"), ("set", "toss")),
    "prep": WordList(("in", "into"), ("inside",)),
}

SEEN_TEMPLATES = (
    "{verb} the {colour} {shape} {prep} the {destination}",
    "{verb} the {size} {colour} {shape} {prep} the {destination}",
    "{verb} the {shape} that is {colour} {prep} the {destination}",
    "{verb} the {colour} one {prep} the {destination}",
    "{verb} the {size} {shape} {prep} the {destination}",
    "{verb} the {location} {shape} {prep} the {destination}",
    "{verb} the {colour} {shape} {prep} the {location} {destination}",
    "{verb} {quantity} {colour} {shapes} {prep} the {destination}",
    "{verb} {quantity} the {shapes} {prep} the {destination}",
    "{verb} the {shape} that is {neg} {colour} {prep} the {destination}",
    "{verb} the {shapes} {neg} the {colour} ones {prep} the {destination}",
    "{verb} {quantity} {neg} the {colour} ones {prep} the {destination}",
    "{verb} the {colour} {shape}",
    "{colour}",
    "{shape}",
    "{colour} {shape}",
)

# test_unseen only
HELD_OUT_TEMPLATES = (
    "the {colour} {shape} goes {prep} the {destination}",
    "{verb} the {shape} which is {colour} {prep} the {destination}",
    "{verb} {quantity} {neg} the {colour} ones {prep} the {location} {destination}",
    "{verb} the {size} {location} {shape} {prep} the {destination}",
    "{prep} the {destination} {verb} the {colour} {shape}",
)


class CommandGenerator:

    def __init__(self, seed: int = 310, all_words: bool = False):
        self._rng = random.Random(seed)
        self._lexicon = Lexicon()
        self._used = set()
        # parser trains on every word, experiment holds some out
        self._all_words = all_words

    def generate(self, train: int = 2000, test_seen: int = 500, test_unseen: int = 500) -> list[LabelledCommand]:
        commands = self._split("train", train)
        commands += self._split("test_seen", test_seen)
        commands += self._split("test_unseen", test_unseen)

        return commands

    def _split(self, split: str, count: int) -> list[LabelledCommand]:
        commands = []

        while len(commands) < count:
            command = self._sample(split)
            key = tuple(command.tokens)

            if key in self._used:
                continue
            if split == "test_unseen" and not command.unseen:
                continue

            self._used.add(key)
            commands.append(command)

        return commands

    def _sample(self, split: str) -> LabelledCommand:
        unseen_split = split == "test_unseen"
        hold_template = unseen_split and self._rng.random() < 0.5
        hold_words = unseen_split and self._rng.random() < 0.5

        templates = HELD_OUT_TEMPLATES if hold_template else SEEN_TEMPLATES
        template = self._rng.choice(templates)
        unseen = ["template"] if hold_template else []

        tokens = []
        labels = []
        for piece in template.split():
            if not piece.startswith("{"):
                tokens.append(piece)
                labels.append("O")
                continue

            name = piece[1:-1]
            pool = self._words(name, held_out=False)
            held_pool = self._words(name, held_out=True)
            held = hold_words and bool(held_pool) and self._rng.random() < 0.5

            if held:
                pool = held_pool
                unseen.append(name)

            word = self._rng.choice(pool)
            if name == "shapes":
                word += "s"

            tokens.append(word)
            labels.append(SLOTS.get(name, "O"))

        # teaches what an unseen word in each spot is
        if split == "train":
            for position in range(len(tokens)):
                if self._rng.random() < UNKNOWN_RATE:
                    tokens[position] = UNKNOWN

        text = " ".join(tokens)
        return LabelledCommand(text, tokens, labels, split, unseen)

    def _words(self, name: str, held_out: bool) -> list[str]:
        if name in FILLERS:
            word_list = FILLERS[name]
            seen = list(word_list.seen)
            held = list(word_list.held_out)
        else:
            seen = self._lexicon.words(SLOTS[name], held_out=False)
            held = self._lexicon.words(SLOTS[name], held_out=True)

        if held_out:
            return held
        if self._all_words:
            return seen + held

        return seen
