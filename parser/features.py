"""Turn each token into feature strings, map features to integer ids"""

START = "<s>"
END = "</s>"
UNKNOWN = "<unk>"
CONTEXT_WINDOW = 2
AFFIX_LENGTHS = (2, 3)


class FeatureExtractor:

    def features(self, tokens: list[str], position: int) -> list[str]:
        word = tokens[position]
        features = ["bias", f"word={word}"]

        features += self._context(tokens, position)
        features += self._position_flags(tokens, position)
        features += self._affixes(word)

        return features

    def _context(self, tokens: list[str], position: int) -> list[str]:
        context = []

        for distance in range(1, CONTEXT_WINDOW + 1):
            previous = self._word_at(tokens, position - distance)
            context.append(f"prev{distance}={previous}")

        for distance in range(1, CONTEXT_WINDOW + 1):
            following = self._word_at(tokens, position + distance)
            context.append(f"next{distance}={following}")

        return context

    def _word_at(self, tokens: list[str], position: int) -> str:
        # outside sentence gets boundary marker
        if position < 0:
            return START

        if position >= len(tokens):
            return END

        return tokens[position]

    def _position_flags(self, tokens: list[str], position: int) -> list[str]:
        flags = []
        last = len(tokens) - 1

        if position == 0:
            flags.append("is_first")

        if position == last:
            flags.append("is_last")

        return flags

    def _affixes(self, word: str) -> list[str]:
        affixes = []

        for length in AFFIX_LENGTHS:
            # affix as long as word just repeats word=
            if len(word) <= length:
                continue

            affixes.append(f"pre{length}={word[:length]}")
            affixes.append(f"suf{length}={word[-length:]}")

        return affixes


class FeatureIndexer:

    def __init__(self, extractor: FeatureExtractor, names: list[str]):
        """Feature id = position in names, never grows afterwards"""
        self._extractor = extractor
        self._names = names
        self._ids: dict[str, int] = {}

        for feature_id, name in enumerate(names):
            self._ids[name] = feature_id

    def __len__(self) -> int:
        return len(self._ids)

    def name(self, feature_id: int) -> str:
        return self._names[feature_id]

    def contains(self, feature: str) -> bool:
        return feature in self._ids

    def encode(self, tokens: list[str]) -> list[list[int]]:
        """One list of active feature ids per token, unseen features dropped"""
        encoded = []

        for position in range(len(tokens)):
            features = self._extractor.features(tokens, position)
            ids = self._lookup(features)
            encoded.append(ids)

        return encoded

    def _lookup(self, features: list[str]) -> list[int]:
        ids = []

        for feature in features:
            feature_id = self._ids.get(feature)
            if feature_id is not None:
                ids.append(feature_id)

        return ids
