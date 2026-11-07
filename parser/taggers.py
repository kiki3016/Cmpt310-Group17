"""Taggers that label each token COLOUR, SHAPE, DEST or O"""
import heapq
from collections import Counter, defaultdict

from .dataset import LabelledCommand
from .features import FeatureIndexer
from .perceptron import Perceptron

OUTSIDE = "O"


# baseline: known word gets its most common training label, unknown word gets O
class MostFrequentTagger:

    def __init__(self, training: list[LabelledCommand]):
        counts: dict[str, Counter] = defaultdict(Counter)

        for command in training:
            for token, label in zip(command.tokens, command.labels):
                counts[token][label] += 1

        self._best: dict[str, str] = {}
        for word, label_counts in counts.items():
            most_common = label_counts.most_common(1)
            self._best[word] = most_common[0][0]

    def tag(self, tokens: list[str]) -> list[str]:
        labels = []
        for token in tokens:
            label = self._best.get(token, OUTSIDE)
            labels.append(label)

        return labels


class PerceptronTagger:

    def __init__(self, indexer: FeatureIndexer, model: Perceptron):
        self.indexer = indexer
        self.model = model

    def tag(self, tokens: list[str]) -> list[str]:
        encoded = self.indexer.encode(tokens)

        labels = []
        for feature_ids in encoded:
            label = self.model.predict(feature_ids)
            labels.append(label)

        return labels


# training tokens for knn, identical feature vectors stored once with their label counts
class TokenMemory:

    def __init__(self, indexer: FeatureIndexer, training: list[LabelledCommand], max_k: int):
        self.max_k = max_k
        self._label_counts: dict[frozenset[int], Counter] = defaultdict(Counter)
        self._nearest_cache: dict[frozenset[int], list[Counter]] = {}

        for command in training:
            encoded = indexer.encode(command.tokens)
            for feature_ids, label in zip(encoded, command.labels):
                vector = frozenset(feature_ids)
                self._label_counts[vector][label] += 1

    def __len__(self) -> int:
        return len(self._label_counts)

    def nearest(self, vector: frozenset[int]) -> list[Counter]:
        """Label counts of the max_k closest stored vectors, nearest first"""
        cached = self._nearest_cache.get(vector)
        if cached is not None:
            return cached

        stored = self._label_counts.items()
        closest = heapq.nsmallest(self.max_k, stored, key=lambda item: self._distance(vector, item[0]))

        nearest = []
        for _, label_counts in closest:
            nearest.append(label_counts)

        self._nearest_cache[vector] = nearest
        return nearest

    @staticmethod
    def _distance(first: frozenset[int], second: frozenset[int]) -> int:
        # features in one vector but not the other (hamming distance)
        shared = len(first & second)
        return len(first) + len(second) - 2 * shared


class KNearestTagger:

    def __init__(self, indexer: FeatureIndexer, memory: TokenMemory, k: int):
        if k > memory.max_k:
            raise ValueError(f"k={k} is larger than memory max_k={memory.max_k}")

        self.indexer = indexer
        self.k = k
        self._memory = memory

    def tag(self, tokens: list[str]) -> list[str]:
        encoded = self.indexer.encode(tokens)

        labels = []
        for feature_ids in encoded:
            vector = frozenset(feature_ids)
            label = self._vote(vector)
            labels.append(label)

        return labels

    def _vote(self, vector: frozenset[int]) -> str:
        votes = Counter()
        taken = 0

        # duplicates count as separate neighbours until k tokens are taken
        for label_counts in self._memory.nearest(vector):
            for label, count in label_counts.items():
                used = min(count, self.k - taken)
                votes[label] += used
                taken += used

            if taken >= self.k:
                break

        # ties go to label added first, aka nearest
        winner = votes.most_common(1)
        return winner[0][0]
