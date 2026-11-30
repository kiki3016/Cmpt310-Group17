"""Averaged perceptron training, gives the weights the parser loads"""
import random

from ..features import FeatureExtractor, FeatureIndexer
from ..perceptron import Perceptron
from ..schema import TAGS
from .dataset import LabelledCommand

# O first so all-zero scores pick O
LABELS = ["O"] + [tag for tag in TAGS if tag != "O"]


class PerceptronTrainer:

    def __init__(self, labels: list[str], feature_count: int):
        self.labels = labels
        self._weights = self._zeros(feature_count)
        # running sum of step * change, averaged weights computed at end
        self._step_weighted = self._zeros(feature_count)
        self._step = 1

    def _zeros(self, feature_count: int) -> list[list[float]]:
        table = []
        for _ in range(feature_count):
            table.append([0.0] * len(self.labels))

        return table

    def train_epoch(self, examples: list[tuple[list[int], str]]) -> int:
        """One pass over (feature_ids, correct_label) examples, returns mistake count"""
        # shares weight table, so sees every update
        current = Perceptron(self.labels, self._weights)
        mistakes = 0

        for feature_ids, correct in examples:
            predicted = current.predict(feature_ids)

            if predicted != correct:
                self._update(feature_ids, correct, 1)
                self._update(feature_ids, predicted, -1)
                mistakes += 1

            self._step += 1

        return mistakes

    def _update(self, feature_ids: list[int], label: str, change: int):
        label_index = self.labels.index(label)

        for feature_id in feature_ids:
            self._weights[feature_id][label_index] += change
            self._step_weighted[feature_id][label_index] += self._step * change

    def averaged_weights(self) -> list[list[float]]:
        """Weights averaged over every training step so far"""
        averaged = []

        for feature_id in range(len(self._weights)):
            row = []
            for label_index in range(len(self.labels)):
                weight = self._weights[feature_id][label_index]
                correction = self._step_weighted[feature_id][label_index] / self._step
                row.append(weight - correction)

            averaged.append(row)

        return averaged

    def averaged_model(self) -> Perceptron:
        weights = self.averaged_weights()
        return Perceptron(self.labels, weights)


def feature_names(extractor: FeatureExtractor, training_tokens: list[list[str]]) -> list[str]:
    """Every feature seen in training, first seen first"""
    names = []
    seen = set()

    for tokens in training_tokens:
        for position in range(len(tokens)):
            for feature in extractor.features(tokens, position):
                if feature not in seen:
                    seen.add(feature)
                    names.append(feature)

    return names


def train(training: list[LabelledCommand], epochs: int, seed: int) -> dict:
    """Saved model: labels and feature -> weight per label"""
    extractor = FeatureExtractor()
    training_tokens = [command.tokens for command in training]
    names = feature_names(extractor, training_tokens)
    indexer = FeatureIndexer(extractor, names)

    examples = []
    for command in training:
        encoded = indexer.encode(command.tokens)
        examples += zip(encoded, command.labels)

    trainer = PerceptronTrainer(LABELS, len(indexer))
    rng = random.Random(seed)
    for epoch in range(1, epochs + 1):
        rng.shuffle(examples)
        mistakes = trainer.train_epoch(examples)
        print(f"epoch {epoch}: {mistakes} mistakes")

    weights = dict(zip(names, trainer.averaged_weights()))
    return {"labels": LABELS, "weights": weights}
