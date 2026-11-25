"""Token-level precision, recall and F1 for tagger output"""
from collections import Counter

ENTITY_LABELS = ("COLOUR", "SHAPE", "DEST")


class TagScores:

    def __init__(self):
        self._true_positive = Counter()
        self._false_positive = Counter()
        self._false_negative = Counter()
        # (gold, predicted) -> count
        self._confusion = Counter()
        self.correct = 0
        self.total = 0

    def add(self, gold: list[str], predicted: list[str]):
        for gold_label, predicted_label in zip(gold, predicted):
            self.total += 1
            self._confusion[(gold_label, predicted_label)] += 1

            if gold_label == predicted_label:
                self.correct += 1
                self._true_positive[gold_label] += 1
                continue

            self._false_positive[predicted_label] += 1
            self._false_negative[gold_label] += 1

    def confusion(self, gold_label: str, predicted_label: str) -> int:
        return self._confusion[(gold_label, predicted_label)]

    def accuracy(self) -> float:
        return self._ratio(self.correct, self.total)

    def precision(self, label: str) -> float:
        found = self._true_positive[label] + self._false_positive[label]
        return self._ratio(self._true_positive[label], found)

    def recall(self, label: str) -> float:
        actual = self._true_positive[label] + self._false_negative[label]
        return self._ratio(self._true_positive[label], actual)

    def f1(self, label: str) -> float:
        return self._harmonic_mean(self.precision(label), self.recall(label))

    def micro(self) -> tuple[float, float, float]:
        """Precision, recall, F1 pooled over entity labels, O not scored"""
        true_positive = 0
        found = 0
        actual = 0

        for label in ENTITY_LABELS:
            true_positive += self._true_positive[label]
            found += self._true_positive[label] + self._false_positive[label]
            actual += self._true_positive[label] + self._false_negative[label]

        precision = self._ratio(true_positive, found)
        recall = self._ratio(true_positive, actual)
        f1 = self._harmonic_mean(precision, recall)

        return precision, recall, f1

    @staticmethod
    def _ratio(part: int, whole: int) -> float:
        # 0/0 reported as 0
        if whole == 0:
            return 0.0

        return part / whole

    @staticmethod
    def _harmonic_mean(precision: float, recall: float) -> float:
        if precision + recall == 0:
            return 0.0

        return 2 * precision * recall / (precision + recall)
