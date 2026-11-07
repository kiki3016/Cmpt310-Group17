"""Averaged perceptron over sparse feature ids"""


class Perceptron:

    def __init__(self, labels: list[str], weights: list[list[float]]):
        # ties go to first label
        self.labels = labels
        # it's uhhhh weights[feature_id][label_index]
        self._weights = weights

    def scores(self, feature_ids: list[int]) -> list[float]:
        totals = [0.0] * len(self.labels)

        for feature_id in feature_ids:
            row = self._weights[feature_id]
            for label_index in range(len(self.labels)):
                totals[label_index] += row[label_index]

        return totals

    def predict(self, feature_ids: list[int]) -> str:
        totals = self.scores(feature_ids)
        best_index = totals.index(max(totals))

        return self.labels[best_index]

    def weight(self, feature_id: int, label: str) -> float:
        label_index = self.labels.index(label)

        return self._weights[feature_id][label_index]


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

    def averaged_model(self) -> Perceptron:
        """Weights averaged over every training step so far"""
        averaged = []

        for feature_id in range(len(self._weights)):
            row = []
            for label_index in range(len(self.labels)):
                weight = self._weights[feature_id][label_index]
                correction = self._step_weighted[feature_id][label_index] / self._step
                row.append(weight - correction)

            averaged.append(row)

        return Perceptron(self.labels, averaged)
