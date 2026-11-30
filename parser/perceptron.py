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
