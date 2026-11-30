"""Labels each token with a schema tag using the saved perceptron"""
import json
from pathlib import Path

from .features import UNKNOWN, FeatureExtractor, FeatureIndexer
from .perceptron import Perceptron

# made by python -m parser.training
MODEL = Path(__file__).parent / "model.json"


class PerceptronTagger:

    def __init__(self, indexer: FeatureIndexer, model: Perceptron):
        self.indexer = indexer
        self.model = model

    @classmethod
    def load(cls, path: Path = MODEL) -> "PerceptronTagger":
        text = path.read_text(encoding="utf-8")
        saved = json.loads(text)

        names = list(saved["weights"])
        weights = list(saved["weights"].values())

        indexer = FeatureIndexer(FeatureExtractor(), names)
        model = Perceptron(saved["labels"], weights)
        return cls(indexer, model)

    def tag(self, tokens: list[str]) -> list[str]:
        known = []
        for token in tokens:
            if self.indexer.contains(f"word={token}"):
                known.append(token)
            else:
                known.append(UNKNOWN)

        encoded = self.indexer.encode(known)

        labels = []
        for feature_ids in encoded:
            label = self.model.predict(feature_ids)
            labels.append(label)

        return labels
