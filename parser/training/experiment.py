"""Train and score taggers: python -m parser.training.experiment [--data data/commands.jsonl] [--markdown out.md]"""
import argparse
import random

from ..features import FeatureExtractor, FeatureIndexer
from ..taggers import PerceptronTagger
from .baselines import KNearestTagger, MostFrequentTagger, TokenMemory
from .dataset import TEST_SPLITS, TRAIN, CommandDataset, LabelledCommand
from .evaluation import TagScores
from .report import ConsoleReport, MarkdownReport
from .trainer import PerceptronTrainer, feature_names

DEFAULT_DATA = "data/commands.jsonl"
SEED = 310
VALIDATION_FRACTION = 0.1
MAX_EPOCHS = 10
K_CHOICES = (1, 3, 5, 7, 9)
# O first so all-zero scores pick O
MODEL_LABELS = ["O", "COLOUR", "SHAPE", "DEST"]


class TaggerExperiment:

    def __init__(self, dataset: CommandDataset, seed: int = SEED):
        self.dataset = dataset
        self._rng = random.Random(seed)

        all_training = dataset.split(TRAIN)
        self.training, self.validation = self._split_validation(all_training)

        training_tokens = [command.tokens for command in self.training]
        extractor = FeatureExtractor()
        names = feature_names(extractor, training_tokens)
        self.indexer = FeatureIndexer(extractor, names)

        self.taggers = {}
        # tagger name -> list of (setting, validation accuracy)
        self.validation_history = {}
        self.chosen = {}
        self.perceptron_mistakes = []
        # (split, tagger name) -> TagScores
        self.scores = {}

    def _split_validation(self, commands: list[LabelledCommand]):
        shuffled = list(commands)
        self._rng.shuffle(shuffled)

        validation_size = int(len(shuffled) * VALIDATION_FRACTION)
        validation = shuffled[:validation_size]
        training = shuffled[validation_size:]

        return training, validation

    def run(self):
        self.taggers["most frequent"] = MostFrequentTagger(self.training)
        self.taggers["perceptron"] = self._train_perceptron()
        self.taggers["knn"] = self._train_knn()

        for split in TEST_SPLITS:
            commands = self.dataset.split(split)
            for name, tagger in self.taggers.items():
                self.scores[(split, name)] = score(tagger, commands)

    def _train_perceptron(self) -> PerceptronTagger:
        examples = self._examples()
        trainer = PerceptronTrainer(MODEL_LABELS, len(self.indexer))
        candidates = []

        for epoch in range(1, MAX_EPOCHS + 1):
            self._rng.shuffle(examples)
            mistakes = trainer.train_epoch(examples)
            self.perceptron_mistakes.append(mistakes)

            tagger = PerceptronTagger(self.indexer, trainer.averaged_model())
            candidates.append((epoch, tagger))

        return self._choose("perceptron", candidates)

    def _examples(self) -> list[tuple[list[int], str]]:
        """One (feature_ids, label) pair per training token"""
        examples = []

        for command in self.training:
            encoded = self.indexer.encode(command.tokens)
            for feature_ids, label in zip(encoded, command.labels):
                examples.append((feature_ids, label))

        return examples

    def _train_knn(self) -> KNearestTagger:
        # one shared memory, so neighbours are found once for every k
        largest_k = max(K_CHOICES)
        memory = TokenMemory(self.indexer, self.training, largest_k)

        candidates = []
        for k in K_CHOICES:
            tagger = KNearestTagger(self.indexer, memory, k)
            candidates.append((k, tagger))

        return self._choose("knn", candidates)

    def _choose(self, name: str, candidates: list):
        """Keep candidate with best validation accuracy, ties keep earlier one"""
        history = []
        best_setting = None
        best_tagger = None
        best_accuracy = -1.0

        for setting, tagger in candidates:
            accuracy = score(tagger, self.validation).accuracy()
            history.append((setting, accuracy))

            if accuracy > best_accuracy:
                best_setting = setting
                best_tagger = tagger
                best_accuracy = accuracy

        self.validation_history[name] = history
        self.chosen[name] = best_setting
        return best_tagger


def score(tagger, commands: list[LabelledCommand]) -> TagScores:
    scores = TagScores()

    for command in commands:
        predicted = tagger.tag(command.tokens)
        scores.add(command.labels, predicted)

    return scores


def main():
    argument_parser = argparse.ArgumentParser(prog="python -m parser.training.experiment")
    argument_parser.add_argument("--data", default=DEFAULT_DATA, help="labelled commands JSONL")
    argument_parser.add_argument("--seed", type=int, default=SEED, help="seed for validation split and shuffling")
    argument_parser.add_argument("--markdown", default=None, help="also write report tables to this .md file")
    arguments = argument_parser.parse_args()

    dataset = CommandDataset.load(arguments.data)
    experiment = TaggerExperiment(dataset, arguments.seed)
    experiment.run()

    ConsoleReport(experiment).print_all()

    if arguments.markdown is not None:
        MarkdownReport(experiment).write(arguments.markdown)
        print(f"\nwrote report tables to {arguments.markdown}")


if __name__ == "__main__":
    main()
