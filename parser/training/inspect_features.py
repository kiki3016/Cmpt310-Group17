"""Print feature and dataset stats: python -m parser.training.inspect_features [--data data/commands.jsonl]"""
import argparse
from collections import Counter

from ..features import FeatureExtractor, FeatureIndexer
from .dataset import LABELS, TEST_SPLITS, TRAIN, CommandDataset, LabelledCommand
from .trainer import feature_names

SLOT_NAMES = ("colour", "shape", "destination")
DEFAULT_DATA = "data/commands.jsonl"


class FeatureReport:

    def __init__(self, dataset: CommandDataset):
        self._dataset = dataset
        self._extractor = FeatureExtractor()
        self._splits = (TRAIN, *TEST_SPLITS)

        training = dataset.split(TRAIN)
        training_tokens = [command.tokens for command in training]
        names = feature_names(self._extractor, training_tokens)
        self._indexer = FeatureIndexer(self._extractor, names)

    def print_all(self):
        self.print_examples()
        self.print_sizes()
        self.print_label_distribution()
        self.print_unseen_words()

    def print_examples(self):
        examples = [
            self._dataset.split(TRAIN)[0],
            self._dataset.split("test_seen")[0],
            self._first_with_unseen_synonym(),
        ]

        for command in examples:
            self._print_command(command)

    def _first_with_unseen_synonym(self) -> LabelledCommand:
        for command in self._dataset.split("test_unseen"):
            for slot in SLOT_NAMES:
                if slot in command.unseen:
                    return command

        raise ValueError("no test_unseen command uses an unseen synonym")

    def _print_command(self, command: LabelledCommand):
        print(f"\n=== [{command.split}] {command.text!r}  unseen={command.unseen}")

        for position, token in enumerate(command.tokens):
            label = command.labels[position]
            features = self._extractor.features(command.tokens, position)
            dropped = []
            for feature in features:
                if not self._indexer.contains(feature):
                    dropped.append(feature)

            kept_count = len(features) - len(dropped)
            print(f"  {token:<10} {label:<7} kept {kept_count}/{len(features)}")
            print("    " + " ".join(features))

            if dropped:
                print("    dropped: " + " ".join(dropped))

    def print_sizes(self):
        print(f"\nfeature types (from train): {len(self._indexer)}")

        for split in self._splits:
            commands = self._dataset.split(split)
            token_count = 0
            for command in commands:
                token_count += len(command.tokens)

            print(f"  {split:<12} {len(commands):>5} commands  {token_count:>6} tokens")

    def print_label_distribution(self):
        print("\nlabel distribution")

        for split in self._splits:
            counts = Counter()
            for command in self._dataset.split(split):
                counts.update(command.labels)

            total = sum(counts.values())
            parts = []
            for label in LABELS:
                share = counts[label] / total
                parts.append(f"{label} {counts[label]} ({share:.1%})")

            print(f"  {split:<12} " + "  ".join(parts))

    def print_unseen_words(self):
        print("\ntest tokens whose word= feature was never seen in training")

        for split in TEST_SPLITS:
            total = 0
            unseen = 0
            for command in self._dataset.split(split):
                for token in command.tokens:
                    total += 1
                    if not self._indexer.contains(f"word={token}"):
                        unseen += 1

            print(f"  {split:<12} {unseen}/{total} ({unseen / total:.1%})")


def main():
    argument_parser = argparse.ArgumentParser(prog="python -m parser.training.inspect_features")
    argument_parser.add_argument("--data", default=DEFAULT_DATA, help="labelled commands JSONL")
    arguments = argument_parser.parse_args()

    dataset = CommandDataset.load(arguments.data)
    report = FeatureReport(dataset)
    report.print_all()


if __name__ == "__main__":
    main()
