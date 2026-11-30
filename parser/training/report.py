"""Turn experiment results into tables, printed plainly or written as markdown"""
from dataclasses import dataclass
from pathlib import Path

from ..features import FeatureExtractor
from .dataset import LABELS, TEST_SPLITS, TRAIN, LabelledCommand
from .evaluation import ENTITY_LABELS

SLOT_NAMES = ("colour", "shape", "destination")
TOP_WEIGHT_COUNT = 6
DIFFERENCE_COUNT = 5


@dataclass
class Table:
    title: str
    headers: list[str]
    rows: list[list[str]]


class ReportTables:

    def __init__(self, experiment):
        self._experiment = experiment
        self._names = list(experiment.taggers)

    def all(self) -> list[Table]:
        tables = [
            self.data_sizes(),
            self.validation(),
            self.results(),
            self.unseen_words(),
        ]
        tables += self.confusion_matrices()
        tables += [
            self.top_weights(),
            self.feature_vectors(),
            self.differences(),
        ]
        return tables

    def data_sizes(self) -> Table:
        experiment = self._experiment
        rows = [
            ["train (used for learning)", str(len(experiment.training))],
            ["validation (held from train)", str(len(experiment.validation))],
        ]
        for split in TEST_SPLITS:
            commands = experiment.dataset.split(split)
            rows.append([split, str(len(commands))])

        rows.append(["feature types (from train)", str(len(experiment.indexer))])
        return Table("Data", ["set", "commands"], rows)

    def validation(self) -> Table:
        rows = []

        for name, history in self._experiment.validation_history.items():
            chosen = self._experiment.chosen[name]
            for setting, accuracy in history:
                marker = "chosen" if setting == chosen else ""
                rows.append([name, str(setting), f"{accuracy:.4f}", marker])

        title = "Validation accuracy per setting (perceptron: epoch, knn: k)"
        return Table(title, ["tagger", "setting", "accuracy", ""], rows)

    def results(self) -> Table:
        headers = ["split", "tagger", "accuracy"]
        for label in ENTITY_LABELS:
            headers.append(f"{label} F1")
        headers += ["micro P", "micro R", "micro F1"]

        rows = []
        for split in TEST_SPLITS:
            for name in self._names:
                scores = self._experiment.scores[(split, name)]
                row = [split, name, f"{scores.accuracy():.3f}"]

                for label in ENTITY_LABELS:
                    row.append(f"{scores.f1(label):.3f}")

                precision, recall, f1 = scores.micro()
                row += [f"{precision:.3f}", f"{recall:.3f}", f"{f1:.3f}"]
                rows.append(row)

        title = "Test results (accuracy overall tokens, F1 without O)"
        return Table(title, headers, rows)

    def unseen_words(self) -> Table:
        indexer = self._experiment.indexer
        unseen_tokens = []

        for command in self._experiment.dataset.split("test_unseen"):
            for position, token in enumerate(command.tokens):
                label = command.labels[position]
                if label in ENTITY_LABELS and not indexer.contains(f"word={token}"):
                    unseen_tokens.append((command, position))

        rows = []
        for name in self._names:
            tagger = self._experiment.taggers[name]
            correct = 0
            for command, position in unseen_tokens:
                predicted = tagger.tag(command.tokens)
                if predicted[position] == command.labels[position]:
                    correct += 1

            rows.append([name, f"{correct}/{len(unseen_tokens)}"])

        title = "test_unseen COLOUR/SHAPE/DEST tokens whose word never appeared in training"
        return Table(title, ["tagger", "labelled correctly"], rows)

    def confusion_matrices(self) -> list[Table]:
        tables = []

        for split in TEST_SPLITS:
            for name in self._names:
                scores = self._experiment.scores[(split, name)]
                rows = []
                for gold in LABELS:
                    row = [gold]
                    for predicted in LABELS:
                        count = scores.confusion(gold, predicted)
                        row.append(str(count))
                    rows.append(row)

                headers = ["true \\ predicted", *LABELS]
                tables.append(Table(f"Confusion matrix: {name}, {split}", headers, rows))

        return tables

    def top_weights(self) -> Table:
        tagger = self._experiment.taggers["perceptron"]
        rows = []

        for label in ENTITY_LABELS:
            ranked = []
            for feature_id in range(len(tagger.indexer)):
                weight = tagger.model.weight(feature_id, label)
                ranked.append((weight, tagger.indexer.name(feature_id)))

            ranked.sort(reverse=True)
            top = ranked[:TOP_WEIGHT_COUNT]

            parts = []
            for weight, name in top:
                parts.append(f"{name} ({weight:.1f})")

            rows.append([label, ", ".join(parts)])

        return Table("Largest perceptron weights per label", ["label", "features (weight)"], rows)

    def feature_vectors(self) -> Table:
        experiment = self._experiment
        indexer = experiment.indexer
        examples = [
            experiment.dataset.split(TRAIN)[0],
            self._first_with_unseen_synonym(),
        ]

        extractor = FeatureExtractor()
        rows = []
        for command in examples:
            encoded = indexer.encode(command.tokens)

            for position, token in enumerate(command.tokens):
                features = extractor.features(command.tokens, position)
                dropped = []
                for feature in features:
                    if not indexer.contains(feature):
                        dropped.append(feature)

                id_texts = []
                for feature_id in encoded[position]:
                    id_texts.append(str(feature_id))

                ids = " ".join(id_texts)
                row =[command.split, token, command.labels[position], ids, " ".join(features), " ".join(dropped)]
                rows.append(row)

        title = f"Example feature vectors ({len(indexer)} dimensions, only listed ids are 1)"
        headers = ["split", "token", "label", "active feature ids", "features", "dropped (unseen)"]
        return Table(title, headers, rows)

    def _first_with_unseen_synonym(self) -> LabelledCommand:
        for command in self._experiment.dataset.split("test_unseen"):
            for slot in SLOT_NAMES:
                if slot in command.unseen:
                    return command

        raise ValueError("no test_unseen command uses an unseen synonym")

    def differences(self) -> Table:
        rows = []
        shown = 0

        for command in self._experiment.dataset.split("test_unseen"):
            predictions = []
            for name in self._names:
                tagger = self._experiment.taggers[name]
                predictions.append(tagger.tag(command.tokens))

            disagreeing = self._disagreeing_positions(predictions)
            if not disagreeing:
                continue

            for position in disagreeing:
                row = [command.text, command.tokens[position], command.labels[position]]
                for labels in predictions:
                    row.append(labels[position])
                rows.append(row)

            shown += 1
            if shown == DIFFERENCE_COUNT:
                break

        title = f"First {DIFFERENCE_COUNT} test_unseen commands where taggers disagree"
        headers = ["command", "token", "true", *self._names]
        return Table(title, headers, rows)

    @staticmethod
    def _disagreeing_positions(predictions: list[list[str]]) -> list[int]:
        positions = []

        for position in range(len(predictions[0])):
            labels = set()
            for prediction in predictions:
                labels.add(prediction[position])

            if len(labels) > 1:
                positions.append(position)

        return positions


class ConsoleReport:

    def __init__(self, experiment):
        self._experiment = experiment
        self._tables = ReportTables(experiment)

    def print_all(self):
        mistakes = self._experiment.perceptron_mistakes
        print(f"perceptron training mistakes per epoch: {mistakes}")

        for table in self._tables.all():
            print()
            print(table.title)
            self._print_table(table)

    def _print_table(self, table: Table):
        widths = []
        for column, header in enumerate(table.headers):
            width = len(header)
            for row in table.rows:
                width = max(width, len(row[column]))
            widths.append(width)

        self._print_row(table.headers, widths)
        for row in table.rows:
            self._print_row(row, widths)

    @staticmethod
    def _print_row(cells: list[str], widths: list[int]):
        padded = []
        for cell, width in zip(cells, widths):
            padded.append(cell.ljust(width))

        print("  " + "  ".join(padded))


class MarkdownReport:

    def __init__(self, experiment):
        self._experiment = experiment
        self._tables = ReportTables(experiment)

    def write(self, path: str | Path):
        lines = ["# Parser tagger results", ""]
        mistakes = self._experiment.perceptron_mistakes
        lines.append(f"Perceptron training mistakes per epoch: {mistakes}")
        lines.append("")

        for table in self._tables.all():
            lines += self._table_lines(table)

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines), encoding="utf-8")

    @staticmethod
    def _table_lines(table: Table) -> list[str]:
        lines = [f"## {table.title}", ""]
        lines.append("| " + " | ".join(table.headers) + " |")
        lines.append("|" + "---|" * len(table.headers))

        for row in table.rows:
            # pipes inside a cell would break the table
            cells = []
            for cell in row:
                cells.append(cell.replace("|", "\\|"))
            lines.append("| " + " | ".join(cells) + " |")

        lines.append("")
        return lines
