"""Load labelled commands from JSONL, one command per line"""
import json
from dataclasses import dataclass
from pathlib import Path

TRAIN = "train"
TEST_SPLITS = ("test_seen", "test_unseen")
LABELS = ("COLOUR", "SHAPE", "DEST", "O")


@dataclass(frozen=True)
class LabelledCommand:
    text: str
    tokens: list[str]
    labels: list[str]
    split: str
    unseen: list[str]


class CommandDataset:

    def __init__(self, commands: list[LabelledCommand]):
        self.commands = commands

    @classmethod
    def load(cls, path: str | Path) -> "CommandDataset":
        commands = []

        with Path(path).open(encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue

                row = json.loads(line)
                command = cls._from_row(row)
                commands.append(command)

        return cls(commands)

    @staticmethod
    def _from_row(row: dict) -> LabelledCommand:
        return LabelledCommand(
            text=row["text"],
            tokens=row["tokens"],
            labels=row["labels"],
            split=row["split"],
            unseen=row.get("unseen", []),
        )

    def split(self, name: str) -> list[LabelledCommand]:
        selected = []
        for command in self.commands:
            if command.split == name:
                selected.append(command)

        return selected
