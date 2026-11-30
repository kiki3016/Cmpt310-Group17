"""Trains the parser model and saves it: python -m parser.training"""
import json

from ..taggers import MODEL
from .generator import CommandGenerator
from .trainer import train

SEED = 310
TRAINING_COMMANDS = 2000
EPOCHS = 3


def main():
    generator = CommandGenerator(SEED, all_words=True)
    commands = generator.generate(TRAINING_COMMANDS, 0, 0)

    model = train(commands, EPOCHS, SEED)
    text = json.dumps(model)
    MODEL.write_text(text, encoding="utf-8")
    print(f"saved {MODEL}")


if __name__ == "__main__":
    main()
