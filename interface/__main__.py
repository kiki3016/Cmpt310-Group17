"""Open command window: python -m interface [--seed 310]"""
import argparse

from .command_window import CommandWindow


def main():
    argument_parser = argparse.ArgumentParser(
        prog="python -m interface",
        description="Type commands to highlight objects in a scene",
    )
    argument_parser.add_argument("--seed", type=int, default=None, help="seed for repeatable scenes")
    arguments = argument_parser.parse_args()

    window = CommandWindow(seed=arguments.seed)
    window.run()


if __name__ == "__main__":
    main()
