"""Try the parser from the terminal: python -m parser "put the red square in the box\""""
import sys

from .command_parser import CommandParser


def main():
    command_parser = CommandParser()

    # a command given on the command line is parsed once
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        print(command_parser.parse(text))
        return

    # otherwise keep asking until a blank line
    while True:
        text = input("command> ")
        if not text:
            break

        print(command_parser.parse(text))


if __name__ == "__main__":
    main()
