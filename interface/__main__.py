"""Open command window: python -m interface [--seed 310]"""
import argparse

from sim import SceneConfig

from .command_window import CommandWindow
from .start_menu import StartMenu


def main():
    argument_parser = argparse.ArgumentParser(
        prog="python -m interface",
        description="Type commands to highlight objects in a scene",
    )
    argument_parser.add_argument("--seed", type=int, default=None, help="seed for repeatable scenes")
    argument_parser.add_argument("--view-3d", action="store_true",
                                 help="use a fixed 2.5D display without changing detection")
    arguments = argument_parser.parse_args()

    picked = StartMenu().run()
    if picked is None:
        return

    config = SceneConfig.from_presets(**picked)
    window = CommandWindow(seed=arguments.seed, config=config, perspective_view=arguments.view_3d)
    window.run()


if __name__ == "__main__":
    main()
