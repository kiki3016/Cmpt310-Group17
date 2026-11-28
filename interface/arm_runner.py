"""Plays arm module steps on the sim, one frame at a time"""
from sim import ArmMove

from .scene_view import SceneView


class ArmRunner:

    # steps: ("move", shoulder, elbow) | ("grab",) | ("release",)
    def __init__(self, view: SceneView, steps: list[tuple]):
        self._view = view
        self._steps = list(steps)
        self._move: ArmMove | None = None

    @property
    def done(self) -> bool:
        return self._move is None and not self._steps

    def step(self):
        """Advance one frame"""
        if self._move is not None:
            finished = self._move.step()
            if finished:
                self._move = None
            return

        if not self._steps:
            return

        step = self._steps.pop(0)
        action = step[0]
        scene = self._view.scene

        if action == "move":
            self._move = ArmMove(scene, step[1], step[2])
        elif action == "grab":
            scene.grab()
            self._view.refresh()
        elif action == "release":
            scene.release()
            self._view.refresh()
