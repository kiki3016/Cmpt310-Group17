"""Runs command -> parser -> seeing -> matching -> arm"""
from dataclasses import dataclass

from parser import CommandParser, ParsedCommand
from sim import Scene, render

from .contracts import ArmPlanner, ArmState, ArmTask, Seeing, SeenBox, SeenObject
from .matching import CommandMatcher


@dataclass(frozen=True)
class PipelineResult:
    command: ParsedCommand
    targets: list[SeenObject]
    box: SeenBox | None
    steps: list[tuple]
    # None = worked, else short reason
    problem: str | None = None


class Pipeline:

    def __init__(self, seeing: Seeing | None = None, arm: ArmPlanner | None = None):
        self._seeing = seeing
        self._arm = arm
        self._parser = CommandParser()
        self._matcher = CommandMatcher()

    @classmethod
    def connected(cls) -> "Pipeline":
        """Every finished module plugged in, window uses this"""
        from detector import Seeing  # here so the parser/sim work without the detector
        seeing = Seeing()
        # TODO(Jassie): arm = YourArmClass()
        arm = None

        return cls(seeing, arm)

    def run(self, text: str, scene: Scene) -> PipelineResult:
        command = self._parser.parse(text)

        if command.unsupported_shape is not None:
            return self._stop(command, f"no {command.unsupported_shape} shapes exist here")

        if self._seeing is None:
            return self._stop(command, "seeing module not connected")

        image = render(scene)
        seen = self._seeing.look(image)

        targets = self._matcher.targets(command, seen.objects)
        if not targets:
            return self._stop(command, "nothing seen matches")

        box = self._matcher.box(command, seen.boxes)
        if box is None:
            return self._stop(command, "no matching box seen", targets)

        if self._arm is None:
            return PipelineResult(command, targets, box, [], "arm module not connected")

        task = self._task(scene, targets, box)
        steps = self._arm.plan(task)
        return PipelineResult(command, targets, box, steps)

    def _task(self, scene: Scene, targets: list[SeenObject], box: SeenBox) -> ArmTask:
        arm = scene.arm
        state = ArmState(arm.x, arm.y, arm.upper, arm.fore, arm.shoulder, arm.elbow)

        picks = []
        for target in targets:
            picks.append((target.x, target.y))

        return ArmTask(state, tuple(picks), (box.x, box.y))

    @staticmethod
    def _stop(command: ParsedCommand, problem: str, targets: list[SeenObject] | None = None) -> PipelineResult:
        found = targets or []
        return PipelineResult(command, found, None, [], problem)
