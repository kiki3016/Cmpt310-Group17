"""Arm controller that converts pipeline pick-and-drop tasks to joint steps."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pipeline.contracts import ArmState, ArmTask


class ArmController:
    """Plan move, grab and release actions without accessing the scene."""

    def plan(self, task: ArmTask) -> list[tuple]:
        """Return simulator actions for each pick, in the order requested.

        Move actions contain shoulder and elbow angles in radians. A target
        outside the arm's reach raises ValueError rather than producing a
        partial plan. Obstacle and arm-link collisions are not checked.
        """
        state = task.arm
        shoulder, elbow = state.shoulder, state.elbow
        steps: list[tuple] = []

        for pick in task.picks:
            shoulder, elbow = self._angles(state, pick, shoulder, elbow)
            steps.append(("move", shoulder, elbow))
            steps.append(("grab",))

            shoulder, elbow = self._angles(state, task.drop, shoulder, elbow)
            steps.append(("move", shoulder, elbow))
            steps.append(("release",))

        return steps

    @staticmethod
    def _angles(
        arm: ArmState,
        target: tuple[float, float],
        current_shoulder: float,
        current_elbow: float,
    ) -> tuple[float, float]:
        values = (
            arm.base_x, arm.base_y, arm.upper, arm.fore,
            current_shoulder, current_elbow, *target,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("arm state and target coordinates must be finite")
        if arm.upper <= 0 or arm.fore <= 0:
            raise ValueError("arm link lengths must be positive")

        dx = target[0] - arm.base_x
        dy = target[1] - arm.base_y
        distance = math.hypot(dx, dy)
        tolerance = 1e-9 * max(1.0, arm.upper + arm.fore)
        if (distance > arm.upper + arm.fore + tolerance
                or distance < abs(arm.upper - arm.fore) - tolerance):
            raise ValueError(f"target {target} is outside the arm's reach")

        cos_elbow = (dx * dx + dy * dy - arm.upper ** 2 - arm.fore ** 2) / (
            2 * arm.upper * arm.fore
        )
        bend = math.acos(max(-1.0, min(1.0, cos_elbow)))
        candidates = []
        for elbow in (bend, -bend):
            shoulder = math.atan2(dy, dx) - math.atan2(
                arm.fore * math.sin(elbow), arm.upper + arm.fore * math.cos(elbow)
            )
            turn = math.atan2(
                math.sin(shoulder - current_shoulder),
                math.cos(shoulder - current_shoulder),
            )
            candidates.append((abs(turn) + abs(elbow - current_elbow), shoulder, elbow))

        _, shoulder, elbow = min(candidates, key=lambda candidate: candidate[0])
        return shoulder, elbow
