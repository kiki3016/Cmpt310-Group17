"""Arm motor: turns joints toward asked angles, capped speed"""
import math

from .scene import Scene

# rad per step, fastest joint
ARM_SPEED = 0.04


def _wrap(angle: float) -> float:
    # into -pi..pi, shortest turn
    return (angle + math.pi) % (2 * math.pi) - math.pi


class ArmMove:

    def __init__(self, scene: Scene, shoulder: float, elbow: float, speed: float = ARM_SPEED):
        self._scene = scene
        arm = scene.arm
        self._start = (arm.shoulder, arm.elbow)
        self._shoulder_turn = _wrap(shoulder - arm.shoulder)
        self._elbow_turn = elbow - arm.elbow

        biggest = max(abs(self._shoulder_turn), abs(self._elbow_turn))
        self._steps = max(1, math.ceil(biggest / speed))
        self._done = 0

    def step(self) -> bool:
        """Turns joints one step, True when angles reached"""
        self._done += 1
        t = self._done / self._steps
        arm = self._scene.arm
        arm.shoulder = self._start[0] + self._shoulder_turn * t
        arm.elbow = self._start[1] + self._elbow_turn * t

        # held object rides on claw
        carried = self._scene.carried
        if carried is not None:
            carried.x, carried.y = arm.claw_point()

        return self._done >= self._steps
