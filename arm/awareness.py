import math
from typing import Protocol

from sim.scene import SceneObject


class _ArmState(Protocol):
    @property
    def arm_base(self) -> tuple[float, float]: ...


class RobotArm:
    def __init__(self, arm: _ArmState):
        self.x, self.y = arm.arm_base

    def calculate_distance(self, obj: SceneObject) -> float:
        return math.hypot(self.x - obj.x, self.y - obj.y)
