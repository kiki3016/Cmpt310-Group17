from sim.scene import Arm, SceneObject
import math


class RobotArm:
    def __init__(self, arm: Arm):
        self.x = arm.x
        self.y = arm.y
        self.reach = arm.reach

    def calculate_distance(self, obj: SceneObject) -> float:
        dx = self.x - obj.x
        dy = self.y - obj.y
        distance = math.sqrt(dx ** 2 + dy ** 2)
        return distance

    def can_reach(self, px: float, py: float) -> bool:
        return math.hypot(px - self.x, py - self.y) <= self.reach
