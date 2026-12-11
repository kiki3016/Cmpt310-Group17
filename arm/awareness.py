from sim.scene import Arm, SceneObject
import math


class RobotArm:
    def __init__(self, arm: Arm):
        # the arm base is now placed randomly per scene, so read it from scene.arm
        self.x, self.y = arm.arm_base
    

    def calculate_distance(self, obj: SceneObject) -> float:
        dx = self.x - obj.x
        dy = self.y - obj.y
        distance = math.sqrt(dx ** 2 + dy ** 2)
        return distance
