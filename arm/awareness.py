from sim.config import SceneConfig
from sim.scene import SceneObject
import math


class RobotArm:
    def __init__(self, config: SceneConfig):
        self.x , self.y=config.arm_base
    

    def calculate_distance(self, obj: SceneObject) -> float:
        dx = self.x - obj.x
        dy = self.y - obj.y
        distance = math.sqrt(dx ** 2 + dy ** 2)
        return distance
