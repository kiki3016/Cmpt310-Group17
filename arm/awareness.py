from sim.config import SceneConfig

class RobotArm:
    def __init__(self, config: SceneConfig):
        self.x , self.y=config.arm_base