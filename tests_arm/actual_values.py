from sim.config import SceneConfig
from arm.awareness import RobotArm
from sim.generator import SceneGenerator


config = SceneConfig()
generator = SceneGenerator(config)
scene = generator.generate()

robot = RobotArm(scene.arm)

# Display the robot's position
print("Robot X:", robot.x)
print("Robot Y:", robot.y)

for obj in scene.objects:
    distance = robot.calculate_distance(obj)
    print(f"Distance to object {obj} : {distance:.2f}\n")