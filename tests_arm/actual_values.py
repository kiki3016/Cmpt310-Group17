from arm.awareness import RobotArm
from sim.scene import SceneObject
from sim.generator import SceneGenerator
from sim.config import SceneConfig
# Create the simulator configuration
config = SceneConfig()
generator=SceneGenerator(config)
scene=generator.generate()

# Create the robot using that configuration
robot = RobotArm(scene.arm)

# Display the robot's position
print("Robot X:", robot.x)
print("Robot Y:", robot.y)

for obj in scene.objects:
    distance = robot.calculate_distance(obj)
    print(f"Distance to object {obj} : {distance:.2f}\n")