from sim.config import SceneConfig
from arm.awareness import RobotArm

# Create the simulator configuration
config = SceneConfig()

# Create the robot using that configuration
robot = RobotArm(config)

# Display the robot's position
print("Robot X:", robot.x)
print("Robot Y:", robot.y)