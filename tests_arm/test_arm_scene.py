from arm.awareness import RobotArm
from sim.generator import SceneGenerator


def test_robot_can_calculate_distance_to_generated_objects():
    generator = SceneGenerator(seed=310)
    scene = generator.generate()
    robot = RobotArm(scene.arm)

    # Check that the scene contains objects
    assert len(scene.objects) > 0

    # Calculate the distance to each generated object
    for obj in scene.objects:
        distance = robot.calculate_distance(obj)

        # Distance should never be negative
        assert distance >= 0