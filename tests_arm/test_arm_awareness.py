import pytest
from arm.awareness import RobotArm
from sim.scene import Arm, SceneObject


def test_calculation_distance():
    robot = RobotArm(Arm(x=320, y=470, reach=200))
    obj = SceneObject(
        id=1,
        shape="circle",
        colour="red",
        rgb=(255, 0, 0),
        x=320,
        y=370,
        size=20,
    )
    distance = robot.calculate_distance(obj)
    assert distance == pytest.approx(100.0)


def test_horizontal_distance():
    robot = RobotArm(Arm(x=320, y=470, reach=200))

    obj = SceneObject(
        id=2,
        shape="circle",
        colour="blue",
        rgb=(0, 0, 255),
        x=220,
        y=470,
        size=20
    )

    distance = robot.calculate_distance(obj)

    assert distance == pytest.approx(100.0)


def test_zero_distance():
    robot = RobotArm(Arm(x=320, y=470, reach=200))

    obj = SceneObject(
        id=3,
        shape="circle",
        colour="green",
        rgb=(0, 255, 0),
        x=320,
        y=470,
        size=20
    )

    distance = robot.calculate_distance(obj)

    assert distance == pytest.approx(0.0)


def test_can_reach_point_within_arm_reach():
    robot = RobotArm(Arm(x=320, y=470, reach=100))

    assert robot.can_reach(320, 570)


def test_cannot_reach_point_beyond_arm_reach():
    robot = RobotArm(Arm(x=320, y=470, reach=100))

    assert not robot.can_reach(320, 570.1)