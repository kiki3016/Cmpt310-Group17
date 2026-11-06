import pytest
from sim.config import SceneConfig
from arm.awareness import RobotArm
from sim.scene import SceneObject
from sim.generator import SceneGenerator



#Creating a delibrate test object at a known position
def test_calculation_distance():
    config = SceneConfig()
    robot = RobotArm(config)
    obj = SceneObject(
    id=1,
    shape="circle",
    colour="red",
    rgb=(255, 0, 0),
    x=320,
    y=370,
    size=20
)
    distance = robot.calculate_distance(obj)
    assert distance == pytest.approx(100.0)

def test_horizontal_distance():
    config = SceneConfig()
    robot = RobotArm(config)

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
    config = SceneConfig()
    robot = RobotArm(config)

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