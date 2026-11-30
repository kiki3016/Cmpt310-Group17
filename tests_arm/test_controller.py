import math
import pytest

from arm import ArmController
from pipeline.contracts import ArmState, ArmTask
from sim import Arm, ArmMove, Scene, SceneObject


def claw_at(arm, shoulder, elbow):
    return (
        arm.base_x + arm.upper * math.cos(shoulder) + arm.fore * math.cos(shoulder + elbow),
        arm.base_y + arm.upper * math.sin(shoulder) + arm.fore * math.sin(shoulder + elbow),
    )


def test_plan_moves_to_each_pick_and_drop_in_order():
    state = ArmState(base_x=10, base_y=20, upper=4, fore=3, shoulder=0.0, elbow=0.0)
    task = ArmTask(state, picks=((15, 20), (10, 25)), drop=(7, 20))

    steps = ArmController().plan(task)

    assert [step[0] for step in steps] == [
        "move", "grab", "move", "release",
        "move", "grab", "move", "release",
    ]
    for step, point in zip(steps[::2], (task.picks[0], task.drop, task.picks[1], task.drop)):
        assert claw_at(state, step[1], step[2]) == pytest.approx(point)


def test_plan_handles_straight_and_folded_arm_positions():
    state = ArmState(base_x=10, base_y=20, upper=5, fore=5, shoulder=0.0, elbow=0.0)
    task = ArmTask(state, picks=((20, 20),), drop=(10, 20))

    steps = ArmController().plan(task)

    assert claw_at(state, *steps[0][1:]) == pytest.approx(task.picks[0], abs=1e-8)
    assert claw_at(state, *steps[2][1:]) == pytest.approx(task.drop, abs=1e-8)


def test_plan_rejects_unreachable_points():
    state = ArmState(base_x=0, base_y=0, upper=4, fore=2, shoulder=0.0, elbow=0.0)
    controller = ArmController()

    with pytest.raises(ValueError, match="outside the arm's reach"):
        controller.plan(ArmTask(state, picks=((7, 0),), drop=(4, 0)))
    with pytest.raises(ValueError, match="outside the arm's reach"):
        controller.plan(ArmTask(state, picks=((4, 0),), drop=(1, 0)))


def test_plan_returns_no_actions_without_picks():
    state = ArmState(base_x=0, base_y=0, upper=4, fore=4, shoulder=0.0, elbow=0.0)

    assert ArmController().plan(ArmTask(state, picks=(), drop=(1, 1))) == []


def test_plan_can_be_executed_by_simulator():
    objects = [
        SceneObject(1, "circle", "red", (255, 0, 0), 140, 100, 8),
        SceneObject(2, "circle", "red", (255, 0, 0), 110, 150, 8),
    ]
    scene = Scene(300, 300, 1, [], Arm(100, 100, 180, 0, 1), objects[:])
    state = ArmState(
        scene.arm.x, scene.arm.y, scene.arm.upper, scene.arm.fore,
        scene.arm.shoulder, scene.arm.elbow,
    )
    task = ArmTask(state, picks=tuple(obj.center for obj in objects), drop=(200, 200))

    for step in ArmController().plan(task):
        if step[0] == "move":
            move = ArmMove(scene, step[1], step[2])
            while not move.step():
                pass
        elif step[0] == "grab":
            assert scene.grab() is not None
        else:
            assert step[0] == "release"
            assert scene.release() is not None

    assert scene.carried is None
    for obj in objects:
        assert obj.center == pytest.approx(task.drop)
