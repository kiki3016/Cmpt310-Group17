import pytest
import pygame

from arm.path_planning import a_star, plan_to_object
from parser import CommandParser
from scripts import view_scene
from scripts.view_scene import print_routes
from sim import Arm, Box, Scene, SceneGenerator, SceneObject


def test_a_star_finds_straight_path_without_obstacles():
    path = a_star((0, 0), (2, 0), set(), width=3, height=1)

    assert path == [(0, 0), (1, 0), (2, 0)]


def test_a_star_routes_around_blocked_cell():
    blocked = {(1, 0)}

    path = a_star((0, 0), (2, 0), blocked, width=3, height=2)

    assert path is not None
    assert path[0] == (0, 0)
    assert path[-1] == (2, 0)
    assert not blocked.intersection(path)
    assert len(path) == 5


def test_a_star_returns_none_when_no_route_exists():
    path = a_star((0, 0), (2, 0), {(1, 0)}, width=3, height=1)

    assert path is None


def test_a_star_rejects_points_outside_grid():
    with pytest.raises(ValueError, match="inside the grid"):
        a_star((-1, 0), (2, 0), set(), width=3, height=1)


def test_plan_to_object_uses_generated_scene():
    scene = SceneGenerator().generate(seed=2)
    target = scene.objects[0]
    path = plan_to_object(scene, target.id, cell_size=10)

    assert path is not None
    assert path[0] == pytest.approx(scene.arm.claw_point())
    assert path[-1] == target.center


def test_plan_to_object_avoids_objects_and_boxes():
    target = SceneObject(1, "circle", "red", (255, 0, 0), 85, 25, 2)
    obstacle = SceneObject(2, "circle", "blue", (0, 0, 255), 35, 25, 4)
    box = Box(50, 20, 10, 10, "top")
    scene = Scene(
        width=100, height=60, seed=1, boxes=[box],
        arm=Arm(x=5, y=25, reach=90, shoulder=0, elbow=3.141592653589793),
        objects=[target, obstacle],
    )

    path = plan_to_object(scene, target.id, cell_size=10)

    assert path is not None
    assert path[-1] == target.center
    assert any(y < 20 or y > 30 for _, y in path)
    for x, y in path:
        assert ((x - obstacle.x) ** 2 + (y - obstacle.y) ** 2) ** 0.5 > obstacle.bounding_radius
        assert box.distance_to(x, y) > 0


def test_plan_to_object_returns_none_when_target_is_blocked():
    target = SceneObject(1, "circle", "red", (255, 0, 0), 45, 25, 2)
    obstacle = SceneObject(2, "circle", "blue", (0, 0, 255), 45, 25, 4)
    scene = Scene(
        width=60, height=50, seed=1, boxes=[],
        arm=Arm(x=5, y=25, reach=50, shoulder=0, elbow=3.141592653589793),
        objects=[target, obstacle],
    )

    assert plan_to_object(scene, target.id, cell_size=10) is None


def test_plan_to_object_returns_none_when_claw_is_outside_scene():
    target = SceneObject(1, "circle", "red", (255, 0, 0), 25, 25, 2)
    scene = Scene(
        width=50, height=50, seed=1, boxes=[],
        arm=Arm(x=45, y=25, reach=20),
        objects=[target],
    )

    assert plan_to_object(scene, target.id) is None


def test_command_prints_route_for_matching_generated_object(capsys):
    scene = SceneGenerator().generate(seed=2)
    target = scene.objects[0]

    print_routes(scene, f"find the {target.colour} {target.shape}", CommandParser())

    output = capsys.readouterr().out
    assert f"Object {target.id}:" in output
    assert "Claw route (pixels):" in output
    assert str(target.center) in output


def test_command_reports_missing_match_and_unknown_target(capsys):
    scene = SceneGenerator().generate(seed=2)
    scene.objects.clear()
    parser = CommandParser()

    print_routes(scene, "find the red circle", parser)
    assert "No matching objects" in capsys.readouterr().out

    print_routes(scene, "find something", parser)
    assert "include a colour or shape" in capsys.readouterr().out


def test_command_reports_when_route_is_unavailable(capsys):
    target = SceneObject(1, "circle", "red", (255, 0, 0), 25, 25, 2)
    scene = Scene(
        width=50, height=50, seed=1, boxes=[],
        arm=Arm(x=45, y=25, reach=20),
        objects=[target],
    )

    print_routes(scene, "find the red circle", CommandParser())

    output = capsys.readouterr().out
    assert "No route found: the claw starts outside the table." in output
    assert "Trying a finer grid" not in output


def test_command_explains_outside_claw_for_multiple_matches(capsys):
    scene = Scene(
        width=100, height=100, seed=1, boxes=[],
        arm=Arm(x=50, y=90, reach=20, shoulder=1.5707963267948966),
        objects=[
            SceneObject(1, "square", "orange", (255, 125, 0), 20, 20, 5),
            SceneObject(2, "square", "orange", (255, 125, 0), 80, 20, 5),
        ],
    )

    print_routes(scene, "find the orange square", CommandParser())

    output = capsys.readouterr().out
    assert output.count("the claw starts outside the table") == 2
    assert "Trying a finer grid" not in output


def test_route_uses_triangle_shape_not_its_bounding_circle():
    scene = Scene(
        width=640, height=480, seed=1, boxes=[],
        arm=Arm(462.87480834415646, 330.43585034936063, 568.71868212302,
                2.033612236268651, 2.4),
        objects=[
            SceneObject(2, "triangle", "red", (213, 56, 41), 480.81065918333667,
                        202.8864628568425, 20.820319331744845, 197.74427491116342),
            SceneObject(4, "circle", "purple", (136, 72, 174), 516.939598258759,
                        200.23992766880326, 22.23587308804115),
        ],
    )

    path = plan_to_object(scene, target_id=4, cell_size=10)

    assert path is not None
    assert path[-1] == scene.get(4).center


def test_command_retries_with_finer_grid(capsys):
    scene = Scene(
        width=640, height=480, seed=1, boxes=[],
        arm=Arm(305.8870066668999, 139.26999726548303, 477.2089972721262,
                0.9099221195554368, 2.4),
        objects=[
            SceneObject(1, "triangle", "yellow", (230, 211, 45), 209.54463083569306,
                        246.3032296518286, 27.092867718620433, 45.308522821655465),
            SceneObject(5, "circle", "yellow", (238, 197, 50), 87.86885096163152,
                        227.5051821407436, 29.52942997052044),
        ],
    )

    print_routes(scene, "find the yellow circle", CommandParser())

    output = capsys.readouterr().out
    assert "Trying a finer grid" in output
    assert "Claw route (pixels):" in output
    assert "No route found" not in output


def test_viewer_commands_use_current_scene_after_space(monkeypatch, capsys):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    first = SceneGenerator().generate(seed=2)
    second = SceneGenerator().generate(seed=5)
    scenes = iter((first, second))
    generator = SceneGenerator()
    monkeypatch.setattr(generator, "generate", lambda: next(scenes))
    monkeypatch.setattr(view_scene, "SceneGenerator", lambda seed: generator)
    monkeypatch.setattr(view_scene.sys, "argv", ["view_scene.py", "--commands"])
    monkeypatch.setattr(view_scene.pygame.event, "custom_type", lambda: pygame.USEREVENT)
    monkeypatch.setattr(view_scene, "Thread", lambda **kwargs: type(
        "StoppedThread", (), {"start": lambda self: None}
    )())

    def request(scene):
        obj = scene.objects[0]
        return pygame.event.Event(pygame.USEREVENT, text=f"find {obj.colour} {obj.shape}")

    events = iter((
        request(first),
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE),
        request(second),
        pygame.event.Event(pygame.QUIT),
    ))
    monkeypatch.setattr(view_scene.pygame.event, "wait", lambda: next(events))

    view_scene.main()

    output = capsys.readouterr().out
    assert "Scene 2:" in output
    assert "Scene 5:" in output
