import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from sim import BOX_ID, Scene, SceneConfig, SceneGenerator, object_labels, render, render_id_map


@pytest.fixture(scope="module")
def scenes():
    gen = SceneGenerator(seed=0)
    return [gen.generate() for _ in range(40)]


def test_same_seed_same_scene_and_image():
    a = SceneGenerator().generate(seed=123)
    b = SceneGenerator().generate(seed=123)
    assert a.to_dict() == b.to_dict()
    assert np.array_equal(render(a), render(b))


def test_arm_has_fixed_base_and_pose_in_generated_scenes():
    cfg = SceneConfig()
    scenes = [SceneGenerator(config=cfg).generate(seed=seed) for seed in (2, 5, 310)]
    arms = [scene.arm for scene in scenes]

    assert all(arm.center == (cfg.width / 2, cfg.height - cfg.arm_keepout) for arm in arms)
    assert all(arm == arms[0] for arm in arms)
    x, y = arms[0].claw_point()
    assert 0 <= x < cfg.width and 0 <= y < cfg.height
    assert arms[0].reach >= max(
        math.hypot(cx - arms[0].x, cy - arms[0].y)
        for cx, cy in ((0, 0), (cfg.width, 0), (0, cfg.height), (cfg.width, cfg.height))
    )
    assert scenes[0].objects != scenes[1].objects


def test_round_trip_dict():
    s = SceneGenerator().generate(seed=7)
    s2 = Scene.from_dict(s.to_dict())
    assert np.array_equal(render(s), render(s2))


def test_image_shape(scenes):
    img = render(scenes[0])
    assert img.shape == (scenes[0].height, scenes[0].width, 3) and img.dtype == np.uint8


def test_object_count_and_labels(scenes):
    cfg = SceneConfig()
    for s in scenes:
        assert 1 <= len(s.objects) <= cfg.max_objects
        for o in s.objects:
            assert o.shape in cfg.shapes and o.colour in cfg.colours


def test_objects_stay_on_table_and_out_of_box(scenes):
    cfg = SceneConfig()
    for s in scenes:
        ids = render_id_map(s)
        for o in s.objects:
            rb = o.bounding_radius
            assert rb <= o.x <= s.width - rb and rb <= o.y <= s.height - rb
            assert s.box.distance_to(o.x, o.y) >= rb
            ax, ay = cfg.arm_base
            assert math.hypot(o.x - ax, o.y - ay) >= cfg.arm_keepout
        # box pixels are never covered by an object at generation time
        box_px = (ids == BOX_ID).sum()
        assert box_px >= 0.95 * s.box.w * s.box.h


def test_occlusion_limit_and_some_overlap(scenes):
    cfg = SceneConfig()
    fracs = [lab["visible_frac"] for s in scenes for lab in object_labels(s)]
    assert min(fracs) >= cfg.min_visible - 0.01
    assert any(f < 0.99 for f in fracs), "expected at least some partial overlap"


def test_shapes_have_similar_area():
    gen = SceneGenerator()
    s = gen.generate(seed=1)
    for lab in object_labels(s):
        ratio = lab["area_full"] / (math.pi * lab["size"] ** 2)
        assert 0.85 < ratio < 1.15, (lab["shape"], ratio)


def test_clean_render_matches_drawn_colours():
    s = SceneGenerator().generate(seed=5)
    img, ids = render(s, clean=True, return_id_map=True)
    for o in s.objects:
        px = img[ids == o.id]
        assert (px == np.array(o.rgb)).all()


def test_moving_object_changes_render():
    s = SceneGenerator().generate(seed=9)
    before = render(s, clean=True)
    o = s.objects[0]
    o.x, o.y = s.box.center
    assert o in s.objects_in_box()
    assert not np.array_equal(before, render(s, clean=True))
