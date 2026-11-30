import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from detector import Seeing
from pipeline import Pipeline
from sim import COLOURS, SHAPES, SceneGenerator, render


@pytest.fixture(scope="module")
def seeing():
    return Seeing()


def _isolated(scene):
    """True objects that don't touch any other object (bounding circles apart)."""
    out = []
    for o in scene.objects:
        if all(math.hypot(o.x - p.x, o.y - p.y) >= o.bounding_radius + p.bounding_radius
               for p in scene.objects if p is not o):
            out.append(o)
    return out


def _nearest(seen, x, y):
    return min(seen, key=lambda s: math.hypot(s.x - x, s.y - y))


def test_look_follows_contract(seeing):
    out = seeing.look(render(SceneGenerator().generate(seed=0)))
    assert out.objects and out.boxes
    for o in out.objects:
        assert o.colour in COLOURS and o.shape in SHAPES
        assert isinstance(o.x, float) and isinstance(o.y, float) and o.size > 0
    for b in out.boxes:
        assert b.side in ("top", "bottom", "left", "right")


def test_look_labels_isolated_objects(seeing):
    gen = SceneGenerator(seed=77)
    total = right = 0
    size_err = []
    for _ in range(40):
        s = gen.generate()
        out = seeing.look(render(s))
        for o in _isolated(s):
            total += 1
            n = _nearest(out.objects, o.x, o.y)
            if math.hypot(n.x - o.x, n.y - o.y) < 3 and n.colour == o.colour and n.shape == o.shape:
                right += 1
                size_err.append(abs(n.size - o.size) / o.size)
    assert right / total > 0.97
    assert np.median(size_err) < 0.08     # radius within ~8% of the true size


def test_look_finds_every_box_with_side(seeing):
    gen = SceneGenerator(seed=5)
    for _ in range(30):
        s = gen.generate()
        out = seeing.look(render(s))
        assert len(out.boxes) == len(s.boxes)
        assert len({b.side for b in out.boxes}) == len(out.boxes)   # one box per side
        for t in s.boxes:
            b = _nearest(out.boxes, *t.center)
            assert math.hypot(b.x - t.center[0], b.y - t.center[1]) < 3
            assert t.side in b.sides                                # corner boxes list both
            if len(b.sides) == 1:
                assert b.side == t.side


def test_pipeline_end_to_end():
    pipe = Pipeline.connected()
    gen = SceneGenerator(seed=310)
    ran = 0
    for _ in range(40):
        s = gen.generate()
        iso = _isolated(s)
        if not iso:
            continue
        want = iso[0]
        side = s.boxes[-1].side
        res = pipe.run(f"put all the {want.colour} {want.shape}s in the {side} box", s)
        assert res.problem in (None, "arm module not connected"), res.problem
        assert res.box.side == side
        hits = [t for t in res.targets if math.hypot(t.x - want.x, t.y - want.y) < 3]
        assert hits, "the isolated target object was not picked"
        for t in res.targets:
            assert t.colour == want.colour and t.shape == want.shape
        ran += 1
    assert ran >= 20


def test_pipeline_reports_missing_box_side():
    pipe = Pipeline.connected()
    s = SceneGenerator().generate(seed=0)          # one box, on the left
    assert [b.side for b in s.boxes] == ["left"]
    res = pipe.run("put the red circle in the right box", s)
    assert res.box is None and res.problem == "no matching box seen"
