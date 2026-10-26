# Cmpt310-Group17

Simulated robot arm that follows natural-language commands on a 2D tabletop.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # sanity check
```

## Scene generator (`sim/`)

Random top-down tabletop scenes: coloured squares, circles and triangles plus
a target box, with pixel noise, uneven lighting, wood grain, partial overlaps
and close colours (red/orange, blue/purple). Every object is labelled
automatically.

```python
from sim import SceneGenerator, render, render_id_map, object_labels

gen = SceneGenerator(seed=310)
scene = gen.generate()                 # Scene: objects, box, lighting...
img = render(scene)                    # HxWx3 uint8 RGB  <- detector input
clean = render(scene, clean=True)      # no noise/lighting (debugging)
ids = render_id_map(scene)             # HxW: 0 table, 255 box, else object id
labels = object_labels(scene)          # ground truth incl. visible bbox/area

scene.find("red", "square")            # ground-truth lookup (oracle baseline)
obj = scene.objects[0]
obj.x, obj.y = scene.box.center        # arm moves an object...
img = render(scene)                    # ...re-render the new state
```

Design notes

- `Scene` (in `sim/scene.py`) is plain data with no pygame dependency, so the
  detector, parser and planner can share it. `Scene.to_dict()` /
  `Scene.from_dict()` round-trip to JSON.
- Same seed -> identical scene and identical image (noise is seeded too), so
  re-rendering after the arm moves something does not flicker.
- `size` is the equal-area radius: all three shapes at the same size cover
  about the same number of pixels, so area does not give away the shape label.
- Objects are kept off the box and out of a keep-out circle around the arm
  base (bottom centre). Overlaps are deliberate (`overlap_prob`), but every
  object keeps at least `min_visible` (55%) of its area visible.
- All knobs (counts, sizes, noise, lighting, overlap...) are in
  `SceneConfig` in `sim/config.py`.

## Dataset

```bash
python scripts/generate_dataset.py --objects 3000 --out data/synth --seed 310
```

Produces `images/` (camera images), `masks/` (instance maps; read as
greyscale, pixel = object id, 255 = box), `scenes.jsonl` (full scenes) and
`labels.csv` (one row per object). The `split` column is an 80/20 train/test
split assigned **per scene**, so objects from one scene never appear in both
sets. Seed 310 gives 530 scenes / 3,001 objects (~320 MB, git-ignored).

## Viewer

```bash
python scripts/view_scene.py --seed 310
```

`space` new scene, `g` labels, `m` mask view, `c` clean render, `s` save a
screenshot to `screenshots/`, `q` quit.
