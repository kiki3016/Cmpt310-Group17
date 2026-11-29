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
  base (fixed at bottom centre). The arm starts in the same tucked pose in each
  scene; its reach covers the table. Overlaps are deliberate (`overlap_prob`), but every
  object keeps at least `min_visible` (55%) of its area visible.
- All knobs (counts, sizes, noise, lighting, overlap...) are in
  `SceneConfig` in `sim/config.py`.

## Arm path planning

The planner can calculate a route from the claw to a selected object using
the generated scene's ground-truth positions:

```python
from arm.path_planning import plan_to_object
from sim import SceneGenerator

scene = SceneGenerator().generate(seed=2)
target = scene.objects[0]
path = plan_to_object(scene, target.id, cell_size=10)
print(path if path is not None else "No route found")
```

The result is a list of pixel coordinates, or `None` if the planner cannot
find a route. Grid cells touched by other objects' rendered pixels or boxes are blocked, so
coarse cells can reject some possible routes. A claw outside the table also
produces no route. This plans the claw's center only: it does not check the
claw's size or arm links for collisions, move the arm, or place objects in boxes.

## Dataset

```bash
python scripts/generate_dataset.py --objects 3000 --out data/synth --seed 310
```

Produces `images/` (camera images), `masks/` (instance maps; read as
greyscale, pixel = object id, 255 = box), `scenes.jsonl` (full scenes) and
`labels.csv` (one row per object). The `split` column is an 80/20 train/test
split assigned **per scene**, so objects from one scene never appear in both
sets. Seed 310 gives 530 scenes / 3,001 objects (~320 MB, git-ignored).

## Detector (`detector/`)

Baseline segmentation: colour thresholding + contour detection in OpenCV.
It only sees the image, never the `Scene`.

```python
from detector import detect, extract_features

result = detect(img)            # img = render(scene), RGB
result.box                      # BoxDetection: bbox, center (drop point), mask
for d in result.objects:        # Detection: id, contour, bbox, centroid, area, mask
    feats = extract_features(d, img, result.hsv)
```

Steps: median blur + HSV -> find the box (saturation > 0.25, largest
four-cornered blob) and mask it out -> objects = saturation > 0.37 ->
morphological open/close -> external contours (blobs < 150 px dropped).
Known weakness: overlapping objects come out as one blob.

```bash
python scripts/debug_segmentation.py --seed 18 --out screenshots/seg_18.png
```

## Classifier dataset (JSON)

```bash
python scripts/build_dataset.py --labelled 3000 --out data/dataset.json
```

Runs the detector on generated scenes, measures 14 features per detected
blob (6 colour, 8 shape; see `detector/features.py`) and labels each blob
by matching it to the generator's true objects (`detector/matching.py`).
Features come from the image only; labels come from the generator.

Each sample has a `status`: `matched` (one object, usable for training),
`merged` (overlapping objects joined into one blob, no label), `poor_fit` or
`false_positive`. Split is 80/20 per scene. Seed 310 gives 772 scenes,
3,004 matched + 570 merged samples, 2.6 MB.

```python
from scripts.build_dataset import load_dataset
X, colours, shapes, rows = load_dataset("data/dataset.json", split="train")
```

## KNN classifier (`classifier/`)

K-nearest-neighbours written from scratch in NumPy (`classifier/knn.py`),
plus accuracy / F1 / confusion-matrix code (`classifier/metrics.py`). One
KNN predicts colour from the 6 colour features, another predicts shape from
the 8 shape features. Features are standardised using the training set.

```bash
python scripts/train_knn.py --dataset data/dataset.json --out results
```

Picks k by 5-fold cross-validation on the training split (folds grouped by
scene), evaluates on the 20% test split, and runs scikit-learn's
`KNeighborsClassifier` with the same settings for comparison. Writes
`results/knn_results.json`, `results/knn_confusion.png`, `results/knn_cv.png`.

Results (seed 310):

| dataset | task | k | ours acc / macro-F1 | sklearn acc / macro-F1 | same predictions |
|---|---|---|---|---|---|
| default | colour | 3 | 1.000 / 1.000 | 1.000 / 1.000 | 100% |
| default | shape | 31 | 1.000 / 1.000 | 1.000 / 1.000 | 100% |
| hard | colour | 11 | 0.983 / 0.984 | 0.983 / 0.984 | 100% |
| hard | shape | 1 | 0.997 / 0.997 | 0.997 / 0.997 | 100% |

"hard" = `python scripts/build_dataset.py --noise 24 --jitter 35 --min-size 10
--max-size 18 --out data/dataset_hard.json`. Its colour mistakes are all
orange<->yellow and orange<->red. These scores only cover objects the
detector separated cleanly; overlapping objects merge before the KNN sees
them (~30% of objects), so end-to-end success is ~70%.

## Viewer

```bash
python scripts/view_scene.py --seed 310
```

`space` new scene, `g` labels, `m` mask view, `c` clean render, `s` save a
screenshot to `screenshots/`, `q` quit.

To print claw routes for objects in the scene currently shown:

```bash
python scripts/view_scene.py --commands
```

Type a request such as `find the red circle` in the terminal and press Enter.
The viewer prints a route for each matching object, or reports that no match or
route was found. Press Space in the viewer to generate a new scene; later
commands use that new scene. These routes use ground-truth scene data and do
not move the arm or check collisions involving its links. The viewer shows the
arm and retries with a finer grid if the first route search fails.
