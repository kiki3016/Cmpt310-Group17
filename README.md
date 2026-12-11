# How to Make a Robot Arm Follow "Put the Red Square in the Box"

### A step-by-step guide to colour/shape recognition with overlapping objects, from-scratch K-means and KNN, and a typed-command pipeline

**CMPT 310, Fall 2026, Group 17:** Jiachen (Jason) Sun, Tarasios Williams, Jaskirat (Jassie) Kaur
**Code:** this repository (`Cmpt310-Group17`)

---

## What you will learn

We built a simulated robot arm that reads a typed command, looks at a top-down
camera image of a tabletop, finds the object you asked for, and drops it into a
box. All learning parts (K-means, KNN, the command tagger) are written from
scratch in NumPy or plain Python.

The guide follows the order we actually worked in, including the part where our
classifier scored 100% but the robot still failed on a third of the objects.
By the end you will know how to:

1. Generate a labelled image dataset you can fully trust (Step 1)
2. Segment objects with classic OpenCV and debug each stage visually (Step 2)
3. Turn blobs into feature vectors and attach ground-truth labels (Step 3)
4. Write KNN in NumPy, pick *k* with grouped cross-validation, and check it against scikit-learn (Step 4)
5. **Do error analysis that separates "the segmenter failed" from "the classifier failed"** (Step 5)
6. **Split overlapping objects with K-means** (Step 6)
7. **Design shape features that still work when part of an object is hidden** (Step 7)
8. Wrap the vision code behind a small interface and connect it to a parser and an arm (Steps 8 to 10)

Steps 5 to 7 are the techniques we had to figure out ourselves. They took
end-to-end recognition from **66% to 93%** on normal scenes and from **33% to 85%**
on heavily overlapping ones.

```
typed command ──► parser (perceptron tagger) ──► ParsedCommand(colour, shape, box side, ...)
                                                          │
camera image ──► Seeing: detect ─► features ─► 2 KNNs ──► SeenScene(objects, boxes)
                                                          │
                                       CommandMatcher picks target(s) + box
                                                          │
                                   ArmController (two-link inverse kinematics)
                                                          │
                      steps: move ─► grab ─► move ─► release ──► simulator
```

---

## Step 0: Setup (5 minutes)

```bash
git clone <this repo> && cd Cmpt310-Group17
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # numpy, pygame, opencv-python, pytest, scikit-learn, matplotlib
python -m pytest -q tests/test_detector.py tests/test_classifier.py tests/test_dataset.py tests/test_seeing.py
```

All commands below are run **from the repository root**. scikit-learn is only
used to check our own KNN; nothing in the robot depends on it.

---

## Step 1: Generate data you can trust

Because we draw every scene ourselves (`sim/`), every pixel's true owner is
known. That removes hand labelling and lets us score each stage separately later.

```python
from sim import SceneGenerator, SceneConfig, render, render_id_map

gen = SceneGenerator(SceneConfig(overlap_prob=0.25), seed=310)
scene = gen.generate()          # plain data: objects, boxes, arm, lighting
img   = render(scene)           # HxWx3 RGB with noise + uneven lighting  <- the ONLY thing the robot sees
ids   = render_id_map(scene)    # HxW: 0 = table, 255 = box, k = object k  <- used for labels and scoring only
```

Design choices that mattered later:

- **Same seed, same image.** The noise is seeded too, so a bug is always reproducible.
- **Equal-area sizes.** `size` is the radius of a circle with the same area, so
  a square, circle and triangle of the same size cover the same number of pixels.
  Otherwise the classifier could "cheat" by using area to guess the shape.
- **Make it hard on purpose:** pixel noise, a lighting gradient and spotlights,
  wood grain, close colours (red/orange, blue/purple), 1 to 3 boxes, and
  overlaps where every object keeps at least 55% of its area visible.
- **Split by scene, not by object.** Objects from one scene share lighting and
  noise, so putting them in both train and test inflates the score.

Try it: `python scripts/view_scene.py --seed 310` (`space` new scene, `g` labels, `m` mask view, `q` quit).

---

## Step 2: Baseline segmentation, one visible stage at a time

Goal: image in, one blob per object out. We built `detect()` in
`detector/segment.py` in five small stages and saved a picture after each one.
This made wrong thresholds obvious in seconds.

```bash
python scripts/debug_segmentation.py --seed 18 --out docs/images/seg_threshold_steps.png
```

![Each stage of the baseline segmentation](docs/images/seg_threshold_steps.jpg)

| stage | what it does | why |
|---|---|---|
| 1-2 | 5x5 **median** blur, convert to HSV | Median removes salt-and-pepper noise but keeps sharp edges (Gaussian rounds corners, which hurts shape features). |
| 3 | look at the **saturation** channel | The table is beige (low saturation) and every object is vivid. Lighting changes brightness much more than saturation. |
| 4 | find **every** box (saturation > 0.25, blob > 8,000 px, simplifies to 4 corners) and mask it out | Boxes are also saturated. Removing them first stops them from being counted as objects. |
| 5 | objects = saturation > 0.37 | After the blur the table stays below ~0.27 and objects start at ~0.47; 0.37 sits in the gap. |
| 6 | morphological open (3 px) then close (5 px) | Open deletes noise specks; close fills pinholes. |
| 7 | external contours, drop blobs < 150 px | One contour per blob, with centroid, area and mask. |

```python
from detector import detect
result = detect(img)                    # method="threshold" (baseline)
for d in result.objects:                # Detection: contour, bbox, centroid, area, mask
    ...
for b in result.boxes:                  # BoxDetection: side ("left"/"top"/...), center = drop point
    ...
```

**Known weakness:** touching or overlapping objects become a single blob
(see the blue and orange triangles in panel 7 above). Keep this in mind for Step 5.

---

## Step 3: From blobs to a labelled feature dataset

```bash
python scripts/build_dataset.py --labelled 3000 --out data/dataset.json          # baseline detector
python scripts/build_dataset.py --labelled 3000 --method kmeans --out data/dataset_kmeans.json   # after Step 6
```

**Features (all measured from the image only, `detector/features.py`):**

- **Colour (6):** mean hue as `cos(h)` and `sin(h)`, mean saturation, mean
  brightness, and chromaticity `R/(R+G+B)`, `G/(R+G+B)`. Pixels on the blob's edge are
  eroded away first, because they are half table, half object.
- **Shape (8 + 4):** circularity `4πA/P²`, number of corners, solidity, and how much of the
  smallest enclosing rectangle / circle / triangle the blob fills. Step 7 adds 4 more.

> **Tip: hue is an angle.** Red sits at both 0° and 360°. Averaging raw hue for a
> red object that has pixels at 2° and 358° gives 180° (cyan!). Averaging
> `cos` and `sin` of the hue instead gives a direction that wraps correctly.

```python
h = hsv[..., 0][mask] * (2 * np.pi / 180)     # OpenCV hue is 0-179
feats["hue_cos"], feats["hue_sin"] = np.cos(h).mean(), np.sin(h).mean()
```

**Labels (`detector/matching.py`):** for each detected blob, look up which
object ids from `render_id_map` fall inside it:

| status | meaning | used for training? |
|---|---|---|
| `matched` | exactly one true object inside and IoU ≥ 0.5 | yes |
| `merged` | two or more objects joined into one blob | no (no single label) |
| `poor_fit` | one object, but outline fits badly (IoU < 0.5) | no |
| `false_positive` | no true object inside | no |

Keeping the `merged` rows in the file (instead of dropping them) is what made
Step 5 possible.

---

## Step 4: KNN from scratch, checked against scikit-learn

`classifier/knn.py` is about 120 lines. The core is vectorised, with no Python
loop over training points:

```python
# 1. standardise with TRAINING mean/std (area ~2000 px would otherwise swamp 0-1 features)
# 2. all distances at once: |q - x|^2 = |q|^2 + |x|^2 - 2 q·x
d2 = (Q**2).sum(1)[:, None] + (X**2).sum(1)[None, :] - 2.0 * Q @ X.T
idx = np.argpartition(d2, k - 1, axis=1)[:, :k]      # k smallest, no full sort
# 3. vote: share of the k neighbours per class (also used as a confidence)
```

We train **two** KNNs: colour from the 6 colour features, shape from the shape features.

```bash
python scripts/train_knn.py --dataset data/dataset_pipeline.json --out results/knn_pipeline
```

What the script does:

1. **Choose k by 5-fold cross-validation on the training split only**, with
   **folds grouped by scene** (same reason as Step 1). Candidates: 1, 3, 5, 7, 9, 11, 15, 21, 31.
2. Fit on the full training split and score the 20% test split: accuracy, macro-F1, confusion matrix.
3. Run `sklearn.neighbors.KNeighborsClassifier` with identical settings and
   report the share of predictions that are identical. Ours matched on 100% of
   test objects, including the mistakes. This is how you know your own implementation is right.

![Confusion matrices, ours vs scikit-learn](results/knn_pipeline/knn_confusion.png)

| task | k (from CV) | train / test objects | accuracy | macro-F1 | same predictions as sklearn |
|---|---|---|---|---|---|
| colour | 3 | 2,382 / 625 | 1.000 | 1.000 | 100% |
| shape | 1 | 2,382 / 625 | 0.998 | 0.998 | 100% |

---

## Step 5: Error analysis. Why 100% accuracy was misleading

The table above only scores blobs the detector separated cleanly (`matched`).
The robot, however, is asked about **every object on the table**. So we wrote
`scripts/eval_overlap.py`, which scores every true object on 400 *new* scenes
(a different seed) and groups objects by how involved they are in an overlap:

```bash
python scripts/eval_overlap.py --train-dataset data/dataset.json --overlap-prob 0.25 \
       --out results/overlap_baseline_default
```

Two ideas from this script are worth copying into any project:

1. **Score per group, not just overall.** Groups: isolated / near (< 6 px) /
   on top / hidden < 20% / hidden 20-45%.
2. **Add an "oracle mask" run.** Give the *same* KNN each object's *true* visible
   pixels from the id map. If the oracle is right and the real pipeline is wrong,
   segmentation is the problem. If both are wrong, the features are the problem.

Baseline results (threshold detector, normal overlap 0.25):

| group | objects | end-to-end correct | KNN with oracle mask (shape) |
|---|---|---|---|
| isolated | 1,443 | 100.0% | 100.0% |
| near (< 6 px) | 110 | 27.3% | 100.0% |
| on top | 349 | **0.0%** | 100.0% |
| hidden < 20% | 251 | **0.0%** | 72.9% |
| hidden 20-45% | 73 | **0.0%** | 17.8% |
| **all** | 2,226 | **66.2%** (32.5% at overlap 0.6) | |

This told us we had **two separate problems**:

- **Segmentation:** every overlapping object was merged with its neighbour (0%).
- **Features:** even with perfect masks, a partly hidden shape no longer looks like
  its class (17.8% shape accuracy when 20-45% is hidden).

It also showed that we **cannot use KNN confidence to detect merged blobs**:
about 90% of merged blobs still got a *unanimous* vote. KNN always answers
confidently, even for inputs unlike anything it was trained on.

---

## Step 6: Split overlapping objects with K-means

`detector/kmeans.py` is K-means in NumPy (k-means++ start, several restarts,
keep the lowest inertia). We use it **twice** inside `detect(img, method="kmeans")`:

**6a. Foreground vs table: K-means with k = 2 on saturation.** Instead of the fixed
0.37 cutoff, cluster a sample of 20,000 pixel saturations into "table" and
"objects" and cut halfway between the two centres. The cut moves with the lighting
in each image.

```python
km = KMeans(k=2).fit(saturation_sample)
cut = km.centres_.mean()
mask = saturation > cut
```

**6b. Inside each blob: bisecting K-means on hue.** We do not know how many
objects are in a blob, so we cannot fix k. Instead:

1. Represent each pixel's hue as a point on the unit circle `(cos h, sin h)`
   (the hue-wrap trick again). Saturation and brightness are left out on purpose,
   because blurred edges and shadows would look like new colours.
2. Split the blob's pixels in two with k = 2.
3. **Keep the split only if** the two centres are ≥ 0.25 apart (about 14° of hue)
   **and** both halves have ≥ 150 px. Otherwise this is one colour; stop.
4. Repeat on each half (depth ≤ 3), then run contour finding on each piece.

```python
km = KMeans(k=2, n_init=2).fit(X[idx])
if np.linalg.norm(km.centres_[0] - km.centres_[1]) >= min_dist:   # really two colours?
    lab = km.predict(X[idx])
    if min((lab == 0).sum(), (lab == 1).sum()) >= min_pixels:       # both pieces big enough?
        queue += [(idx[lab == 0], depth + 1), (idx[lab == 1], depth + 1)]
```

```bash
python scripts/debug_segmentation.py --seed 63 --method kmeans --overlap-prob 0.6 --out docs/images/seg_kmeans_63.png
```

![Same scene: threshold finds 4 blobs, K-means finds 7 of the 8 objects](docs/images/threshold_vs_kmeans.jpg)

Result: end-to-end **66.2% → 88.4%** (overlap 0.25) and **32.5% → 74.2%** (0.6).
Objects overlapping a *different* colour went from 0% to 100% separated.
Objects overlapping the *same* colour stay merged (only 5.8% separated), which is
expected: there is no colour boundary to find. In the figure above, the purple
circle and the small purple shape behind it are still one blob.

---

## Step 7: Shape features that survive occlusion

After Step 6 the pieces were separated, but the oracle check from Step 5 still
predicted trouble: a circle with a bite taken out of it has corners and straight
edges. The fix is to **only measure the part of the outline that touches the table**.
Edges touching another object are cut lines, not the object's real outline.

`free_edge_features()` in `detector/features.py`:

1. Union all detected blobs into `fg`. Grow every *other* blob by 4 px.
2. Mark each outline point as **free** if it is not next to another blob.
3. Measure shape on the free points only:

| feature | circle | square | triangle |
|---|---|---|---|
| `min_corner_angle`: sharpest real corner on the free outline | 180 (none) | ~90 | ~60 |
| `straight_frac`: share of free outline on long straight runs | ~0 | high | high |
| `circle_fit_err`: RMS distance to best-fit circle / radius | ~0.01 | ~0.11 | ~0.22 |
| `free_frac`: share of outline that is free | 1 when nothing touches | | |

```python
fg = detections_mask(result.objects)
feats = extract_features(det, img, result.hsv, fg=fg)   # fg=None -> everything counts as free
```

Then **rebuild the dataset with the K-means detector and retrain** (Steps 3 and 4),
so the KNN sees partly hidden shapes during training. Grouped CV kept all 12 shape features.

![Progress across the four versions](results/milestone2_progress.png)

| version (400 test scenes each) | overlap 0.25 | overlap 0.6 |
|---|---|---|
| 1. threshold baseline | 66.2% | 32.5% |
| 2. + K-means segmentation | 88.4% | 74.2% |
| 3. + free-edge features | 92.5% | 83.1% |
| 4. + retrained on K-means data | **93.0%** | **84.6%** |

The "hidden 20-45%" group improved the most: 0% (baseline) → 11% (K-means only) → 71% (final) at overlap 0.25.

---

## Step 8: Wrap the vision code behind one method

The rest of the team only needed one method:

```python
from detector import Seeing
seeing = Seeing()                     # loads detector/seeing_model.npz, fits both KNNs once
seen = seeing.look(img)               # SeenScene(objects=[SeenObject(colour, shape, x, y, size, ...)],
                                      #           boxes=[SeenBox(side, x, y, ...)])
```

Points to copy:

- **The contract** (`pipeline/contracts.py`) is a `typing.Protocol`: image in,
  sim label strings and pixel coordinates out. Each module can be built and tested alone.
- **The deployed model uses all labelled samples** (train + test), with *k* fixed
  from Step 4's cross-validation.
- **Ship the training data with the code.** `data/` is git-ignored (hundreds of MB),
  so `scripts/export_seeing_model.py` saves just the feature matrices and labels
  (`detector/seeing_model.npz`, about 150 KB) so a fresh clone works.
- `colour_conf` / `shape_conf` = KNN vote share, useful for display. Per Step 5,
  do not rely on it to catch merged blobs.

For the final pipeline scenes (1 to 3 boxes, random arm) we rebuilt the dataset and re-ran everything:

```bash
python scripts/build_dataset.py --labelled 3000 --method kmeans --out data/dataset_pipeline.json
python scripts/train_knn.py --dataset data/dataset_pipeline.json --out results/knn_pipeline
python scripts/export_seeing_model.py --dataset data/dataset_pipeline.json
python scripts/eval_overlap.py --train-dataset data/dataset_pipeline.json --method kmeans --out results/overlap_pipeline
```

End-to-end on 400 heavily overlapping pipeline scenes (3,628 objects): **80.3%**
correct. 100% of isolated objects are correct, and almost all remaining errors are
same-colour overlaps.

---

## Step 9: Understand the command with a perceptron tagger

`parser/` labels each word as `COLOUR`, `SHAPE`, `DEST`, `SIZE`, `QUANT`, `NEG`, `LOC` or `O`
(other). Then a few rules turn the tags into a `ParsedCommand`.

- **Training data is generated** from templates and a lexicon of synonyms
  ("crimson" = red, "block" = square, "bin" = box). Some synonyms are held out of
  training on purpose, to test whether the model generalises to unseen words.
- **Features per word:** the word itself, two words to the left and right,
  position flags, and 2- and 3-letter prefixes/suffixes. Unknown words become `<unk>`,
  and 10% of training words are replaced by `<unk>` so the model learns to rely on context.
- **Model:** an averaged perceptron (`parser/perceptron.py`), trained with
  `python -m parser.training` and saved to `parser/model.json`.

```bash
python -m parser "put the crimson block into the left bin"
# ParsedCommand(colour='red', shape='square', destination='box', destination_side='left', ...)
```

On 500 test commands built only from **held-out** synonyms, the perceptron
labelled 320 of the 441 never-seen colour/shape/destination words correctly
(micro-F1 0.88), compared with 0/441 for a most-frequent-tag baseline (micro-F1 0.79).
On commands using seen words, all taggers scored 100%.
(Numbers from `python -m parser.training.experiment` with all eight tags, seed 310.)

---

## Step 10: Move the arm and run it end to end

The arm is two links (upper arm, forearm). `arm/controller.py` turns a target
pixel `(x, y)` into joint angles with the **law of cosines** (inverse kinematics):

```python
cos_elbow = (dx*dx + dy*dy - upper**2 - fore**2) / (2 * upper * fore)
elbow     = ±acos(cos_elbow)                                   # two solutions: elbow up / down
shoulder  = atan2(dy, dx) - atan2(fore*sin(elbow), upper + fore*cos(elbow))
# keep the solution that needs the least joint rotation from the current pose
```

For each target object the plan is `move → grab → move to box centre → release`.
Targets outside the arm's reach raise an error instead of producing half a plan.

**Run one command without a window** (prints every stage and saves before/after):

```bash
python scripts/demo_pipeline.py --seed 7 --command "put the red square in the box" --out docs/images/pipeline_demo.png
```

```text
command : put the red square in the box
parsed  : ParsedCommand(colour='red', shape='square', destination='box', ...)
target  : red square at (347, 165)
box     : bottom side, drop at (476, 420)
steps   : [('move', -2.82, 2.4), ('grab',), ('move', -0.71, 2.56), ('release',)]
problem : None
```

![Left: what Seeing reports and the chosen target. Right: after the arm has played its steps](docs/images/pipeline_demo.jpg)

**Measure the whole task:** `python scripts/eval_task_success.py --scenes 200 --out results/task_success` runs one command per held-out scene through the full pipeline, plays the arm's steps, and checks that the right object ended up in the right box, once with our vision and once with the simulator's true labels. Result: 93.5% / 87.5% task success at overlap 0.25 / 0.6 (true labels: 100% / 99.5%).

**Interactive version:** `python -m interface --seed 310`. Pick a canvas size and
difficulty, type a command, and watch the arm move. Failures are reported in
plain words, for example `nothing seen matches`, `no matching box seen`, or
`no hexagon shapes exist here`.

---

## Troubleshooting

| error / symptom | cause | fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'sim'` (or `detector`, `parser`) | Python was started from another folder, so the repo root is not on the import path | `cd` to the repo root. Run modules with `python -m interface`, `python -m pytest`, etc. |
| `pygame.error: No available video device`, or many `ALSA lib ... cannot find card` lines | No screen or sound card (SSH, WSL, CI, a VM) | `export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy` before running scripts or tests. The ALSA lines are harmless. |
| `FileNotFoundError: data/dataset.json` | `data/` is git-ignored, so a fresh clone has no datasets | Re-run `scripts/build_dataset.py` (Step 3). The pipeline itself does not need it: `Seeing()` loads the tracked `detector/seeing_model.npz`. |
| Red objects classified as purple or blue | Raw hue was averaged (red wraps around 0/180 in OpenCV) | Use `cos`/`sin` of hue (Step 3). |
| Classifier test accuracy ~100%, but the robot still picks wrong objects | Test set only contains cleanly separated blobs | Score every true object and add the oracle-mask run (Step 5). |
| Debug picture shows a box counted as an object | Old code called `find_box()`, which returns only the largest box | Use `find_boxes()` and mask *all* boxes. Scenes have 1 to 3. |
| Cross-validation picks k = 1 and test scores look too good | Objects from one scene are in both train and validation folds | Group folds by `scene_id` (`group_folds` in `scripts/train_knn.py`). |

---

## Limitations and next steps

- **Same-colour overlaps** are still one blob (the main remaining error). A
  distance-transform + watershed split is the natural next step.
- The arm **does not avoid obstacles** yet. It moves joints directly, and the
  carried object can pass over others. Grid-based A* was planned but not finished.
- The parser handles one target description per command. Relations like
  "the square left of the circle" are not supported.

## Repository map

| folder | contents |
|---|---|
| `sim/` | scene generator, renderer, arm model (`SceneConfig` in `sim/config.py` holds every knob) |
| `detector/` | `segment.py` (threshold + K-means detection), `kmeans.py`, `features.py`, `matching.py`, `seeing.py` |
| `classifier/` | `knn.py` (NumPy KNN + scaler), `metrics.py` (accuracy, F1, confusion matrix) |
| `parser/` | tokenizer, lexicon, perceptron tagger, `training/` (generator, trainer, experiments) |
| `pipeline/` | contracts between modules, `Pipeline.run(text, scene)`, command-to-object matching |
| `arm/` | `ArmController.plan(task)` (inverse kinematics) |
| `interface/` | pygame command window |
| `scripts/` | dataset building, training, evaluation, debug pictures, `demo_pipeline.py` |
| `results/` | saved metrics (JSON/Markdown) and plots used in this guide |
| `tests/`, `tests_arm/` | pytest suites |

## Credits

- **Jiachen (Jason) Sun:** segmentation (threshold and K-means), features
  including free-edge features, dataset labelling, KNN and evaluation, overlap
  error analysis, the `Seeing` module (Steps 2 to 8).
- **Tarasios Williams:** scene generator, command parser and tagger experiments,
  pipeline integration, interactive interface (Steps 1, 9, 10).
- **Jaskirat (Jassie) Kaur:** arm awareness and the pick-and-drop arm controller (Step 10).

We used an AI assistant (Claude) to help review designs, write and debug parts of
the code, and draft this guide. All results above were produced by running the
code in this repository.

External references: OpenCV documentation (contours, morphology, HSV conversion);
scikit-learn's `KNeighborsClassifier`, used only as a correctness check; Arthur &
Vassilvitskii (2007), "k-means++: The Advantages of Careful Seeding".

## License and permission to share

The code is released under the MIT License (see `LICENSE`). The authors keep
full copyright of this guide. We grant the CMPT 310 instructor permission to
post this guide online for future students, and Simon Fraser University
permission to share it for academic use.
