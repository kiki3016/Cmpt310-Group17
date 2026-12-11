# CMPT 310 Group 17: A Simulated Robot Arm That Follows Typed Commands

The user types a command such as `put the red square in the box`. The program looks at a
top-down image of a simulated table, finds the matching object, and moves the arm to drop it
into the box. K-means, KNN and the command tagger are implemented by us in NumPy / plain Python.

Team: Jiachen (Jason) Sun, Tarasios Williams, Jaskirat (Jassie) Kaur

- How-To Guide (step-by-step walkthrough of the vision part): `docs/Group17_HowTo_Guide.pdf`
  (also `docs/Group17_HowTo_Guide.html`)

## Requirements

- Python 3.10 or later
- The packages in `requirements.txt`: numpy, pygame, opencv-python, pytest, scikit-learn, matplotlib
  (scikit-learn is only used to check our KNN against a reference implementation)

## Setup

Run every command in this file from the repository root (the folder containing this README).

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If the machine has no display or sound card (SSH, WSL, a VM), set these first:

```bash
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
```

## Run the tests

```bash
python -m pytest -q
```

All 62 tests in `tests/` and `tests_arm/` should pass.

## Run the robot

```bash
# interactive window: choose a canvas size and difficulty, type commands, watch the arm move
python -m interface --seed 310

# one command without a window; prints each stage and saves a before/after picture
python scripts/demo_pipeline.py --seed 7 --command "put the red square in the box"

# parse a command only
python -m parser "put the crimson block into the left bin"

# browse random scenes (space = new scene, g = labels, m = mask view, q = quit)
python scripts/view_scene.py --seed 310
```

The robot does not need any datasets. The vision module loads the trained model from
`detector/seeing_model.npz` and the parser loads `parser/model.json`; both are included.

## Reproduce the results

The `data/` folder is not included (the datasets are a few hundred MB), but everything is
generated from fixed seeds. Run these in order. Each step takes under about a minute on a laptop.

```bash
# 1. baseline dataset (threshold detector) and KNN
python scripts/build_dataset.py --labelled 3000 --out data/dataset.json
python scripts/train_knn.py --dataset data/dataset.json --out results/knn_baseline

# 2. evaluate every object, by overlap group, with the baseline detector
python scripts/eval_overlap.py --train-dataset data/dataset.json --overlap-prob 0.25 --out results/overlap_baseline_default
python scripts/eval_overlap.py --train-dataset data/dataset.json --overlap-prob 0.6  --out results/overlap_baseline

# 3. same KNN, K-means detector
python scripts/eval_overlap.py --train-dataset data/dataset.json --method kmeans --overlap-prob 0.25 --out results/overlap_kmeans_default
python scripts/eval_overlap.py --train-dataset data/dataset.json --method kmeans --overlap-prob 0.6  --out results/overlap_kmeans

# 4. rebuild the dataset with the K-means detector, retrain, evaluate
python scripts/build_dataset.py --labelled 3000 --method kmeans --out data/dataset_kmeans.json
python scripts/train_knn.py --dataset data/dataset_kmeans.json --out results/knn_kmeans
python scripts/eval_overlap.py --train-dataset data/dataset_kmeans.json --method kmeans --overlap-prob 0.25 --out results/overlap_final_default
python scripts/eval_overlap.py --train-dataset data/dataset_kmeans.json --method kmeans --overlap-prob 0.6  --out results/overlap_final

# 5. figure comparing the three versions
python scripts/plot_progress.py --out results/progress.png

# 6. (optional) rebuild the deployed vision model; gives the same arrays as the included one
python scripts/export_seeing_model.py --dataset data/dataset_kmeans.json

# 7. end-to-end task success: our vision vs. the simulator's true labels (about 75 s)
python scripts/eval_task_success.py --scenes 200 --out results/task_success

# 8. (optional) retrain the command tagger; gives the same parser/model.json
python -m parser.training
```

Expected results (all objects in 400 test scenes, colour and shape both correct):

| Version | Overlap 0.25 | Overlap 0.6 |
|---|---|---|
| Threshold detector | 66.4% | 29.9% |
| K-means detector | 88.5% | 72.0% |
| K-means detector, KNN retrained on K-means data | 91.8% | 80.3% |

End-to-end task success (200 test scenes per overlap level): 93.5% at overlap 0.25 and 87.5%
at overlap 0.6, compared with 100% and 99.5% when the simulator's true labels are used instead
of our vision module.

Pictures of the segmentation stages used in the guide:

```bash
python scripts/debug_segmentation.py --seed 18 --out docs/images/seg_threshold_steps.png
python scripts/debug_segmentation.py --seed 63 --method kmeans --overlap-prob 0.6 --out docs/images/seg_kmeans_63.png
```

Some folders in `results/` (`overlap_features*`, `retrained_*`, `overlap_pipeline`, `knn_pipeline`,
and the loose files `knn_results.json`, `knn_cv.png`, `knn_confusion.png`, `milestone2_progress.png`)
are from earlier development runs with an older scene generator and are not produced by the
commands above.

## Repository layout

| Folder | Contents |
|---|---|
| `sim/` | scene generator, renderer and arm model (`SceneConfig` in `sim/config.py` holds all settings) |
| `detector/` | segmentation (threshold and K-means), `kmeans.py`, features, blob labelling, `Seeing` class |
| `classifier/` | KNN and standard scaler (`knn.py`), accuracy / F1 / confusion matrix (`metrics.py`) |
| `parser/` | tokenizer, lexicon, averaged perceptron tagger, training code |
| `pipeline/` | interfaces between modules, command-to-object matching, `Pipeline.run` |
| `arm/` | arm controller (inverse kinematics) |
| `interface/` | Pygame command window |
| `scripts/` | dataset building, training, evaluation, figures, demo |
| `results/` | saved metrics and plots |
| `tests/`, `tests_arm/` | pytest tests |

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'sim'` (or `detector`, `parser`) | Run from the repository root, and use `python -m` for packages (`python -m interface`, `python -m pytest`). |
| `pygame.error: No available video device`, or many `ALSA lib` warnings | Set `SDL_VIDEODRIVER=dummy` and `SDL_AUDIODRIVER=dummy`. The ALSA warnings can be ignored. |
| `FileNotFoundError: data/dataset.json` | Run step 1 of "Reproduce the results". |
| "pick up the red square and drop it in the box" fails with `no it shapes exist here` | Known parser limitation; use one-clause commands such as "put the red square in the box". |

## Credits

- Jiachen (Jason) Sun: first version of the scene generator, segmentation (threshold and K-means), features, dataset labelling, KNN and
  evaluation, overlap error analysis, `Seeing` module, task-success evaluation
- Tarasios Williams: scene generator extensions, command parser and tagger, pipeline integration,
  interactive interface
- Jaskirat (Jassie) Kaur: arm awareness and arm controller

We used an AI assistant (Claude) to help review designs, debug code and draft documentation.

## License

The code is released under the MIT License (see `LICENSE`).
