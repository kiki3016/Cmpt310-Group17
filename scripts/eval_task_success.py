"""
    End-to-end task success rate: typed command -> parser -> Seeing -> matcher -> arm -> simulator.

        python scripts/eval_task_success.py --scenes 200 --out results/task_success

    For every test scene we pick one object whose colour + shape is unique in
    that scene (so the command has exactly one right answer) and one box, write a
    command for it, run the whole pipeline, play the arm's steps in the simulator,
    and check the result in the simulator's ground truth:

        success = the asked-for object ends up inside the asked-for box
                  and no other object was moved into a box.

    Each command is run twice:
      * "ours"   - the real pipeline (K-means detector + our two KNNs)
      * "oracle" - the same parser, matcher and arm, but Seeing is replaced by the
                   simulator's TRUE labels and positions.
    The gap between the two is the share of failures caused by perception.

    Two command sets are used:
      * "plain words" - the basic word for each value ("red", "square", "box")
      * "synonyms"    - other words for the same value ("ruby", "cuboid", "crate")
    The shipped parser (python -m parser.training) is trained on every word in
    parser/lexicon.py, including the synonyms that the tagger experiment holds
    out, so neither set is new to it. This checks that synonyms work as well as
    plain words, not that the parser generalises to unseen words.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from arm import ArmController
from parser.lexicon import WORDS
from pipeline import Pipeline
from sim import ArmMove, SceneConfig, SceneGenerator

TEMPLATES = (
    "put the {c} {s} in the {side}{d}",
    "move the {c} {s} into the {side}{d}",
    "place the {c} {s} in the {side}{d}",
)
# Not used: "pick up the {c} {s} and drop it in the {side}{d}". The parser tags the
# pronoun "it" as an unknown shape and refuses the command (known limitation).


# ---------- oracle Seeing: the simulator's true labels ----------

@dataclass
class _Obj:
    colour: str
    shape: str
    x: float
    y: float
    size: float


@dataclass
class _Box:
    side: str
    x: float
    y: float


@dataclass
class _Seen:
    objects: list = field(default_factory=list)
    boxes: list = field(default_factory=list)


class OracleSeeing:
    """Same interface as detector.Seeing, but reads the scene instead of the image."""

    def __init__(self):
        self.scene = None

    def look(self, image):
        s = self.scene
        objs = [_Obj(o.colour, o.shape, o.x, o.y, o.size) for o in sorted(s.objects, key=lambda o: -o.z)]
        boxes = [_Box(b.side, *b.center) for b in s.boxes]
        return _Seen(objs, boxes)


# ---------- helpers ----------

def play(scene, steps):
    for step in steps:
        if step[0] == "move":
            move = ArmMove(scene, step[1], step[2])
            while not move.step():
                pass
        elif step[0] == "grab":
            scene.grab()
        elif step[0] == "release":
            scene.release()


def words(slot: str, value: str, synonyms: bool) -> list[str]:
    wl = WORDS[slot][value]
    # the lexicon's held_out lists: held out only in the tagger experiment
    pool = list(wl.held_out) if synonyms else [value]
    return pool or [value]


def make_command(rng, obj, box, n_boxes: int, synonyms: bool) -> str:
    c = rng.choice(words("COLOUR", obj.colour, synonyms))
    s = rng.choice(words("SHAPE", obj.shape, synonyms))
    d = rng.choice(words("DEST", "box", synonyms))
    side = f"{box.side} " if n_boxes > 1 else ""
    return str(rng.choice(TEMPLATES)).format(c=c, s=s, side=side, d=d)


def run_one(pipeline, scene, target_id, box_idx, command):
    """Returns (success, reason)."""
    scene = copy.deepcopy(scene)
    if isinstance(pipeline._seeing, OracleSeeing):
        pipeline._seeing.scene = scene
    try:
        result = pipeline.run(command, scene)
    except ValueError as e:                     # arm: target out of reach
        return False, "arm error"
    if result.problem is not None:
        return False, result.problem
    play(scene, result.steps)

    box = scene.boxes[box_idx]
    in_box = [o.id for o in scene.objects if box.contains(o.x, o.y)]
    in_any = [o.id for o in scene.objects_in_box()]
    if target_id in in_box and in_any == [target_id]:
        return True, "success"
    if scene.carried is not None:
        return False, "object left in claw"
    if in_any and target_id not in in_any:
        return False, "wrong object moved"
    if target_id in in_any and target_id not in in_box:
        return False, "wrong box"
    return False, "grab missed (nothing under claw)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=77310, help="scene seeds start here; not used for training data")
    ap.add_argument("--overlap-prob", type=float, nargs="+", default=[0.25, 0.6])
    ap.add_argument("--out", default="results/task_success")
    args = ap.parse_args()

    ours = Pipeline.connected()
    oracle = Pipeline(OracleSeeing(), ArmController())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary, rows = {}, []
    for overlap in args.overlap_prob:
        gen = SceneGenerator(SceneConfig(overlap_prob=overlap))
        rng = np.random.default_rng(args.seed)
        made = 0
        seed = args.seed
        while made < args.scenes:
            seed += 1
            scene = gen.generate(seed=seed)
            counts = {}
            for o in scene.objects:
                counts[(o.colour, o.shape)] = counts.get((o.colour, o.shape), 0) + 1
            unique = [o for o in scene.objects if counts[(o.colour, o.shape)] == 1]
            if not unique:
                continue
            made += 1
            target = unique[int(rng.integers(len(unique)))]
            box_idx = int(rng.integers(len(scene.boxes)))
            # a box is named by its side, so skip ambiguous names (two boxes on one side)
            sides = [b.side for b in scene.boxes]
            if sides.count(sides[box_idx]) > 1:
                box_idx = sides.index(sides[box_idx])
            box = scene.boxes[box_idx]
            # how covered is the target? (top object or not)
            covered = any(o is not target and o.z > target.z
                          and np.hypot(o.x - target.x, o.y - target.y) < o.size + target.size
                          for o in scene.objects)
            for syn in (False, True):
                cmd = make_command(rng, target, box, len(scene.boxes), syn)
                for name, pipe in (("ours", ours), ("oracle", oracle)):
                    ok, why = run_one(pipe, scene, target.id, box_idx, cmd)
                    rows.append({"overlap": overlap, "seed": seed, "words": "synonyms" if syn else "plain words",
                                 "system": name, "command": cmd, "target": f"{target.colour} {target.shape}",
                                 "covered": covered, "success": ok, "reason": why})

    def rate(sel):
        return (sum(r["success"] for r in sel) / len(sel)) if sel else float("nan")

    for overlap in args.overlap_prob:
        for words_ in ("plain words", "synonyms"):
            for name in ("ours", "oracle"):
                sel = [r for r in rows if r["overlap"] == overlap and r["words"] == words_ and r["system"] == name]
                reasons = {}
                for r in sel:
                    if not r["success"]:
                        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
                summary[f"{overlap}|{words_}|{name}"] = {
                    "commands": len(sel), "success_rate": rate(sel),
                    "success_rate_uncovered": rate([r for r in sel if not r["covered"]]),
                    "success_rate_covered": rate([r for r in sel if r["covered"]]),
                    "failures": reasons}

    (out / "task_results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))

    lines = ["# End-to-end task success rate", "",
             f"{args.scenes} test scenes per overlap level (seeds from {args.seed + 1}), one command per scene "
             "per word set. Both word sets are in the shipped parser's training vocabulary. Success = the asked-for object is inside the asked-for box and nothing else was moved "
             "into a box. *Oracle* = same parser, matcher and arm, but Seeing replaced by the simulator's true labels.",
             "", "| overlap | words | ours | oracle (true labels) | ours, target not covered | ours, target covered |",
             "|---|---|---|---|---|---|"]
    for overlap in args.overlap_prob:
        for words_ in ("plain words", "synonyms"):
            a = summary[f"{overlap}|{words_}|ours"]
            b = summary[f"{overlap}|{words_}|oracle"]
            lines.append(f"| {overlap} | {words_} | {a['success_rate']:.1%} | {b['success_rate']:.1%} | "
                         f"{a['success_rate_uncovered']:.1%} | {a['success_rate_covered']:.1%} |")
    lines += ["", "Failure reasons (ours / oracle):", ""]
    for k, v in summary.items():
        if v["failures"]:
            lines.append(f"- {k}: {v['failures']}")
    (out / "task_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels, ours_v, orc_v = [], [], []
    for overlap in args.overlap_prob:
        for words_ in ("plain words", "synonyms"):
            labels.append(f"overlap {overlap}\n{words_}")
            ours_v.append(summary[f"{overlap}|{words_}|ours"]["success_rate"] * 100)
            orc_v.append(summary[f"{overlap}|{words_}|oracle"]["success_rate"] * 100)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    b1 = ax.bar(x - 0.2, ours_v, 0.4, label="our pipeline (K-means + KNN)", color="#2a6fbb")
    b2 = ax.bar(x + 0.2, orc_v, 0.4, label="oracle (simulator's true labels)", color="#bbbbbb")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{bar.get_height():.0f}%",
                    ha="center", fontsize=8)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("task success (%)")
    ax.set_title(f"End-to-end task success, {args.scenes} test scenes per overlap level", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "task_success.png", dpi=160)
    print("saved", out / "task_success.png")


if __name__ == "__main__":
    main()
