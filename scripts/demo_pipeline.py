"""
    Run one typed command through the whole pipeline without a window and save
    a before | after picture.
        python scripts/demo_pipeline.py --seed 7 --command "put the red square in the box"
    Left panel: what Seeing reports (label + vote share) and the chosen box.
    Right panel: the scene after the arm has played every step.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # no window needed
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")  # no sound card needed
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pygame

from pipeline import Pipeline
from sim import ArmMove, SceneConfig, SceneGenerator, array_to_surface, draw_arm, render
from sim.render import surface_to_array


def label(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    cv2.rectangle(img, (0, 0), (8 + 9 * len(text), 22), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def with_arm(scene) -> np.ndarray:
    """Camera image plus the arm overlay (the arm is not in the camera image)."""
    surface = array_to_surface(render(scene))
    draw_arm(surface, scene.arm)
    return surface_to_array(surface)


def play(scene, steps: list[tuple]) -> None:
    """Same as interface/arm_runner.py, but runs every frame at once."""
    for step in steps:
        if step[0] == "move":
            move = ArmMove(scene, step[1], step[2])
            while not move.step():
                pass
        elif step[0] == "grab":
            scene.grab()
        elif step[0] == "release":
            scene.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--command", default="put the red square in the box")
    ap.add_argument("--overlap-prob", type=float, default=SceneConfig().overlap_prob)
    ap.add_argument("--out", default="screenshots/pipeline_demo.png")
    args = ap.parse_args()

    pygame.init()
    scene = SceneGenerator(SceneConfig(overlap_prob=args.overlap_prob)).generate(seed=args.seed)
    pipeline = Pipeline.connected()

    seen = pipeline._seeing.look(render(scene))
    before = with_arm(scene)
    for o in seen.objects:
        r = int(o.size) + 4
        cv2.circle(before, (int(o.x), int(o.y)), r, (0, 0, 0), 1, cv2.LINE_AA)
        text = f"{o.colour} {o.shape} {min(o.colour_conf, o.shape_conf):.2f}"
        cv2.putText(before, text, (int(o.x) - r, int(o.y) - r - 3), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (0, 0, 0), 1, cv2.LINE_AA)
    for b in seen.boxes:
        x, y, w, h = b.bbox
        cv2.putText(before, f"box: {b.side}", (x + 4, y + h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (255, 255, 255), 1, cv2.LINE_AA)

    result = pipeline.run(args.command, scene)
    print("command :", args.command)
    print("parsed  :", result.command)
    for t in result.targets:
        print(f"target  : {t.colour} {t.shape} at ({t.x:.0f}, {t.y:.0f})")
        cv2.circle(before, (int(t.x), int(t.y)), int(t.size) + 7, (255, 0, 255), 3, cv2.LINE_AA)
    if result.box is not None:
        print(f"box     : {result.box.side} side, drop at ({result.box.x:.0f}, {result.box.y:.0f})")
    print("steps   :", [(s[0],) + tuple(round(v, 2) for v in s[1:]) for s in result.steps])
    print("problem :", result.problem)

    play(scene, result.steps)
    after = with_arm(scene)
    status = "done" if result.problem is None else result.problem
    sheet = np.hstack([label(before, f'"{args.command}"'), label(after, f"after: {status}")])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print("saved", out)


if __name__ == "__main__":
    main()
