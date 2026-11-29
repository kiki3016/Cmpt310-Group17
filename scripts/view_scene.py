"""Interactive viewer for generated scenes (handy for report screenshots).

    python scripts/view_scene.py [--seed 310]

Add --commands to enter object requests in the terminal.

Keys:
    SPACE / N   new random scene
    G           toggle ground-truth overlay (visible bbox + label)
    M           toggle instance-mask view
    C           toggle clean render (no noise / lighting)
    S           save screenshot to screenshots/
    Q / ESC     quit
"""
from __future__ import annotations

import argparse
import colorsys
import sys
from pathlib import Path
from threading import Event, Thread

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pygame

from arm.path_planning import plan_to_object
from parser import CommandParser
from sim import BOX_ID, Scene, SceneGenerator, array_to_surface, draw_arm, object_labels, render


def mask_to_rgb(id_map: np.ndarray) -> np.ndarray:
    out = np.zeros((*id_map.shape, 3), dtype=np.uint8)
    out[id_map == BOX_ID] = (90, 90, 90)
    for i in np.unique(id_map):
        if i in (0, BOX_ID):
            continue
        r, g, b = colorsys.hsv_to_rgb((i * 0.618) % 1.0, 0.75, 1.0)
        out[id_map == i] = (int(r * 255), int(g * 255), int(b * 255))
    return out


def print_routes(scene: Scene, text: str, parser: CommandParser) -> None:
    command = parser.parse(text)
    if command.colour is None and command.shape is None:
        print("Please include a colour or shape, for example: find the red circle", flush=True)
        return
    if command.destination is not None:
        print("Box destinations are not supported yet; ask to find an object.", flush=True)
        return

    matches = scene.find(command.colour, command.shape)
    if not matches:
        print(f"No matching objects in scene {scene.seed}.", flush=True)
        return

    print(f"Scene {scene.seed}: {len(matches)} matching object(s).", flush=True)
    for obj in matches:
        print(f"Object {obj.id}: {obj.colour} {obj.shape} at {obj.center}", flush=True)
        claw_x, claw_y = scene.arm.claw_point()
        if not (0 <= claw_x < scene.width and 0 <= claw_y < scene.height):
            print("  No route found: the claw starts outside the table.", flush=True)
            continue
        path = plan_to_object(scene, obj.id, cell_size=10)
        if path is None:
            print("  Trying a finer grid...", flush=True)
            path = plan_to_object(scene, obj.id, cell_size=2)
        if path is None:
            print("  No route found (blocked, out of reach, or claw outside table).", flush=True)
        else:
            print(f"  Claw route (pixels): {path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--commands", action="store_true", help="enter object requests in the terminal")
    args = ap.parse_args()

    pygame.init()
    gen = SceneGenerator(seed=args.seed)
    scene = gen.generate()
    screen = pygame.display.set_mode((scene.width, scene.height))
    font = pygame.font.Font(None, 18)
    show_gt, show_mask, clean = True, False, False
    shots = Path("screenshots")
    stop_input = Event()
    command_event = pygame.event.custom_type()
    parser = CommandParser()

    def read_commands() -> None:
        while not stop_input.is_set():
            try:
                text = input("Find object> ")
            except EOFError:
                print("Terminal input closed; scene viewer remains open.", flush=True)
                return
            if not stop_input.is_set():
                pygame.event.post(pygame.event.Event(command_event, text=text))

    if args.commands:
        print("Type an object request in the terminal; use Space in the window for a new scene.",
              flush=True)
        Thread(target=read_commands, daemon=True).start()

    def redraw():
        img, id_map = render(scene, clean=clean, return_id_map=True)
        screen.blit(array_to_surface(mask_to_rgb(id_map) if show_mask else img), (0, 0))
        if args.commands and not show_mask:
            draw_arm(screen, scene.arm)
        if show_gt:
            for lab in object_labels(scene, id_map):
                x, y, w, h = lab["bbox"]
                pygame.draw.rect(screen, (0, 0, 0), (x - 1, y - 1, w + 2, h + 2), 1)
                txt = f"{lab['id']} {lab['colour']} {lab['shape']}"
                if lab["visible_frac"] < 0.999:
                    txt += f" ({lab['visible_frac']:.0%})"
                surf = font.render(txt, True, (0, 0, 0), (255, 255, 255))
                screen.blit(surf, (x, max(0, y - 14)))
        hud = font.render(f"seed {scene.seed}  [space] new  [g] labels  [m] mask  "
                          f"[c] clean  [s] save", True, (255, 255, 255), (0, 0, 0))
        screen.blit(hud, (4, scene.height - 16))
        pygame.display.set_caption(f"Scene seed {scene.seed} - {len(scene.objects)} objects")
        pygame.display.flip()

    redraw()
    while True:
        ev = pygame.event.wait()
        if ev.type == pygame.QUIT:
            break
        if args.commands and ev.type == command_event:
            print_routes(scene, ev.text, parser)
            continue
        if ev.type != pygame.KEYDOWN:
            continue
        if ev.key in (pygame.K_q, pygame.K_ESCAPE):
            break
        if ev.key in (pygame.K_SPACE, pygame.K_n):
            scene = gen.generate()
        elif ev.key == pygame.K_g:
            show_gt = not show_gt
        elif ev.key == pygame.K_m:
            show_mask = not show_mask
        elif ev.key == pygame.K_c:
            clean = not clean
        elif ev.key == pygame.K_s:
            shots.mkdir(exist_ok=True)
            path = shots / f"scene_{scene.seed}{'_mask' if show_mask else ''}.png"
            pygame.image.save(screen, str(path))
            print("saved", path)
        redraw()
    stop_input.set()
    pygame.quit()


if __name__ == "__main__":
    main()
