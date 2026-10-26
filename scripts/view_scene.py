"""Interactive viewer for generated scenes (handy for report screenshots).

    python scripts/view_scene.py [--seed 310]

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pygame

from sim import BOX_ID, SceneGenerator, array_to_surface, object_labels, render


def mask_to_rgb(id_map: np.ndarray) -> np.ndarray:
    out = np.zeros((*id_map.shape, 3), dtype=np.uint8)
    out[id_map == BOX_ID] = (90, 90, 90)
    for i in np.unique(id_map):
        if i in (0, BOX_ID):
            continue
        r, g, b = colorsys.hsv_to_rgb((i * 0.618) % 1.0, 0.75, 1.0)
        out[id_map == i] = (int(r * 255), int(g * 255), int(b * 255))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    pygame.init()
    gen = SceneGenerator(seed=args.seed)
    scene = gen.generate()
    screen = pygame.display.set_mode((scene.width, scene.height))
    font = pygame.font.Font(None, 18)
    show_gt, show_mask, clean = True, False, False
    shots = Path("screenshots")

    def redraw():
        img, id_map = render(scene, clean=clean, return_id_map=True)
        screen.blit(array_to_surface(mask_to_rgb(id_map) if show_mask else img), (0, 0))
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
    pygame.quit()


if __name__ == "__main__":
    main()
