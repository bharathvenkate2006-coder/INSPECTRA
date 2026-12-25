"""Calculates the inspection grid for any board size and orders it as a snake path."""
from dataclasses import dataclass
from math import ceil
import numpy as np


@dataclass
class Tile:
    index: int
    row: int
    col: int
    cx: float            # centre in board mm
    cy: float
    inspect: bool = True

    def rect(self, fov):
        return self.cx - fov[0] / 2, self.cy - fov[1] / 2, self.cx + fov[0] / 2, self.cy + fov[1] / 2


def _axis(length, fov, overlap):
    if length <= fov:
        return [length / 2]
    n = ceil((length - fov) / (fov * (1 - overlap)) - 1e-9) + 1
    return list(np.linspace(fov / 2, length - fov / 2, n))


def plan_grid(width, height, fov, overlap=0.15, rois=None):
    """rois: rectangles in board mm. When given, tiles that touch none are skipped (smart scan)."""
    if not 0 <= overlap < 0.9:
        raise ValueError("overlap must be between 0 and 0.9")
    xs, ys = _axis(width, fov[0], overlap), _axis(height, fov[1], overlap)
    tiles = []
    for r, cy in enumerate(ys):
        cols = range(len(xs)) if r % 2 == 0 else range(len(xs) - 1, -1, -1)
        for c in cols:
            t = Tile(len(tiles), r, c, xs[c], cy)
            if rois is not None:
                x0, y0, x1, y1 = t.rect(fov)
                t.inspect = any(a < x1 and b > x0 and p < y1 and q > y0 for a, p, b, q in rois)
            tiles.append(t)
    return tiles, (len(ys), len(xs))


def check_reach(tiles, pose, travel):
    pts = pose.to_machine([[t.cx, t.cy] for t in tiles])
    if (pts < -0.01).any() or (pts > np.array(travel[:2]) + 0.01).any():
        raise ValueError("Part of the board is outside the CNC travel; move the board towards the centre")
    return pts
