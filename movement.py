"""Recognizes J and Z, which are drawn in the air: follows a fingertip and compares its path."""
from collections import deque

import numpy as np

# The paths as seen on screen with the right hand (x to the right, y down)
PATHS = {"J": [(1, 0), (1, 1.2), (.85, 1.6), (.5, 1.75), (.15, 1.6), (0, 1.25)],
         "Z": [(0, 0), (1, 0), (0, 1), (1, 1)]}
OTHERS = [[(0, 0), (0, 1)], [(0, 0), (0, -1)], [(0, 0), (1, 0)], [(0, 0), (-1, 0)],    # not letters
          [(0, 0), (1, 1)], [(0, 0), (-1, 1)], [(0, 0), (1, -1)], [(0, 0), (-1, -1)],
          [(0, 0), (1, 0), (0, 1)], [(0, 0), (1, 0), (1, 1)], [(0, 0), (-1, 0), (-1, 1)],
          [(0, 0), (0, 1), (1, 1)], [(0, 0), (0, 1), (-1, 1)], [(0, 0), (-1, 1), (0, 1)],
          [(0, 0), (1, 0), (0, 0)], [(0, 0), (0, 1), (0, 0)], [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]]
SHAPES = {"J": "I", "Z": "D"}               # the hand shape each one starts from
STARTS = {"J": "I", "Z": "DGX"}             # still letters that shape may be read as
TIPS = {"J": 20, "Z": 8}                    # the fingertip that draws: little finger, index finger


def normalize(path, count=32):
    """Same number of evenly spaced points, same centre and same size for every path."""
    path = np.asarray(path, float)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    even = np.linspace(0, along[-1], count)
    path = np.c_[np.interp(even, along, path[:, 0]), np.interp(even, along, path[:, 1])]
    path -= (path.max(0) + path.min(0)) / 2
    return path / (np.ptp(path, axis=0).max() or 1.0)


TEMPLATES = [(sign, normalize(np.array(PATHS[sign]) * (width, 1)))
             for sign in PATHS for width in (.6, .8, 1, 1.3)] + [(None, normalize(p)) for p in OTHERS]


def compare(path, sign):
    """How well a path matches J or Z, from 0 to 1. 0 if another movement is closer."""
    path = normalize(path)
    distance, best = min((np.linalg.norm(path - t, axis=1).mean(), s or "") for s, t in TEMPLATES)
    return max(0.0, 1 - 2 * distance) if best == sign else 0.0


class Movement:
    """Call update() for every frame. moving: a J or Z may be being drawn right now."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sign, self.moving, self.path = None, False, deque()

    @property
    def trail(self):
        return [p for _, p in self.path] if self.moving else []

    def update(self, points, handedness, now):
        """Return (sign, confidence) when a J or Z has just been finished, otherwise (None, 0)."""
        pts = np.asarray(points, float)
        if not self.moving:
            reach = np.linalg.norm(pts - pts[0], axis=1)
            straight = [bool(reach[tip] > 1.2 * reach[tip - 2]) for tip in (8, 12, 16, 20)]
            sign = {(False, False, False, True): "J", (True, False, False, False): "Z"}.get(tuple(straight))
            if sign != self.sign:
                self.reset()
            self.sign, self.palm = sign, np.linalg.norm(pts[9] - pts[0]) + 1e-6
            if not sign:
                return None, 0.0
        self.path.append((now, pts[TIPS[self.sign]]))
        recent = np.array([p for t, p in self.path if t >= now - 0.25])
        spread = np.ptp(recent, axis=0).max() / self.palm
        if not self.moving:
            while self.path[0][0] < now - 0.25:         # before moving, remember only a moment
                self.path.popleft()
            self.moving = spread > 0.35
            return None, 0.0
        if spread > 0.15 and now - self.path[0][0] < 4:
            return None, 0.0                            # still drawing
        sign, path = self.sign, np.array(self.trail)
        self.reset()
        if np.ptp(path, axis=0).max() < 0.7 * self.palm:
            return None, 0.0                            # too small to be a letter
        mirrored = path * (-1, 1)                       # a left hand draws the mirror image
        score = compare(mirrored if handedness == "Left" else path, sign)
        if sign == "Z" and handedness == "Left":        # some left-handers draw a normal Z
            score = max(score, compare(path, sign))
        return (sign, score) if score else (None, 0.0)
