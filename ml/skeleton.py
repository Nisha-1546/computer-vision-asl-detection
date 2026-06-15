"""Render MediaPipe hand landmarks onto a 400x400 white canvas.

Matches the exact rendering used to build the training dataset so that
inference inputs and training inputs share the same distribution.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

CANVAS_SIZE = 400
LINE_COLOR = (0, 255, 0)
POINT_COLOR = (0, 0, 255)
LINE_THICKNESS = 3
POINT_RADIUS = 2

FINGER_BONE_RANGES = [(0, 4), (5, 8), (9, 12), (13, 16), (17, 20)]
PALM_CONNECTIONS = [(5, 9), (9, 13), (13, 17), (0, 5), (0, 17)]


def render_skeleton(pts: Sequence[Sequence[int]], bbox_w: int, bbox_h: int) -> np.ndarray:
    """Draw the 21-landmark skeleton onto a 400x400 white image.

    pts are expected in pixel coordinates relative to the hand bbox crop
    (i.e. in the range [0, bbox_w] x [0, bbox_h]).
    """
    canvas = np.full((CANVAS_SIZE, CANVAS_SIZE, 3), 255, dtype=np.uint8)
    ox = ((CANVAS_SIZE - bbox_w) // 2) - 15
    oy = ((CANVAS_SIZE - bbox_h) // 2) - 15

    def p(i: int) -> tuple[int, int]:
        return int(pts[i][0] + ox), int(pts[i][1] + oy)

    for start, end in FINGER_BONE_RANGES:
        for t in range(start, end):
            cv2.line(canvas, p(t), p(t + 1), LINE_COLOR, LINE_THICKNESS)

    for a, b in PALM_CONNECTIONS:
        cv2.line(canvas, p(a), p(b), LINE_COLOR, LINE_THICKNESS)

    for i in range(21):
        cv2.circle(canvas, p(i), POINT_RADIUS, POINT_COLOR, 1)

    return canvas
