"""Resolve the CNN's 8-group prediction into a single ASL letter.

The CNN outputs probabilities over 8 visually-grouped classes. This module
applies geometric rules over the 21 raw hand landmarks to pick the final
letter within (and sometimes across) groups.

Group indices used by the CNN:
    0: a, e, m, n, s, t
    1: b, d, f, i, k, r, u, v, w
    2: c, o
    3: g, h
    4: l
    5: p, q, z
    6: x
    7: y, j
"""

from __future__ import annotations

import math
from typing import Sequence


def _distance(a: Sequence[int], b: Sequence[int]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def resolve_letter(
    pts: Sequence[Sequence[int]],
    ch1: int,
    ch2: int,
) -> str:
    """Given top-2 group predictions and the 21 landmarks, return the letter."""
    d = _distance

    pl = [ch1, ch2]

    overrides_to_0 = [
        [5, 2], [5, 3], [3, 5], [3, 6], [3, 0], [3, 2], [6, 4], [6, 1], [6, 2], [6, 6],
        [6, 7], [6, 0], [6, 5], [4, 1], [1, 0], [1, 1], [6, 3], [1, 6], [5, 6], [5, 1],
        [4, 5], [1, 4], [1, 5], [2, 0], [2, 6], [4, 6], [1, 0], [5, 7], [1, 6], [6, 1],
        [7, 6], [2, 5], [7, 1], [5, 4], [7, 0], [7, 5], [7, 2],
    ]
    if pl in overrides_to_0:
        if pts[6][1] < pts[8][1] and pts[10][1] < pts[12][1] and pts[14][1] < pts[16][1] and pts[18][1] < pts[20][1]:
            ch1 = 0

    if [ch1, ch2] in [[2, 2], [2, 1]]:
        if pts[5][0] < pts[4][0]:
            ch1 = 0

    if [ch1, ch2] in [[0, 0], [0, 6], [0, 2], [0, 5], [0, 1], [0, 7], [5, 2], [7, 6], [7, 1]]:
        if (pts[0][0] > pts[8][0] and pts[0][0] > pts[4][0] and pts[0][0] > pts[12][0]
                and pts[0][0] > pts[16][0] and pts[0][0] > pts[20][0] and pts[5][0] > pts[4][0]):
            ch1 = 2

    if [ch1, ch2] in [[6, 0], [6, 6], [6, 2]]:
        if d(pts[8], pts[16]) < 52:
            ch1 = 2

    if [ch1, ch2] in [[1, 4], [1, 5], [1, 6], [1, 3], [1, 0]]:
        if (pts[6][1] > pts[8][1] and pts[14][1] < pts[16][1] and pts[18][1] < pts[20][1]
                and pts[0][0] < pts[8][0] and pts[0][0] < pts[12][0]
                and pts[0][0] < pts[16][0] and pts[0][0] < pts[20][0]):
            ch1 = 3

    if [ch1, ch2] in [[4, 6], [4, 1], [4, 5], [4, 3], [4, 7]]:
        if pts[4][0] > pts[0][0]:
            ch1 = 3

    if [ch1, ch2] in [[5, 3], [5, 0], [5, 7], [5, 4], [5, 2], [5, 1], [5, 5]]:
        if pts[2][1] + 15 < pts[16][1]:
            ch1 = 3

    if [ch1, ch2] in [[6, 4], [6, 1], [6, 2]]:
        if d(pts[4], pts[11]) > 55:
            ch1 = 4

    if [ch1, ch2] in [[1, 4], [1, 6], [1, 1]]:
        if d(pts[4], pts[11]) > 50 and (
            pts[6][1] > pts[8][1] and pts[10][1] < pts[12][1]
            and pts[14][1] < pts[16][1] and pts[18][1] < pts[20][1]
        ):
            ch1 = 4

    if [ch1, ch2] in [[3, 6], [3, 4]]:
        if pts[4][0] < pts[0][0]:
            ch1 = 4

    if [ch1, ch2] in [[2, 2], [2, 5], [2, 4]]:
        if pts[1][0] < pts[12][0]:
            ch1 = 4

    if [ch1, ch2] in [[3, 6], [3, 5], [3, 4]]:
        if (pts[6][1] > pts[8][1] and pts[10][1] < pts[12][1]
                and pts[14][1] < pts[16][1] and pts[18][1] < pts[20][1]
                and pts[4][1] > pts[10][1]):
            ch1 = 5

    if [ch1, ch2] in [[3, 2], [3, 1], [3, 6]]:
        if (pts[4][1] + 17 > pts[8][1] and pts[4][1] + 17 > pts[12][1]
                and pts[4][1] + 17 > pts[16][1] and pts[4][1] + 17 > pts[20][1]):
            ch1 = 5

    if [ch1, ch2] in [[4, 4], [4, 5], [4, 2], [7, 5], [7, 6], [7, 0]]:
        if pts[4][0] > pts[0][0]:
            ch1 = 5

    if [ch1, ch2] in [[0, 2], [0, 6], [0, 1], [0, 5], [0, 0], [0, 7], [0, 4], [0, 3], [2, 7]]:
        if (pts[0][0] < pts[8][0] and pts[0][0] < pts[12][0]
                and pts[0][0] < pts[16][0] and pts[0][0] < pts[20][0]):
            ch1 = 5

    if [ch1, ch2] in [[5, 7], [5, 2], [5, 6]]:
        if pts[3][0] < pts[0][0]:
            ch1 = 7

    if [ch1, ch2] in [[4, 6], [4, 2], [4, 4], [4, 1], [4, 5], [4, 7]]:
        if pts[6][1] < pts[8][1]:
            ch1 = 7

    if [ch1, ch2] in [[6, 7], [0, 7], [0, 1], [0, 0], [6, 4], [6, 6], [6, 5], [6, 1]]:
        if pts[18][1] > pts[20][1]:
            ch1 = 7

    if [ch1, ch2] in [[0, 4], [0, 2], [0, 3], [0, 1], [0, 6]]:
        if pts[5][0] > pts[16][0]:
            ch1 = 6

    if [ch1, ch2] == [7, 2]:
        if pts[18][1] < pts[20][1] and pts[8][1] < pts[10][1]:
            ch1 = 6

    if [ch1, ch2] in [[2, 1], [2, 2], [2, 6], [2, 7], [2, 0]]:
        if d(pts[8], pts[16]) > 50:
            ch1 = 6

    if [ch1, ch2] in [[4, 6], [4, 2], [4, 1], [4, 4]]:
        if d(pts[4], pts[11]) < 60:
            ch1 = 6

    if [ch1, ch2] in [[1, 4], [1, 6], [1, 0], [1, 2]]:
        if pts[5][0] - pts[4][0] - 15 > 0:
            ch1 = 6

    grp_b_pqz = [
        [5, 0], [5, 1], [5, 4], [5, 5], [5, 6], [6, 1], [7, 6], [0, 2], [7, 1], [7, 4],
        [6, 6], [7, 2], [5, 0], [6, 3], [6, 4], [7, 5], [7, 2],
    ]
    if [ch1, ch2] in grp_b_pqz:
        if (pts[6][1] > pts[8][1] and pts[10][1] > pts[12][1]
                and pts[14][1] > pts[16][1] and pts[18][1] > pts[20][1]):
            ch1 = 1

    grp_f_pqz = [
        [6, 1], [6, 0], [0, 3], [6, 4], [2, 2], [0, 6], [6, 2], [7, 6], [4, 6], [4, 1],
        [4, 2], [0, 2], [7, 1], [7, 4], [6, 6], [7, 2], [7, 5], [7, 2],
    ]
    if [ch1, ch2] in grp_f_pqz:
        if (pts[6][1] < pts[8][1] and pts[10][1] > pts[12][1]
                and pts[14][1] > pts[16][1] and pts[18][1] > pts[20][1]):
            ch1 = 1

    if [ch1, ch2] in [[6, 1], [6, 0], [4, 2], [4, 1], [4, 6], [4, 4]]:
        if (pts[10][1] > pts[12][1] and pts[14][1] > pts[16][1] and pts[18][1] > pts[20][1]):
            ch1 = 1

    if [ch1, ch2] in [[5, 0], [3, 4], [3, 0], [3, 1], [3, 5], [5, 5], [5, 4], [5, 1], [7, 6]]:
        if ((pts[6][1] > pts[8][1] and pts[10][1] < pts[12][1]
              and pts[14][1] < pts[16][1] and pts[18][1] < pts[20][1])
                and pts[2][0] < pts[0][0] and pts[4][1] > pts[14][1]):
            ch1 = 1

    if [ch1, ch2] in [[4, 1], [4, 2], [4, 4]]:
        if d(pts[4], pts[11]) < 50 and (
            pts[6][1] > pts[8][1] and pts[10][1] < pts[12][1]
            and pts[14][1] < pts[16][1] and pts[18][1] < pts[20][1]
        ):
            ch1 = 1

    if [ch1, ch2] in [[3, 4], [3, 0], [3, 1], [3, 5], [3, 6]]:
        if ((pts[6][1] > pts[8][1] and pts[10][1] < pts[12][1]
              and pts[14][1] < pts[16][1] and pts[18][1] < pts[20][1])
                and pts[2][0] < pts[0][0] and pts[14][1] < pts[4][1]):
            ch1 = 1

    if [ch1, ch2] in [[6, 6], [6, 4], [6, 1], [6, 2]]:
        if pts[5][0] - pts[4][0] - 15 < 0:
            ch1 = 1

    if [ch1, ch2] in [[5, 4], [5, 5], [5, 1], [0, 3], [0, 7], [5, 0], [0, 2], [6, 2], [7, 5], [7, 1], [7, 6], [7, 7]]:
        if (pts[6][1] < pts[8][1] and pts[10][1] < pts[12][1]
                and pts[14][1] < pts[16][1] and pts[18][1] > pts[20][1]):
            ch1 = 1

    if [ch1, ch2] in [[1, 5], [1, 7], [1, 1], [1, 6], [1, 3], [1, 0]]:
        if pts[4][0] < pts[5][0] + 15 and (
            pts[6][1] < pts[8][1] and pts[10][1] < pts[12][1]
            and pts[14][1] < pts[16][1] and pts[18][1] > pts[20][1]
        ):
            ch1 = 7

    if [ch1, ch2] in [[5, 5], [5, 0], [5, 4], [5, 1], [4, 6], [4, 1], [7, 6], [3, 0], [3, 5]]:
        if (pts[6][1] > pts[8][1] and pts[10][1] > pts[12][1]
                and pts[14][1] < pts[16][1] and pts[18][1] < pts[20][1]
                and pts[4][1] > pts[14][1]):
            ch1 = 1

    fg = 13
    if [ch1, ch2] in [[3, 5], [3, 0], [3, 6], [5, 1], [4, 1], [2, 0], [5, 0], [5, 5]]:
        not_all_right = not (
            pts[0][0] + fg < pts[8][0] and pts[0][0] + fg < pts[12][0]
            and pts[0][0] + fg < pts[16][0] and pts[0][0] + fg < pts[20][0]
        )
        not_all_left = not (
            pts[0][0] > pts[8][0] and pts[0][0] > pts[12][0]
            and pts[0][0] > pts[16][0] and pts[0][0] > pts[20][0]
        )
        if not_all_right and not_all_left and d(pts[4], pts[11]) < 50:
            ch1 = 1

    if [ch1, ch2] in [[5, 0], [5, 5], [0, 1]]:
        if pts[6][1] > pts[8][1] and pts[10][1] > pts[12][1] and pts[14][1] > pts[16][1]:
            ch1 = 1

    letter: str | int = ch1

    if ch1 == 0:
        letter = "S"
        if pts[4][0] < pts[6][0] and pts[4][0] < pts[10][0] and pts[4][0] < pts[14][0] and pts[4][0] < pts[18][0]:
            letter = "A"
        if (pts[4][0] > pts[6][0] and pts[4][0] < pts[10][0] and pts[4][0] < pts[14][0]
                and pts[4][0] < pts[18][0] and pts[4][1] < pts[14][1] and pts[4][1] < pts[18][1]):
            letter = "T"
        if pts[4][1] > pts[8][1] and pts[4][1] > pts[12][1] and pts[4][1] > pts[16][1] and pts[4][1] > pts[20][1]:
            letter = "E"
        if pts[4][0] > pts[6][0] and pts[4][0] > pts[10][0] and pts[4][0] > pts[14][0] and pts[4][1] < pts[18][1]:
            letter = "M"
        if pts[4][0] > pts[6][0] and pts[4][0] > pts[10][0] and pts[4][1] < pts[18][1] and pts[4][1] < pts[14][1]:
            letter = "N"

    elif ch1 == 2:
        letter = "C" if d(pts[12], pts[4]) > 42 else "O"

    elif ch1 == 3:
        letter = "G" if d(pts[8], pts[12]) > 72 else "H"

    elif ch1 == 7:
        letter = "Y" if d(pts[8], pts[4]) > 42 else "J"

    elif ch1 == 4:
        letter = "L"

    elif ch1 == 6:
        letter = "X"

    elif ch1 == 5:
        if pts[4][0] > pts[12][0] and pts[4][0] > pts[16][0] and pts[4][0] > pts[20][0]:
            letter = "Z" if pts[8][1] < pts[5][1] else "Q"
        else:
            letter = "P"

    elif ch1 == 1:
        if pts[6][1] > pts[8][1] and pts[10][1] > pts[12][1] and pts[14][1] > pts[16][1] and pts[18][1] > pts[20][1]:
            letter = "B"
        if pts[6][1] > pts[8][1] and pts[10][1] < pts[12][1] and pts[14][1] < pts[16][1] and pts[18][1] < pts[20][1]:
            letter = "D"
        if pts[6][1] < pts[8][1] and pts[10][1] > pts[12][1] and pts[14][1] > pts[16][1] and pts[18][1] > pts[20][1]:
            letter = "F"
        if pts[6][1] < pts[8][1] and pts[10][1] < pts[12][1] and pts[14][1] < pts[16][1] and pts[18][1] > pts[20][1]:
            letter = "I"
        if pts[6][1] > pts[8][1] and pts[10][1] > pts[12][1] and pts[14][1] > pts[16][1] and pts[18][1] < pts[20][1]:
            letter = "W"
        if (pts[6][1] > pts[8][1] and pts[10][1] > pts[12][1] and pts[14][1] < pts[16][1]
                and pts[18][1] < pts[20][1] and pts[4][1] < pts[9][1]):
            letter = "K"
        if (d(pts[8], pts[12]) - d(pts[6], pts[10])) < 8 and (
            pts[6][1] > pts[8][1] and pts[10][1] > pts[12][1]
            and pts[14][1] < pts[16][1] and pts[18][1] < pts[20][1]
        ):
            letter = "U"
        if (d(pts[8], pts[12]) - d(pts[6], pts[10])) >= 8 and (
            pts[6][1] > pts[8][1] and pts[10][1] > pts[12][1]
            and pts[14][1] < pts[16][1] and pts[18][1] < pts[20][1]
        ) and pts[4][1] > pts[9][1]:
            letter = "V"
        if pts[8][0] > pts[12][0] and (
            pts[6][1] > pts[8][1] and pts[10][1] > pts[12][1]
            and pts[14][1] < pts[16][1] and pts[18][1] < pts[20][1]
        ):
            letter = "R"

    return str(letter)
