"""Causal persistence filter for per-frame traffic light detections.

A detection is kept only if the previous processed frame had a detection of the
same class nearby. Matching is by box-centre distance, not IoU: small, fast
moving boxes can have IoU ~ 0 between two frames while still being the same lamp.

Detections are tuples: (class_name, confidence, (x1, y1, x2, y2)).
"""

from typing import List, Sequence, Tuple

Box = Tuple[float, float, float, float]
Det = Tuple[str, float, Box]


def near(a: Box, b: Box) -> bool:
    """True if the box centres are within 1.5 * the largest side (+10 px)."""
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    s = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 <= 1.5 * s + 10


def persist(cur: Sequence[Det], prev: Sequence[Det]) -> List[Det]:
    """Keep detections of `cur` that have a same-class neighbour in `prev`."""
    return [d for d in cur if any(p[0] == d[0] and near(p[2], d[2]) for p in prev)]
