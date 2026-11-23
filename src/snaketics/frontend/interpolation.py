from __future__ import annotations
import math
from collections.abc import Sequence

Point = tuple[float, float]

def interpolate_body(before: Sequence[Point], after: Sequence[Point], progress: float) -> list[Point]:
    progress = min(max(progress, 0.0), 1.0)
    before, after = [tuple(map(float, p)) for p in before], [tuple(map(float, p)) for p in after]
    if not _is_single_move(before, after):
        return list(after if progress >= 0.5 else before)

    path = [after[0]] + before
    head = 1.0 - progress
    length = (len(before) - 1) + progress * (len(after) - len(before))
    return _cut(path, head, head + length)


def interpolate_direction(before: tuple[float, float], after: tuple[float, float], progress: float) -> Point:
    progress = min(max(progress, 0.0), 1.0)
    start = math.atan2(before[1], before[0])
    turn = math.atan2(after[1], after[0]) - start
    turn = (turn + math.pi) % (2 * math.pi) - math.pi
    angle = start + turn * progress
    return math.cos(angle), math.sin(angle)


def _is_single_move(before: Sequence[Point], after: Sequence[Point]) -> bool:
    if not before or not after or len(after) not in (len(before), len(before) + 1):
        return False
    if math.dist(after[0], before[0]) != 1.0:
        return False
    return list(after[1:]) == list(before[:len(after) - 1])


def _cut(path: Sequence[Point], start: float, end: float) -> list[Point]:
    points: list[Point] = []

    def add(point: Point) -> None:
        if not points or points[-1] != point:
            points.append(point)

    travelled = 0.0
    for a, b in zip(path, path[1:]):
        length = math.dist(a, b)
        segment_end = travelled + length
        if segment_end >= start and travelled <= end and length > 0:
            if not points:
                add(_lerp(a, b, (start - travelled) / length))
            if segment_end >= end:
                add(_lerp(a, b, (end - travelled) / length))
                return points
            add(b)
        travelled = segment_end
    return points or [path[-1]]


def _lerp(a: Point, b: Point, t: float) -> Point:
    t = min(max(t, 0.0), 1.0)
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
