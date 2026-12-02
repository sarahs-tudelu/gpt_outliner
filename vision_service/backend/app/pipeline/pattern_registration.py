"""Register views to each other through the canopies they share, without a grid.

When a drawing set has no column-grid bubbles, the canopies along one face are
their own coordinate system: an elevation shows them left to right with the same
spacing and widths as the plan outlines along that wall (mirrored for the
opposite face), and repeated plan sheets show the same outlines shifted. A 1D
affine map found by consensus over canopy pairs aligns the two sets. It needs
three matched canopies, or two when the drawing scales predict the stretch, so a
lone canopy is never placed this way.
"""
from __future__ import annotations

from typing import Any

PATTERN_VERSION = "canopy-pattern-v2"
MATCH_IOU = 0.75
WIDTH_TOLERANCE = 0.2
SLOPE_TOLERANCE = 0.05
MAX_ITEMS = 30
PAIR_REACH = 3


def _iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    overlap = min(a[1], b[1]) - max(a[0], b[0])
    return overlap / (max(a[1], b[1]) - min(a[0], b[0])) if overlap > 0 else 0.0


def _center(interval: tuple[float, float]) -> float:
    return (interval[0] + interval[1]) / 2


def _pairs(intervals: list[tuple[float, float]]) -> list[tuple[int, int]]:
    order = sorted(range(len(intervals)), key=lambda i: _center(intervals[i]))
    return [(order[a], order[b]) for a in range(len(order)) for b in range(a + 1, min(len(order), a + 1 + PAIR_REACH))]


def match(source: list[tuple[float, float]], target: list[tuple[float, float]], slope: float, offset: float) -> list[tuple[int, int, float]]:
    """One-to-one matches of mapped source intervals onto target intervals."""
    mapped = [tuple(sorted((slope * lo + offset, slope * hi + offset))) for lo, hi in source]
    # Every correspondence must agree in width, not only the two fit anchors.
    scores = sorted(((_iou(m, t), i, j) for i, m in enumerate(mapped) for j, t in enumerate(target)
                     if t[1] > t[0] and abs((m[1] - m[0]) - (t[1] - t[0])) <= WIDTH_TOLERANCE * (t[1] - t[0])),
                    reverse=True)
    used_i, used_j, found = set(), set(), []
    for score, i, j in scores:
        if score < MATCH_IOU:
            break
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        found.append((i, j, score))
    return found


def fit_pattern(source: list[tuple[float, float]], target: list[tuple[float, float]], *,
                slope_hint: float | None = None, allow_mirror: bool = True,
                direction: int | None = None) -> dict[str, Any] | None:
    """Best consensus map from source to target intervals, or None without enough support.

    A symmetric layout (evenly spaced, equal canopies) fits both directly and mirrored
    with opposite pairings; the drawing cannot say which face it is, so no map is returned.
    """
    if len(source) > MAX_ITEMS or len(target) > MAX_ITEMS:
        return None  # truncation makes the answer depend on detection order
    candidates = _fits(source, target, slope_hint, mirror=False) if direction != -1 else []
    if allow_mirror and direction != 1:
        candidates += _fits(source, target, slope_hint, mirror=True)
    if not candidates:
        return None
    candidates.sort(key=lambda fit: (fit["support"], fit["quality"]), reverse=True)
    best = candidates[0]
    best_pairs = {i: j for i, j, _ in best["matches"]}
    for other in candidates[1:]:
        # Repeated bays can have competing translations as well as mirrors.
        # One extra detection must not make a near-symmetric layout unambiguous.
        competitive = ((other["support"] == best["support"] or
                        (direction is None and other["slope"] * best["slope"] < 0
                         and other["support"] >= max(2, best["support"] - 1)
                         and other["support"] >= 0.8 * best["support"]))
                       and other["quality"] / other["support"] >= best["quality"] / best["support"] - 0.05)
        if competitive and any(i in best_pairs and best_pairs[i] != j for i, j, _ in other["matches"]):
            return None
    best.pop("quality")
    return best


def _fits(source: list[tuple[float, float]], target: list[tuple[float, float]], slope_hint: float | None,
          *, mirror: bool) -> list[dict[str, Any]]:
    if len(source) < 2 or len(target) < 2:
        return []
    candidates = {}
    needed = 2 if slope_hint else 3
    for i, j in _pairs(source):
        cs_i, cs_j = _center(source[i]), _center(source[j])
        if abs(cs_i - cs_j) < 1e-6:
            continue
        for k, l in _pairs(target) + [(b, a) for a, b in _pairs(target)]:
            slope = (_center(target[k]) - _center(target[l])) / (cs_i - cs_j)
            if (slope < 0) != mirror or not 0.05 <= abs(slope) <= 20:
                continue
            if slope_hint and abs(abs(slope) - slope_hint) / slope_hint > SLOPE_TOLERANCE:
                continue
            # Both anchors must also agree in width, not just in position.
            if any(abs(abs(slope) * (source[a][1] - source[a][0]) - (target[b][1] - target[b][0]))
                   > WIDTH_TOLERANCE * (target[b][1] - target[b][0]) for a, b in ((i, k), (j, l))):
                continue
            offset = _center(target[k]) - slope * cs_i
            found = match(source, target, slope, offset)
            if len(found) < needed:
                continue
            signature = tuple(sorted((a, b) for a, b, _ in found))
            quality = sum(score for *_, score in found)
            if signature not in candidates or quality > candidates[signature]["quality"]:
                candidates[signature] = {"version": PATTERN_VERSION, "slope": slope, "offset": offset,
                                         "matches": found, "support": len(found), "quality": quality,
                                         "scale_checked": bool(slope_hint)}
    return list(candidates.values())
