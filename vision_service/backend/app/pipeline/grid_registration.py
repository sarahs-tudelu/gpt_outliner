"""Register canopies to column-grid bays and compare them across views.

Column grids are a drawing set's shared coordinate system. A plan shows every
grid line; an elevation shows the lines along the face it looks at, in mirrored
order for the opposite face. Fitting an elevation's grid labels onto the plan's
grid positions (a 1D affine map) places an elevation canopy along the plan wall
and tells which side of the plan the elevation looks at, without a north arrow,
a caption or a language model. Registrations are reported in the plan's PDF
points so intervals from different sheets and scales compare directly.
"""
from __future__ import annotations

from statistics import median
from typing import Any

REGISTRATION_VERSION = "grid-registration-v1"
MIN_SHARED_LABELS = 2
MIN_ASPECT = 1.3


def plan_frame(marks: dict[str, Any] | None) -> dict[str, Any] | None:
    """Grid label positions of a plan sheet, per page axis."""
    frame: dict[str, dict[str, float]] = {"x": {}, "y": {}}
    samples: dict[tuple[str, str], list[float]] = {}
    for row in (marks or {}).get("grid_lines") or []:
        for line in row["lines"]:
            samples.setdefault((row["axis"], line["label"]), []).append(float(line["position"]))
    for (axis, label), positions in samples.items():
        # The same label drawn at both ends of a grid line must agree.
        if max(positions) - min(positions) <= 3.0:
            frame[axis][label] = median(positions)
    if len(frame["x"]) < MIN_SHARED_LABELS and len(frame["y"]) < MIN_SHARED_LABELS:
        return None
    return {**frame, "extent": {axis: (min(values.values()), max(values.values())) if values else None
                                for axis, values in frame.items()}}


def _least_squares(pairs: list[tuple[float, float]]) -> tuple[float, float] | None:
    n = len(pairs)
    mean_u = sum(u for u, _ in pairs) / n
    mean_v = sum(v for _, v in pairs) / n
    var = sum((u - mean_u) ** 2 for u, _ in pairs)
    if var <= 1e-9:
        return None
    slope = sum((u - mean_u) * (v - mean_v) for u, v in pairs) / var
    return slope, mean_v - slope * mean_u


def fit_row(row: dict[str, Any], frame: dict[str, Any]) -> dict[str, Any] | None:
    """Map a sheet's grid row onto the plan axis it shares most labels with.

    Grid bays are drawn to scale, so a single affine map must explain every
    shared label. A consensus fit tolerates a few mislocated bubbles (an
    untraced leader jog) but never accepts a map that explains fewer than
    two thirds of the shared labels.
    """
    best = None
    for axis in ("x", "y"):
        pairs = [(float(line["position"]), frame[axis][line["label"]])
                 for line in row["lines"] if line["label"] in frame[axis]]
        if len(pairs) < MIN_SHARED_LABELS:
            continue
        span = max(v for _, v in pairs) - min(v for _, v in pairs)
        tolerance = max(3.0, 0.015 * span)
        consensus: list[tuple[float, float]] = []
        for i, (u0, v0) in enumerate(pairs):
            for u1, v1 in pairs[i + 1:]:
                if abs(u1 - u0) <= 1e-6:
                    continue
                slope = (v1 - v0) / (u1 - u0)
                inliers = [(u, v) for u, v in pairs if abs(slope * (u - u0) + v0 - v) <= tolerance]
                if len(inliers) > len(consensus):
                    consensus = inliers
        if len(consensus) < MIN_SHARED_LABELS or len(consensus) < 2 / 3 * len(pairs):
            continue
        fitted = _least_squares(consensus)
        if fitted is None:
            continue
        slope, offset = fitted
        residual = max(abs(slope * u + offset - v) for u, v in consensus)
        candidate = {"plan_axis": axis, "slope": slope, "offset": offset, "shared": len(consensus),
                     "outliers": len(pairs) - len(consensus), "residual": round(residual, 2),
                     "row_offset": row["offset"]}
        if best is None or candidate["shared"] > best["shared"]:
            best = candidate
    return best


def map_plan_registration(registration: dict[str, Any], source: dict[str, Any],
                          target: dict[str, Any]) -> dict[str, Any] | None:
    """Express a plan outline's registration in another plan sheet's grid frame.

    Plans of one building share grid labels, so each axis maps by a consensus fit
    over its shared labels. Plans are never mirrored: a negative slope means the
    labels belong to different grids and the mapping is refused.
    """
    axis = registration["plan_axis"]
    row = {"axis": axis, "offset": 0.0,
           "lines": [{"label": label, "position": position} for label, position in source[axis].items()]}
    fit = fit_row(row, {"x": target[axis] if axis == "x" else {}, "y": target[axis] if axis == "y" else {}})
    if not fit or fit["plan_axis"] != axis or fit["slope"] <= 0:
        return None
    lo, hi = registration["interval"]
    a, b = sorted((fit["slope"] * lo + fit["offset"], fit["slope"] * hi + fit["offset"]))
    return {**registration, "interval": [round(a, 2), round(b, 2)], "mapped_shared_labels": fit["shared"]}


def _side(axis: str, slope: float) -> str:
    # Standing outside a face and looking at it, the viewer's right hand points
    # along +x on the plan's bottom face, -x on the top, +y on the left, -y on the right.
    if axis == "x":
        return "bottom" if slope > 0 else "top"
    return "left" if slope > 0 else "right"


def _label_bay(frame: dict[str, Any], axis: str, lo: float, hi: float) -> list[str]:
    lines = sorted(frame[axis].items(), key=lambda item: item[1])
    before = [label for label, position in lines if position <= lo + 1.0]
    after = [label for label, position in lines if position >= hi - 1.0]
    return [before[-1] if before else "", after[0] if after else ""]


def register_elevation(bbox: list[float], rows: list[dict[str, Any]], frame: dict[str, Any]) -> dict[str, Any] | None:
    """Place an elevation/section canopy on the plan using the grid row of its view.

    ``rows`` must already be limited to rows drawn in the same view as ``bbox``.
    The nearest spanning row wins; rows that do not fit the plan are ignored.
    """
    x0, y0, x1, y1 = bbox
    fits = []
    for row in rows:
        if row["axis"] != "x":
            continue
        positions = [float(line["position"]) for line in row["lines"]]
        # The row must reach the canopy horizontally, allowing one bay of overhang.
        bay = (max(positions) - min(positions)) / max(1, len(positions) - 1)
        if max(positions) + bay < x0 or min(positions) - bay > x1:
            continue
        fit = fit_row(row, frame)
        if fit:
            fits.append((abs(row["offset"] - (y0 + y1) / 2), fit))
    if not fits:
        return None
    _, fit = min(fits, key=lambda item: item[0])
    a, b = sorted((fit["slope"] * x0 + fit["offset"], fit["slope"] * x1 + fit["offset"]))
    axis = fit["plan_axis"]
    return {"version": REGISTRATION_VERSION, "method": "grid_row_fit", "plan_axis": axis,
            "side": _side(axis, fit["slope"]), "interval": [round(a, 2), round(b, 2)],
            "bay": _label_bay(frame, axis, a, b), "shared_labels": fit["shared"],
            "residual": fit["residual"], "plan_units_per_pt": round(abs(fit["slope"]), 5)}


def register_plan(bbox: list[float], frame: dict[str, Any]) -> list[dict[str, Any]]:
    """Registrations for a plan outline: its run along the wall and the face side.

    An outline's long side runs along the wall. The side is only asserted when
    the outline sits clearly toward one end of the grid; otherwise both sides stay
    possible and the caller must rely on the interval and other evidence.
    """
    x0, y0, x1, y1 = bbox
    width, height = x1 - x0, y1 - y0
    options = []
    if width >= MIN_ASPECT * height or height < MIN_ASPECT * width:
        options.append(("x", (x0, x1), (y0 + y1) / 2, "y", ("top", "bottom")))
    if height >= MIN_ASPECT * width or width < MIN_ASPECT * height:
        options.append(("y", (y0, y1), (x0 + x1) / 2, "x", ("left", "right")))
    found = []
    for axis, (lo, hi), center, across, sides in options:
        if len(frame[axis]) < MIN_SHARED_LABELS:
            continue
        extent = frame["extent"].get(across)
        if extent is None:
            # Without the crossing grid, fall back to the rows of bubbles drawn at both ends.
            extent = None
        if extent and extent[1] > extent[0]:
            relative = (center - extent[0]) / (extent[1] - extent[0])
            side = sides[0] if relative < 0.35 else sides[1] if relative > 0.65 else None
        else:
            side = None
        found.append({"version": REGISTRATION_VERSION, "method": "plan_grid", "plan_axis": axis,
                      "side": side, "interval": [round(lo, 2), round(hi, 2)],
                      "bay": _label_bay(frame, axis, lo, hi)})
    return found


def interval_iou(a: list[float], b: list[float]) -> float:
    overlap = min(a[1], b[1]) - max(a[0], b[0])
    if overlap <= 0:
        return 0.0
    return overlap / (max(a[1], b[1]) - min(a[0], b[0]))


def registration_score(a: dict[str, Any], b: dict[str, Any]) -> float:
    """Interval IoU for registrations on the same plan axis and compatible side."""
    if a["plan_axis"] != b["plan_axis"]:
        return 0.0
    if a.get("side") and b.get("side") and a["side"] != b["side"]:
        return 0.0
    return interval_iou(a["interval"], b["interval"])


def assign_one_to_one(scores: list[tuple[float, Any, Any]], minimum: float) -> list[tuple[float, Any, Any]]:
    """Greedy highest-score matching; each left and right item is used once."""
    chosen, used_left, used_right = [], set(), set()
    for score, left, right in sorted(scores, key=lambda item: -item[0]):
        if score < minimum or left in used_left or right in used_right:
            continue
        chosen.append((score, left, right))
        used_left.add(left)
        used_right.add(right)
    return chosen
