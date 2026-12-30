"""Move the STL into the G-code's coordinates, so COM and COB can be compared.

CAD puts the origin wherever the part was drawn. The slicer puts the part
somewhere on the print bed. To line them up, the STL is moved so that its lowest
point sits on the bed and its bounding box is centred on the print in X and Y.

That only works if the STL is the same way up as the print. Two checks look for
a part that was turned in the slicer:

1. Size: the bounding boxes must match.
2. Outline: how far the part reaches in X and Y must match layer by layer. This
   catches an upside-down part, whose bounding box is exactly the same.

Units: mm.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from itertools import product

import numpy as np
import trimesh

from printbuoy.gcode import GCodeFile, config_number

_MAX_LAYERS_COMPARED = 200  # plenty to see the shape, and keeps long prints fast
_CLEARLY_BETTER_MM = 0.1  # ignore smaller differences in fit between two turns


@dataclass(frozen=True)
class PrintOutline:
    """How far the printed part reaches, layer by layer, in G-code coordinates."""

    bounds: np.ndarray  # (2, 3) lowest and highest X/Y/Z of the whole part
    heights: np.ndarray  # (L,) Z of the middle of each layer
    reach: np.ndarray  # (L, 4) min X, min Y, max X, max Y of each layer

    @property
    def size(self) -> np.ndarray:
        """Bounding box of the print along X/Y/Z."""
        return self.bounds[1] - self.bounds[0]


@dataclass(frozen=True)
class Alignment:
    """An STL moved into G-code coordinates, and how well it fits the print."""

    mesh: trimesh.Trimesh  # a moved copy; the original is not changed
    offset: np.ndarray  # (3,) how far it was moved, after any turn
    size_difference: np.ndarray  # (3,) STL size minus print size
    misfit: float  # typical (RMS) gap between the STL and print outlines
    best_turn: tuple[float, float, float]  # differs from the turn used if one fits better


def print_outline(gcode: GCodeFile) -> PrintOutline:
    """Work out the outside shape of the print from its extrusion moves."""
    part = gcode.part
    if len(part) == 0:
        raise ValueError("No extruded material, so there is nothing to align to.")

    # Group by layer number, or by height if the file does not mark its layers.
    keys = part.layer if part.layer.max() >= 0 else part.end[:, 2].round(4)
    _, layer = np.unique(keys, return_inverse=True)
    low = np.full((layer.max() + 1, 3), np.inf)
    high = -low
    for points in (part.start, part.end):
        np.minimum.at(low, layer, points)
        np.maximum.at(high, layer, points)

    # The nozzle follows the middle of the bead, so the plastic reaches half a line
    # width further out.
    half_width = _line_width(gcode.config) / 2
    reach = np.hstack([low[:, :2] - half_width, high[:, :2] + half_width])

    # G-code Z is the top of the bead, so each layer fills the space from the
    # previous layer's Z up to its own.
    tops = high[:, 2]
    bottom = tops[0] - _first_layer_height(gcode.config)
    heights = (np.concatenate([[bottom], tops[:-1]]) + tops) / 2

    bounds = np.array(
        [[*reach[:, :2].min(axis=0), bottom], [*reach[:, 2:].max(axis=0), tops.max()]]
    )
    return PrintOutline(bounds, heights, reach)


def align_mesh(
    mesh: trimesh.Trimesh,
    gcode: GCodeFile,
    turn: tuple[float, float, float] = (0, 0, 0),
    tolerance: float = 1.0,
) -> Alignment:
    """Move a copy of the STL onto the print, and warn if the two do not match.

    `turn` rotates the STL first, by degrees about the X, then Y, then Z axis. Use
    it if the part was turned in the slicer, e.g. (180, 0, 0) for upside down.
    `tolerance` is the biggest difference in mm that is still called a match.
    """
    outline = print_outline(gcode)
    moved = mesh.copy()
    moved.apply_transform(_turn_matrix(turn))
    offset = _offset_onto_print(moved.bounds, outline)
    moved.apply_translation(offset)

    size_difference = moved.extents - outline.size
    misfit = _misfit(moved.vertices, moved.edges_unique, outline)
    size_matches = bool(np.all(np.abs(size_difference) <= tolerance))

    best_turn, best_misfit = _find_best_turn(mesh, outline, tolerance)
    better_turn = best_misfit <= tolerance and (
        not size_matches
        or (best_misfit < misfit / 2 and misfit - best_misfit > _CLEARLY_BETTER_MM)
    )
    if not better_turn:
        best_turn = turn

    problem = ""
    if not size_matches:
        problem = (
            f"The STL is {_format_size(moved.extents)} mm but the print is "
            f"{_format_size(outline.size)} mm."
        )
    elif better_turn or misfit > tolerance:
        problem = (
            "The STL is the same size as the print, but its outline is "
            f"about {misfit:.2f} mm off."
        )
    if problem:
        if better_turn:
            advice = (
                f"It fits with turn={best_turn} (degrees about X, Y, Z), so the part was "
                "probably turned in the slicer."
            )
        else:
            advice = (
                "No quarter or half turn makes it fit. Check that both files are the "
                "same version of the part, in mm, with one copy on the plate."
            )
        warnings.warn(f"{problem} {advice} The COB is wrong until this is fixed.", stacklevel=2)

    return Alignment(moved, offset, size_difference, misfit, best_turn)


def _offset_onto_print(bounds: np.ndarray, outline: PrintOutline) -> np.ndarray:
    """Shift that centres a bounding box on the print in X/Y and rests it on the bed.

    Z uses the bottom, not the middle, because the bottom is flat on the bed while
    the slicer can leave off the last bit of a pointed tip.
    """
    offset = outline.bounds.mean(axis=0) - bounds.mean(axis=0)
    offset[2] = outline.bounds[0, 2] - bounds[0, 2]
    return offset


def _find_best_turn(
    mesh: trimesh.Trimesh, outline: PrintOutline, tolerance: float
) -> tuple[tuple[int, int, int], float]:
    """Try every way to turn the part in 90 degree steps, and return the best fit."""
    turns = sorted(product((0, 90, 180, 270), repeat=3), key=_turn_effort)
    tried = set()
    best, best_misfit = (0, 0, 0), np.inf
    for turn in turns:
        matrix = _turn_matrix(turn)[:3, :3]
        if matrix.tobytes() in tried:  # e.g. (180, 180, 0) is the same as (0, 0, 180)
            continue
        tried.add(matrix.tobytes())
        vertices = mesh.vertices @ matrix.T
        bounds = np.array([vertices.min(axis=0), vertices.max(axis=0)])
        if np.any(np.abs(np.ptp(bounds, axis=0) - outline.size) > tolerance):
            continue
        vertices = vertices + _offset_onto_print(bounds, outline)
        misfit = _misfit(vertices, mesh.edges_unique, outline)
        # Simple turns come first, so a later one has to be a real improvement.
        if misfit < best_misfit - _CLEARLY_BETTER_MM / 5:
            best, best_misfit = turn, misfit
    return best, best_misfit


def _turn_effort(turn: tuple[int, int, int]) -> tuple:
    """Sort key: fewest axes first, then the smallest turn, then X before Y before Z."""
    return sum(angle != 0 for angle in turn), sum(turn), turn[::-1]


def _turn_matrix(turn: tuple[float, float, float]) -> np.ndarray:
    """4x4 rotation matrix for degrees about X, then Y, then Z."""
    matrix = trimesh.transformations.euler_matrix(*np.radians(turn), axes="sxyz")
    return matrix.round(12) + 0.0  # exact 0 and 1 for quarter turns, and no -0.0


def _misfit(vertices: np.ndarray, edges: np.ndarray, outline: PrintOutline) -> float:
    """RMS gap between the mesh and print outlines, over all layers and four sides."""
    count = len(outline.heights)
    picked = np.linspace(0, count - 1, min(count, _MAX_LAYERS_COMPARED)).astype(int)
    a, b = vertices[edges[:, 0]], vertices[edges[:, 1]]
    gaps = []
    for height, reach in zip(outline.heights[picked], outline.reach[picked]):
        # Cut the mesh at this height: find each edge that passes through it, and the
        # point where it does.
        cut = (a[:, 2] < height) != (b[:, 2] < height)
        if not cut.any():  # above the top of the mesh; the size check covers this
            continue
        p, q = a[cut], b[cut]
        t = (height - p[:, 2]) / (q[:, 2] - p[:, 2])
        xy = p[:, :2] + t[:, None] * (q[:, :2] - p[:, :2])
        gaps.append(np.concatenate([xy.min(axis=0), xy.max(axis=0)]) - reach)
    return float(np.sqrt(np.mean(np.square(gaps)))) if gaps else float("inf")


def _line_width(config: dict[str, str]) -> float:
    """Outer wall line width in mm, or 0 if the slicer settings do not give one."""
    nozzle = config_number(config, "nozzle_diameter") or 0.0
    for key in ("outer_wall_line_width", "external_perimeter_extrusion_width", "line_width"):
        width = config_number(config, key)
        if width:  # 0 means "automatic", so keep looking
            return width * nozzle if "%" in config[key] else width
    return nozzle


def _first_layer_height(config: dict[str, str]) -> float:
    """First layer height in mm, or 0 if the slicer settings do not give one."""
    for key in ("initial_layer_print_height", "first_layer_height", "layer_height"):
        height = config_number(config, key)
        if height:
            return height
    return 0.0


def _format_size(size: np.ndarray) -> str:
    return " x ".join(f"{s:.1f}" for s in size)