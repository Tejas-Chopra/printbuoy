"""Turn extrusion segments into mass, centre of mass and inertia.

Each segment is treated as a thin uniform rod. Its mass comes from the filament
pushed (volume = filament length x filament cross-section), not from the bead
shape, so partial infill and over/under-extrusion are handled automatically.

Units: mm, g and g*mm^2 (1 g*mm^2 = 1e-9 kg*m^2). Density is in g/cm^3.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from printbuoy.gcode import GCodeFile, Segments, config_number

_MM3_PER_CM3 = 1000.0


@dataclass(frozen=True)
class MassProperties:
    """Mass properties of a set of segments, in the G-code's coordinates."""

    mass: float  # g
    com: np.ndarray  # (3,) mm
    inertia: np.ndarray  # (3, 3) g*mm^2, about the COM, along the G-code X/Y/Z axes
    principal_moments: np.ndarray  # (3,) g*mm^2, smallest first
    principal_axes: np.ndarray  # (3, 3), column i is the unit axis for moment i


def segment_masses(
    segments: Segments,
    density: float | np.ndarray,
    diameter: float | np.ndarray = 1.75,
) -> np.ndarray:
    """Mass of each segment in g. Density in g/cm^3, filament diameter in mm.

    Both can be one number, or an array with one value per segment.
    """
    if np.any(np.asarray(density) <= 0) or np.any(np.asarray(diameter) <= 0):
        raise ValueError("Filament density and diameter must be positive.")
    area = np.pi * np.asarray(diameter) ** 2 / 4  # mm^2
    return segments.filament * area * density / _MM3_PER_CM3


def mass_properties(segments: Segments, masses: np.ndarray) -> MassProperties:
    """Combine segments with known masses (g) into total mass, COM and inertia."""
    masses = np.asarray(masses, dtype=float)
    if masses.shape != (len(segments),):
        raise ValueError("Need exactly one mass per segment.")
    total = float(masses.sum())
    if total <= 0:
        raise ValueError("No extruded material, so there are no mass properties.")

    com = masses @ segments.midpoints / total

    # Second moment matrix S = sum of m * (r r^T + v v^T / 12), where r goes from
    # the COM to the rod's midpoint and v runs from one end of the rod to the other.
    # The r term is the parallel axis theorem; the v term is the rod's own spread.
    r = segments.midpoints - com
    v = segments.end - segments.start
    second_moment = (r.T * masses) @ r + (v.T * masses) @ v / 12
    inertia = np.trace(second_moment) * np.eye(3) - second_moment

    moments, axes = np.linalg.eigh(inertia)  # sorted, smallest first
    if np.linalg.det(axes) < 0:  # keep the axes right-handed
        axes[:, 2] *= -1
    return MassProperties(total, com, inertia, moments, axes)


def gcode_mass_properties(
    gcode: GCodeFile,
    density: float | None = None,
    diameter: float | None = None,
) -> MassProperties:
    """Mass properties of the finished part (excluded extrusion is left out).

    Density and diameter are read from the slicer settings for each tool. Pass a
    value to override the slicer, e.g. a density you measured yourself.

    G-code Z is the nozzle height, which is the top of the bead. The centre of the
    bead is half a layer lower, so the COM is moved down by half the layer height
    if the slicer settings give one.
    """
    props = mass_properties(gcode.part, part_masses(gcode, density, diameter))
    # Moving the whole part does not change its inertia about its own COM.
    com = props.com - np.array([0.0, 0.0, half_layer(gcode)])
    return MassProperties(
        props.mass, com, props.inertia, props.principal_moments, props.principal_axes
    )


def part_masses(
    gcode: GCodeFile, density: float | None = None, diameter: float | None = None
) -> np.ndarray:
    """Mass in g of each segment of the part. Arguments as in gcode_mass_properties."""
    return segment_masses(
        gcode.part,
        density=_per_segment(gcode, "filament_density", density),
        diameter=_per_segment(gcode, "filament_diameter", diameter),
    )


def half_layer(gcode: GCodeFile) -> float:
    """How far in mm the middle of a bead is below its G-code Z, 0 if not known."""
    return (config_number(gcode.config, "layer_height") or 0.0) / 2


def _per_segment(gcode: GCodeFile, key: str, override: float | None) -> np.ndarray:
    """One value per part segment, from the override or each tool's slicer setting."""
    tools = gcode.part.tool
    values = np.empty(len(tools))
    for tool in np.unique(tools):
        value = override
        if value is None:
            value = config_number(gcode.config, key, index=int(tool))
        if value is None:
            name = key.removeprefix("filament_")
            raise ValueError(f"The G-code has no {key} setting. Pass {name}=... instead.")
        values[tools == tool] = value
    return values