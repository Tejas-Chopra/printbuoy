"""Work out whether the part floats or sinks, and which infill makes it neutral.

A submerged part is pushed up by the weight of the water it displaces. It is
neutral when its own mass equals volume x water density.

Changing the sparse infill % changes the mass but not the outside shape. The
part's mass is split in two:

- fixed: walls, top and bottom surfaces, solid infill, ...
- infill: sparse infill, which is proportional to the infill %

so mass = fixed + infill x (new % / current %). This is close for a change of a
few %, but a big jump falls short of proportional: the prediction can be several
grams too heavy going up. Re-slice at the suggested infill, then run it again on
the new file, until the suggestion stops changing.

Units: g, mm, and densities in g/cm^3. Infill is a fraction, so 0.15 is 15%.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from printbuoy.gcode import GCodeFile, config_number
from printbuoy.massprops import MassProperties, gcode_mass_properties
from printbuoy.mesh import MeshProperties

FRESH_WATER = 0.997  # g/cm^3 at 25 C; about 0.998 at 20 C, and 1.025 for sea water

# The same feature and setting under the names used by Bambu/Orca, Prusa and Cura
_INFILL_FEATURES = ("Sparse infill", "Internal infill", "FILL")
_INFILL_SETTINGS = ("sparse_infill_density", "fill_density")


@dataclass(frozen=True)
class Buoyancy:
    """How a fully submerged part behaves in water."""

    mass: float  # g, the part
    displaced: float  # g, the water it pushes aside; also the mass that is neutral
    offset: np.ndarray  # (3,) mm, from the COM to the COB

    @property
    def net(self) -> float:
        """Net buoyancy in g: positive floats, negative sinks."""
        return self.displaced - self.mass


@dataclass(frozen=True)
class InfillSplit:
    """The part's mass, split into sparse infill and everything else."""

    infill: float  # sparse infill this was sliced with, as a fraction
    infill_mass: float  # g
    infill_com: np.ndarray  # (3,) mm
    fixed_mass: float  # g
    fixed_com: np.ndarray  # (3,) mm

    def mass_at(self, infill: float) -> float:
        """Predicted mass in g at another infill."""
        return self.fixed_mass + self._infill_mass_at(infill)

    def com_at(self, infill: float) -> np.ndarray:
        """Predicted COM in mm at another infill."""
        new = self._infill_mass_at(infill)
        total = self.fixed_mass + new
        return (self.fixed_mass * self.fixed_com + new * self.infill_com) / total

    def infill_for(self, mass: float) -> float:
        """Infill that gives this mass in g. Raises ValueError if none does."""
        infill = self.infill * (mass - self.fixed_mass) / self.infill_mass
        if infill < 0:
            raise ValueError(
                f"The part cannot be as light as {mass:.2f} g: without any sparse "
                f"infill it is still {self.fixed_mass:.2f} g. Use fewer walls or "
                "top/bottom layers."
            )
        if infill > 1:
            raise ValueError(
                f"The part cannot be as heavy as {mass:.2f} g: at 100% infill it is "
                f"about {self.mass_at(1):.2f} g. Add ballast or use a denser filament."
            )
        return infill

    def _infill_mass_at(self, infill: float) -> float:
        if not 0 <= infill <= 1:
            raise ValueError("Infill must be a fraction from 0 to 1, e.g. 0.15 for 15%.")
        return self.infill_mass * infill / self.infill


def buoyancy(
    part: MassProperties, shape: MeshProperties, water: float = FRESH_WATER
) -> Buoyancy:
    """Compare the part's mass and COM with the water it displaces.

    `shape` must come from the aligned STL, so that its COB is in the same
    coordinates as the COM.
    """
    if water <= 0:
        raise ValueError("Water density must be positive.")
    return Buoyancy(part.mass, shape.volume * water, shape.cob - part.com)


def split_infill(
    gcode: GCodeFile,
    density: float | None = None,
    diameter: float | None = None,
    infill: float | None = None,
) -> InfillSplit:
    """Split the part's mass into sparse infill and everything else.

    The infill % is read from the slicer settings. Pass `infill` (a fraction) to
    override it, e.g. if this object has its own infill in the slicer. Density and
    diameter work as in gcode_mass_properties.
    """
    if infill is None:
        infill = _infill_setting(gcode.config)
    if not 0 < infill <= 1:
        raise ValueError("Infill must be a fraction above 0 and up to 1, e.g. 0.15 for 15%.")

    is_infill = gcode.part.feature_mask(_INFILL_FEATURES)
    if not is_infill.any():
        raise ValueError(
            "The G-code has no sparse infill, so there is nothing to scale. Slice it "
            "with some sparse infill (not 0% or 100%) first."
        )
    if is_infill.all():
        raise ValueError("The G-code has only sparse infill, so it is not a normal print.")

    sparse, fixed = (
        gcode_mass_properties(replace(gcode, part=gcode.part.subset(mask)), density, diameter)
        for mask in (is_infill, ~is_infill)
    )
    return InfillSplit(infill, sparse.mass, sparse.com, fixed.mass, fixed.com)


def _infill_setting(config: dict[str, str]) -> float:
    """Sparse infill from the slicer settings, as a fraction."""
    for key in _INFILL_SETTINGS:
        value = config_number(config, key)
        if value is not None:
            return value if "%" in config[key] else value / 100
    raise ValueError("The G-code has no sparse infill setting. Pass infill=... instead.")