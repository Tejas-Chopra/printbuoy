"""Find two infill percentages that make the part neutral and put its COM in place.

One infill % for the whole part can only set its mass. Two zones can also move the
COM, because denser infill at one end pulls the COM that way. The part is cut into
a low and a high zone, straight across one axis, and each zone has its own infill:

    mass:  fixed + low infill + high infill = mass of the water displaced
    COM:   the average position of all that mass = COB - the wanted offset

That is two equations with two unknowns, for every place where the cut can go. The
cut that needs the smallest difference between the two infills is used.

As in buoyancy.py, the mass of a zone's infill is taken to be proportional to its
infill %. That is close for small changes, so re-slice and check the result.

Units: g and mm. Infill is a fraction, so 0.15 is 15%.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from printbuoy.buoyancy import INFILL_FEATURES
from printbuoy.gcode import GCodeFile
from printbuoy.massprops import half_layer

# Very thin infill holds up the top surfaces badly, and slicers print 100% as solid
# infill, which is a different pattern.
MIN_INFILL = 0.10
MAX_INFILL = 0.95

_STEP = 1.0  # mm between the cuts that are tried


@dataclass(frozen=True)
class Zones:
    """Two infills in one part, on either side of a cut."""

    cut: float  # mm from the low end of the part; for Z, the height above the bed
    low: float  # infill below the cut, as a fraction
    high: float  # infill above the cut, as a fraction


@dataclass(frozen=True)
class BalancePlan:
    """The two infills to use, and what they should give."""

    axis: int  # 0, 1 or 2 for X, Y or Z
    wanted: float  # mm, the wanted distance from COM to COB along the axis
    zones: Zones  # rounded to whole percents, because slicers take those
    mass: float  # g, expected with these zones
    net: float  # g, expected net buoyancy
    offset: np.ndarray  # (3,) mm, expected distance from COM to COB


def plan_balance(
    gcode: GCodeFile,
    masses: np.ndarray,
    cob: np.ndarray,
    displaced: float,
    bounds: np.ndarray,
    current: float | Zones,
    axis: int = 2,
    wanted: float = 0.0,
) -> BalancePlan:
    """Work out the zones that make the part neutral with the wanted COM to COB offset.

    `masses` is the mass in g of each segment of gcode.part. `bounds` is the part's
    bounding box, (2, 3), and `cob` its COB, both in the G-code's coordinates.
    `current` is what the G-code was sliced with: one infill, or the zones. Zones
    keep their cut if possible, so that repeating this settles on an answer.

    Raises ValueError if no two infills can do it.
    """
    part = gcode.part
    is_infill = part.feature_mask(INFILL_FEATURES)
    if not is_infill.any():
        raise ValueError("The G-code has no sparse infill, so there is nothing to balance with.")
    drop = np.array([0.0, 0.0, half_layer(gcode)])  # G-code Z is the top of the bead
    fixed_mass = masses[~is_infill].sum()
    fixed_moment = masses[~is_infill] @ (part.midpoints[~is_infill] - drop)

    # Turn each line so that it runs from the low side to the high side
    start, end = part.start[is_infill] - drop, part.end[is_infill] - drop
    flip = start[:, axis] > end[:, axis]
    start[flip], end[flip] = end[flip], start[flip]
    bottom, top = bounds[0, axis], bounds[1, axis]

    # Mass that each line would have at 100% infill
    if isinstance(current, Zones):
        above = (start[:, axis] + end[:, axis]) / 2 > bottom + current.cut
        unit = masses[is_infill] / np.where(above, current.high, current.low)
    else:
        unit = masses[is_infill] / current
    total = unit.sum()
    total_moment = unit @ (start + end) / 2

    # Lines that lie flat across the axis still need a length, to avoid 0 / 0
    length = np.maximum(end[:, axis] - start[:, axis], 1e-9)

    def low_side(cut: float) -> tuple[float, np.ndarray]:
        """Mass and moment at 100% infill of everything below the cut."""
        # How much of each line is below the cut, from 0 to 1
        share = np.clip((bottom + cut - start[:, axis]) / length, 0, 1)
        mass = unit * share
        return mass.sum(), mass @ start + (mass * share / 2) @ (end - start)

    # What the infill has to add up to
    infill_mass = displaced - fixed_mass
    infill_moment = displaced * (cob[axis] - wanted) - fixed_moment[axis]
    if not MIN_INFILL * total <= infill_mass <= MAX_INFILL * total:
        raise ValueError(
            f"The part cannot be neutral with {MIN_INFILL:.0%} to {MAX_INFILL:.0%} infill, "
            "so it cannot be balanced either. Change the walls or top/bottom layers first."
        )

    best: tuple[float, float, float] | None = None  # cut, low, high
    reach: list[float] = []  # offsets that are possible while neutral
    cuts = np.arange(_STEP, top - bottom, _STEP)
    if isinstance(current, Zones):
        cuts = np.concatenate([[current.cut], cuts])
    for i, cut in enumerate(cuts):
        low_mass, low_moment = low_side(cut)
        high_mass = total - low_mass
        if min(low_mass, high_mass) < 1e-6 * total:
            continue  # no infill on one side
        low_center = low_moment[axis] / low_mass
        high_center = (total_moment - low_moment)[axis] / high_mass

        # Every neutral pair lies on a line. Find how far along it the limits allow.
        lowest = max(MIN_INFILL, (infill_mass - MAX_INFILL * high_mass) / low_mass)
        highest = min(MAX_INFILL, (infill_mass - MIN_INFILL * high_mass) / low_mass)
        for low in (lowest, highest):
            moment = low * low_mass * low_center + (infill_mass - low * low_mass) * high_center
            reach.append(cob[axis] - (fixed_moment[axis] + moment) / displaced)

        low = (infill_mass * high_center - infill_moment) / (high_center - low_center) / low_mass
        high = (infill_mass - low * low_mass) / high_mass
        if lowest <= low <= highest and (best is None or abs(high - low) < abs(best[2] - best[1])):
            best = (float(cut), float(low), float(high))
            if i == 0 and isinstance(current, Zones):
                break
    if best is None:
        raise ValueError(
            f"Two infills cannot give a COM to COB offset of {wanted:g} mm along "
            f"{'XYZ'[axis]} and keep the part neutral. They can give about "
            f"{min(reach):.1f} to {max(reach):.1f} mm."
        )

    zones = Zones(best[0], round(best[1], 2), round(best[2], 2))
    low_mass, low_moment = low_side(zones.cut)
    mass = fixed_mass + zones.low * low_mass + zones.high * (total - low_mass)
    moment = fixed_moment + zones.low * low_moment + zones.high * (total_moment - low_moment)
    return BalancePlan(axis, wanted, zones, mass, displaced - mass, cob - moment / mass)
