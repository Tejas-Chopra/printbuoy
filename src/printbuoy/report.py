"""Run every step on one G-code + STL pair and present the results.

build_report() does the work, Report.to_text() makes the table for the terminal,
and Report.to_dict() gives the same numbers for a JSON file.

A real print never weighs exactly what the slicer says, because the filament
density and the flow are a little off. So a small net buoyancy is reported as "too
close to call". Weighing the print fixes most of that: pass `measured_mass` and
all the plastic is scaled to match the scale.

Units: g, mm, cm^3 and g*mm^2. Positions are in the G-code's coordinates.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from printbuoy.align import Alignment, align_mesh
from printbuoy.balance import BalancePlan, Zones, plan_balance
from printbuoy.buoyancy import FRESH_WATER, Buoyancy, InfillSplit, buoyancy, split_infill
from printbuoy.gcode import GCodeFile, load_gcode
from printbuoy.massprops import MassProperties, gcode_mass_properties, part_masses
from printbuoy.mesh import MeshProperties, load_mesh, mesh_properties

# Rules of thumb for how far off the net buoyancy can be, as a fraction of the mass
_SLICED_MARGIN = 0.025  # filament density and flow are not known exactly
_MEASURED_MARGIN = 0.01  # only the scale and the printed size are left

_SUSPICIOUS_SCALE = 0.10  # a print this far from its slice is probably a mix-up
_NO_CLEAR_END_MM = 0.1  # with COM and COB this close, nothing turns the part
_WORTH_MENTIONING_TILT = 10  # degrees


@dataclass(frozen=True)
class Report:
    """All results for one print."""

    gcode_name: str
    stl_name: str
    gcode: GCodeFile = field(repr=False)  # the toolpaths, for the 3D viewer
    part: MassProperties  # scaled to the measured mass, if there is one
    shape: MeshProperties
    alignment: Alignment
    buoyancy: Buoyancy
    water: float  # g/cm^3
    density: float  # g/cm^3, average of the plastic; also scaled
    sliced_mass: float  # g, before scaling
    measured: bool  # True if the mass comes from a scale
    split: InfillSplit | None  # None if the infill could not be separated
    neutral_infill: float | None  # fraction, None if no infill makes it neutral
    infill_problem: str  # why neutral_infill is None, otherwise empty
    zones: Zones | None  # the two infills it was sliced with, if there are two
    balance: BalancePlan | None  # None if not asked for, or if it cannot be done
    balance_problem: str  # why balance is None, or empty if it was not asked for
    warnings: tuple[str, ...]

    @property
    def margin(self) -> float:
        """Net buoyancy in g below which the result is too close to call."""
        return self.part.mass * (_MEASURED_MARGIN if self.measured else _SLICED_MARGIN)

    @property
    def verdict(self) -> str:
        """One of: floats, sinks, too close to call."""
        if abs(self.buoyancy.net) <= self.margin:
            return "too close to call"
        return "floats" if self.buoyancy.net > 0 else "sinks"

    @property
    def up_side(self) -> str | None:
        """Side of the print that turns upward in water, e.g. "+Z", or None.

        Underwater, a part turns until its COB is straight above its COM.
        """
        if np.linalg.norm(self.buoyancy.offset) < _NO_CLEAR_END_MM:
            return None
        axis = int(np.argmax(np.abs(self.buoyancy.offset)))
        return ("+" if self.buoyancy.offset[axis] > 0 else "-") + "XYZ"[axis]

    @property
    def tilt(self) -> float:
        """Degrees between straight up and the up_side direction, once it settles."""
        if self.up_side is None:
            return 0.0
        offset = np.abs(self.buoyancy.offset)
        return math.degrees(math.acos(min(offset.max() / np.linalg.norm(offset), 1.0)))

    def to_text(self) -> str:
        """The results as a table for the terminal."""
        b = self.buoyancy
        lines = [f"WARNING: {w}" for w in self.warnings]
        if lines:
            lines.append("")
        lines += [f"{self.gcode_name} + {self.stl_name}", "", "Mass"]
        if self.measured:
            change = 100 * (self.part.mass / self.sliced_mass - 1)
            before = self.density * self.sliced_mass / self.part.mass
            lines += [
                _row("Measured mass", f"{self.part.mass:.2f} g"),
                _row("Sliced mass", f"{self.sliced_mass:.2f} g (print is {change:+.1f}%)"),
                _row("Effective density", f"{self.density:.4f} g/cm^3 ({before:.4f} in the slice)"),
            ]
        else:
            lines += [
                _row("Mass", f"{self.part.mass:.2f} g (from the slice)"),
                _row("Plastic density", f"{self.density:.4f} g/cm^3"),
            ]
        lines += [
            _row("COM", f"{_xyz(self.part.com)} mm"),
            _row("Inertia about COM", f"{_xyz(self.part.inertia[0], 0)} g*mm^2"),
            _row("", _xyz(self.part.inertia[1], 0)),
            _row("", _xyz(self.part.inertia[2], 0)),
            _row("Principal moments", f"{_xyz(self.part.principal_moments, 0)} g*mm^2"),
            "",
            "Shape",
            _row("Volume", f"{self.shape.volume:.2f} cm^3"),
            _row("Size", f"{_xyz(self.shape.size)} mm"),
            _row("COB", f"{_xyz(self.shape.cob)} mm"),
            _row("STL moved by", f"{_xyz(self.alignment.offset)} mm to line up with the print"),
            "",
            f"In water ({self.water:g} g/cm^3)",
            _row("Water displaced", f"{b.displaced:.2f} g"),
            _row("Net buoyancy", f"{b.net:+.2f} g (+ floats, - sinks)"),
            _row("Result", self._verdict_text()),
            _row("COM to COB", f"{_xyz(b.offset)} mm"),
            _row("Points up", self._up_text()),
            "",
            "Infill",
            *self._infill_lines(),
        ]
        if self.balance or self.balance_problem:
            lines += ["", "Balance", *self._balance_lines()]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """The results as plain numbers, lists and text, ready for JSON."""
        split = self.split
        misfit = self.alignment.misfit
        return {
            "gcode": self.gcode_name,
            "stl": self.stl_name,
            "warnings": list(self.warnings),
            "mass_g": self.part.mass,
            "mass_is_measured": self.measured,
            "sliced_mass_g": self.sliced_mass,
            "plastic_density_g_cm3": self.density,
            "com_mm": self.part.com.tolist(),
            "inertia_g_mm2": self.part.inertia.tolist(),
            "principal_moments_g_mm2": self.part.principal_moments.tolist(),
            "principal_axes": self.part.principal_axes.T.tolist(),  # one axis per row
            "volume_cm3": self.shape.volume,
            "size_mm": self.shape.size.tolist(),
            "cob_mm": self.shape.cob.tolist(),
            "stl_moved_by_mm": self.alignment.offset.tolist(),
            "stl_misfit_mm": misfit if math.isfinite(misfit) else None,
            "water_density_g_cm3": self.water,
            "displaced_g": self.buoyancy.displaced,
            "net_buoyancy_g": self.buoyancy.net,
            "margin_g": self.margin,
            "verdict": self.verdict,
            "com_to_cob_mm": self.buoyancy.offset.tolist(),
            "up_side": self.up_side,
            "tilt_deg": self.tilt,
            "infill_percent": 100 * split.infill if split else None,
            "infill_mass_g": split.infill_mass if split else None,
            "fixed_mass_g": split.fixed_mass if split else None,
            "neutral_infill_percent": (
                100 * self.neutral_infill if self.neutral_infill is not None else None
            ),
            "infill_problem": self.infill_problem or None,
            "balance": self._balance_dict(),
            "balance_problem": self.balance_problem or None,
        }

    def _verdict_text(self) -> str:
        if self.verdict != "too close to call":
            return self.verdict.upper()
        text = f"TOO CLOSE TO CALL (within {self.margin:.1f} g)"
        return text if self.measured else text + ", weigh the print to be sure"

    def _up_text(self) -> str:
        if self.up_side is None:
            return "no clear side, COM and COB are almost the same point"
        names = {"+Z": "the top of the print", "-Z": "the bottom of the print"}
        text = names.get(self.up_side, f"the {self.up_side} side of the print")
        if self.tilt > _WORTH_MENTIONING_TILT:
            text += f", tilted about {self.tilt:.0f} degrees"
        return text

    def _balance_dict(self) -> dict | None:
        plan = self.balance
        if plan is None:
            return None
        return {
            "axis": "XYZ"[plan.axis],
            "wanted_offset_mm": plan.wanted,
            "cut_mm": plan.zones.cut,
            "low_infill_percent": 100 * plan.zones.low,
            "high_infill_percent": 100 * plan.zones.high,
            "expected_mass_g": plan.mass,
            "expected_net_buoyancy_g": plan.net,
            "expected_com_to_cob_mm": plan.offset.tolist(),
        }

    def _balance_lines(self) -> list[str]:
        plan = self.balance
        if plan is None:
            return [f"  {self.balance_problem}"]
        axis, zones = "XYZ"[plan.axis], plan.zones
        where = "above the bed" if axis == "Z" else f"from the low {axis} end"
        command = f"--balance {plan.wanted:g} --zones {zones.cut:g} "
        command += f"{100 * zones.low:.0f} {100 * zones.high:.0f}"
        if axis != "XYZ"[int(np.argmax(self.shape.size))]:
            command += f" --axis {axis.lower()}"
        if self.measured:
            command += f" --density {self.density:.4f}"
        if zones == self.zones:
            check = "This slice already has the closest whole percents."
        else:
            check = (
                "To check that, re-slice with these and run this again. Keep --water or\n"
                f"  --density if you used them, and add:\n    {command}"
            )
        return [
            _row("Wanted", f"neutral, COM to COB {plan.wanted:g} mm along {axis}"),
            _row("Cut at", f"{zones.cut:g} mm {where}"),
            _row("Infill below cut", f"{zones.low:.0%}"),
            _row("Infill above cut", f"{zones.high:.0%}"),
            _row("Expected net", f"{plan.net:+.2f} g"),
            _row("Expected offset", f"{_xyz(plan.offset)} mm"),
            f"  {check}",
        ]

    def _infill_lines(self) -> list[str]:
        if self.zones:
            zones = self.zones
            text = f"{zones.low:.1%} below {zones.cut:g} mm, {zones.high:.1%} above"
            return [_row("Sliced at", text)]
        if self.split is None:
            return [f"  {self.infill_problem}"]
        split = self.split
        per_percent = split.infill_mass / split.infill / 100
        lines = [
            _row("Sliced at", f"{split.infill:.1%}"),
            _row("Infill / the rest", f"{split.infill_mass:.2f} g / {split.fixed_mass:.2f} g"),
            _row("Each 1% adds", f"about {per_percent:.2f} g"),
        ]
        if self.neutral_infill is None:
            return [*lines, f"  {self.infill_problem}"]
        lines.append(_row("Neutral at", f"about {self.neutral_infill:.1%}"))
        if round(100 * self.neutral_infill) != round(100 * split.infill):
            # The measured mass belongs to this slice, so it cannot be used on a new
            # one. The density that it gave can.
            option = f" with --density {self.density:.4f}" if self.measured else ""
            lines.append(f"  To check that, re-slice at the new infill and run this again{option}.")
        return lines


def build_report(
    gcode_path: str | Path,
    stl_path: str | Path,
    *,
    density: float | None = None,
    diameter: float | None = None,
    water: float = FRESH_WATER,
    measured_mass: float | None = None,
    infill: float | None = None,
    plate: int | None = None,
    turn: tuple[float, float, float] = (0, 0, 0),
    balance: float | None = None,
    axis: str | None = None,
    zones: Zones | None = None,
) -> Report:
    """Read both files and work out everything.

    `density` and `diameter` override the slicer's filament settings.
    `measured_mass` is the dry weight in g of a print made from this exact G-code,
    without brim or supports. `infill` is a fraction. `turn` works as in align_mesh.

    `balance` is a wanted COM to COB offset in mm. It asks for two infills that give
    that offset along `axis` ("x", "y" or "z", or the part's longest side if None)
    and make the part neutral. If the G-code already has two infills, pass them as
    `zones`.
    """
    if balance is None and (axis or zones):
        raise ValueError("The axis and zones are only used to balance the part. Add balance too.")
    if balance is not None and not math.isfinite(balance):
        raise ValueError("The wanted offset must be a number of mm.")
    if zones and not (zones.cut > 0 and 0 < zones.low <= 1 and 0 < zones.high <= 1):
        raise ValueError("Zones need a cut above 0 mm and two infills above 0% and up to 100%.")
    if measured_mass is not None and not 0 < measured_mass < math.inf:
        raise ValueError("The measured mass must be a positive number of grams.")

    # Collect warnings, so they end up in the report and in the JSON
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.simplefilter("ignore", DeprecationWarning)
        gcode = load_gcode(gcode_path, plate=plate)
        part = gcode_mass_properties(gcode, density, diameter)
        alignment = align_mesh(load_mesh(stl_path), gcode, turn=turn)
        shape = mesh_properties(alignment.mesh)
    messages = [str(w.message) for w in caught]

    sliced_mass = part.mass
    # At 1 g/cm^3, the mass in g is the volume of plastic in cm^3
    plastic_volume = gcode_mass_properties(gcode, 1.0, diameter).mass

    split, neutral_infill, infill_problem = None, None, ""
    try:
        if zones is None:  # with two infills, there is no single % to scale
            split = split_infill(gcode, density, diameter, infill)
    except ValueError as error:  # e.g. a solid part; everything else still works
        infill_problem = str(error)

    if measured_mass is not None:
        # The same plastic in the same places, only lighter or heavier: masses and
        # inertia scale, and the COM stays where it is.
        scale = measured_mass / sliced_mass
        part = replace(
            part,
            mass=measured_mass,
            inertia=part.inertia * scale,
            principal_moments=part.principal_moments * scale,
        )
        if split:
            split = replace(
                split,
                infill_mass=split.infill_mass * scale,
                fixed_mass=split.fixed_mass * scale,
            )
        if abs(scale - 1) > _SUSPICIOUS_SCALE:
            messages.append(
                f"The measured mass is {100 * (scale - 1):+.0f}% from the sliced mass. "
                "Check that it is in grams, that the print was dry, and that it was "
                "made from this exact G-code."
            )

    result = buoyancy(part, shape, water)
    if split:
        try:
            neutral_infill = split.infill_for(result.displaced)
        except ValueError as error:
            infill_problem = str(error)

    plan, balance_problem = None, ""
    if balance is not None:
        try:
            if not (split or zones):
                raise ValueError(infill_problem)
            plan = plan_balance(
                gcode,
                part_masses(gcode, density, diameter) * (part.mass / sliced_mass),
                shape.cob,
                result.displaced,
                alignment.mesh.bounds,
                zones or split.infill,
                axis="xyz".index(axis) if axis else int(np.argmax(shape.size)),
                wanted=balance,
            )
        except ValueError as error:
            balance_problem = str(error)

    return Report(
        gcode_name=Path(gcode_path).name,
        stl_name=Path(stl_path).name,
        gcode=gcode,
        part=part,
        shape=shape,
        alignment=alignment,
        buoyancy=result,
        water=water,
        density=part.mass / plastic_volume,
        sliced_mass=sliced_mass,
        measured=measured_mass is not None,
        split=split,
        neutral_infill=neutral_infill,
        infill_problem=infill_problem,
        zones=zones,
        balance=plan,
        balance_problem=balance_problem,
        warnings=tuple(messages),
    )


def _row(label: str, value: str) -> str:
    return f"  {label:<19}{value}"


def _xyz(values: np.ndarray, decimals: int = 2) -> str:
    # Adding 0.0 turns -0.0 into 0.0
    return "(" + ", ".join(f"{round(float(v), decimals) + 0.0:.{decimals}f}" for v in values) + ")"
