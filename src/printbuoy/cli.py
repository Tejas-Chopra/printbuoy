"""The printbuoy command: printbuoy part.gcode.3mf part.stl"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path

from printbuoy.balance import Zones
from printbuoy.buoyancy import FRESH_WATER
from printbuoy.report import build_report


def main(argv: list[str] | None = None) -> int:
    """Run the command. Returns 0 if it worked and 1 if it did not."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.balance is None and (args.axis or args.zones):
        parser.error("--axis and --zones only work together with --balance")
    try:
        report = build_report(
            args.gcode,
            args.stl,
            density=args.density,
            diameter=args.diameter,
            water=args.water,
            measured_mass=args.measured_mass,
            infill=None if args.infill is None else args.infill / 100,
            plate=args.plate,
            turn=tuple(args.turn),
            balance=args.balance,
            axis=args.axis,
            zones=args.zones and Zones(args.zones[0], args.zones[1] / 100, args.zones[2] / 100),
        )
        print(report.to_text())
        if args.json:
            text = json.dumps(report.to_dict(), indent=2, allow_nan=False)
            Path(args.json).write_text(text + "\n", encoding="utf-8")
            print(f"\nSaved {args.json}")
        if args.gif or args.mp4 or args.view:
            # Loaded only when needed, because the 3D library takes a while to start
            from printbuoy.viewer import save_movie, show

            for path in filter(None, (args.gif, args.mp4)):
                print(f"\nMaking {path}, this can take a minute...")
                save_movie(report, path)
                print(f"Saved {path}")
            if args.view:
                print("\nOpening the 3D view. Close its window to finish.")
                show(report)
    except (ImportError, OSError, ValueError) as error:  # a problem with the files or settings
        print(f"printbuoy: error: {error}", file=sys.stderr)
        return 1
    return 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="printbuoy",
        description="Mass, COM, COB, inertia and neutral-buoyancy infill of a 3D print.",
    )
    p.add_argument("gcode", help="sliced file, .gcode or .gcode.3mf")
    p.add_argument("stl", help="closed STL of the same part, in mm")
    p.add_argument(
        "--measured-mass",
        type=_positive,
        metavar="G",
        help="dry weight in g of a print made from this G-code, without brim or supports",
    )
    p.add_argument(
        "--water",
        type=_positive,
        default=FRESH_WATER,
        metavar="D",
        help="water density in g/cm^3 (default: %(default)s, fresh water; sea water is 1.025)",
    )
    p.add_argument(
        "--density",
        type=_positive,
        metavar="D",
        help="filament density in g/cm^3 (default: from the slicer)",
    )
    p.add_argument(
        "--diameter",
        type=_positive,
        metavar="MM",
        help="filament diameter in mm (default: from the slicer)",
    )
    p.add_argument(
        "--infill",
        type=_positive,
        metavar="PERCENT",
        help="sparse infill it was sliced with, e.g. 15 (default: from the slicer)",
    )
    p.add_argument(
        "--balance",
        type=_number,
        nargs="?",
        const=0.0,
        metavar="MM",
        help="find two infills that make the part neutral with this COM to COB offset "
        "(default: 0, no offset; above 0 puts the COB on the high side of the COM)",
    )
    p.add_argument(
        "--axis",
        choices=("x", "y", "z"),
        help="direction to balance along (default: the longest side of the part)",
    )
    p.add_argument(
        "--zones",
        type=_positive,
        nargs=3,
        metavar=("CUT", "LOW", "HIGH"),
        help="the two infills it was sliced with: the cut in mm, then the percent "
        "below and above it",
    )
    p.add_argument("--plate", type=int, metavar="N", help="plate to use, if there are several")
    p.add_argument(
        "--turn",
        type=float,
        nargs=3,
        default=(0, 0, 0),
        metavar=("X", "Y", "Z"),
        help="turn the STL by these degrees, if the part was turned in the slicer",
    )
    p.add_argument("--json", metavar="FILE", help="also save the results to this file")
    p.add_argument("--view", action="store_true", help="show the print, COM and COB in 3D")
    p.add_argument(
        "--gif", type=_ends_with(".gif"), metavar="FILE", help="save a turning 3D view as a .gif"
    )
    p.add_argument(
        "--mp4", type=_ends_with(".mp4"), metavar="FILE", help="save a turning 3D view as an .mp4"
    )
    return p


def _ends_with(suffix: str) -> Callable[[str], str]:
    def check(text: str) -> str:
        if not text.endswith(suffix):
            raise argparse.ArgumentTypeError(f"{text!r} does not end in {suffix}")
        return text

    return check


def _number(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of mm")
    return value


def _positive(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 < value < math.inf:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive number")
    return value


if __name__ == "__main__":
    sys.exit(main())
