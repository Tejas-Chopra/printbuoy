"""Read G-code into extrusion segments.

Written for Bambu Studio first, and also understands the comment styles of
Orca, Prusa and Cura.

Every extrusion move becomes one *segment*: where it starts, where it ends,
how much filament (mm) was pushed, which feature it belongs to (outer wall,
sparse infill, ...), its layer and its tool. Arcs (G2/G3) are split into short
straight pieces. Travel moves, retractions and un-retractions deposit no
plastic and are skipped.

Extrusion that is printed but removed afterwards (purge line, prime tower,
skirt, brim, supports) is kept separately in ``GCodeFile.excluded``, so it
does not count toward the part's mass.
"""

from __future__ import annotations

import math
import re
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import numpy as np

# Features that are printed but are not part of the finished object.
# A feature is excluded if its name starts with any of these (case-insensitive),
# so "support" also covers "Support interface" and "Support transition".
DEFAULT_EXCLUDED_FEATURES: frozenset[str] = frozenset(
    {"prime tower", "wipe tower", "skirt", "brim", "custom", "purge", "support"}
)

# "; FEATURE: Outer wall" (Bambu) or ";TYPE:External perimeter" (Prusa/Orca/Cura)
_FEATURE_RE = re.compile(r"^\s*(?:FEATURE|TYPE)\s*:\s*(.+?)\s*$", re.IGNORECASE)
# "; CHANGE_LAYER" (Bambu), ";LAYER_CHANGE" (Prusa/Orca), ";LAYER:12" (Cura)
_LAYER_MARKERS = ("CHANGE_LAYER", "LAYER_CHANGE")
_TOOL_RE = re.compile(r"^T(\d+)$", re.IGNORECASE)
_MAX_TOOL = 63  # Bambu uses T255, T1000... for special moves; those are not tools


@dataclass
class Segments:
    """A set of straight extrusion segments, stored as parallel numpy arrays."""

    start: np.ndarray  # (N, 3) mm
    end: np.ndarray  # (N, 3) mm
    filament: np.ndarray  # (N,) mm of filament pushed during the segment
    feature: np.ndarray  # (N,) int, index into feature_names
    layer: np.ndarray  # (N,) int, -1 = before the first layer marker
    tool: np.ndarray  # (N,) int
    feature_names: list[str]

    def __len__(self) -> int:
        return len(self.filament)

    @property
    def lengths(self) -> np.ndarray:
        """Length of each segment in mm."""
        return np.linalg.norm(self.end - self.start, axis=1)

    @property
    def midpoints(self) -> np.ndarray:
        """Midpoint of each segment in mm."""
        return 0.5 * (self.start + self.end)

    def subset(self, mask: np.ndarray) -> Segments:
        """Return only the segments where mask is True."""
        mask = np.asarray(mask, dtype=bool)
        return Segments(
            self.start[mask],
            self.end[mask],
            self.filament[mask],
            self.feature[mask],
            self.layer[mask],
            self.tool[mask],
            self.feature_names,
        )

    def feature_mask(self, names: Iterable[str]) -> np.ndarray:
        """True for segments whose feature name is in `names` (case-insensitive)."""
        wanted = {n.strip().lower() for n in names}
        ids = [i for i, n in enumerate(self.feature_names) if n.lower() in wanted]
        return np.isin(self.feature, ids)

    def filament_by_feature(self) -> dict[str, float]:
        """Total filament (mm) per feature name, for features that have any."""
        totals = np.bincount(
            self.feature, weights=self.filament, minlength=len(self.feature_names)
        )
        return {n: float(t) for n, t in zip(self.feature_names, totals) if t > 0}


@dataclass
class GCodeFile:
    """Everything read from one G-code file."""

    part: Segments  # extrusion that ends up in the finished part
    excluded: Segments  # printed but removed: purge, prime tower, supports, ...
    config: dict[str, str] = field(default_factory=dict)  # slicer settings block
    header: dict[str, str] = field(default_factory=dict)  # slicer header block
    source: str = ""


def read_gcode_text(path: str | Path, plate: int | None = None) -> str:
    """Return the G-code text from a .gcode file or a Bambu .gcode.3mf archive."""
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = sorted(n for n in z.namelist() if n.lower().endswith(".gcode"))
            if not names:
                raise ValueError(
                    f"{path.name} contains no G-code. In Bambu Studio, slice the "
                    "plate and use 'Export plate sliced file' to get a .gcode.3mf."
                )
            if plate is not None:
                wanted = f"metadata/plate_{plate}.gcode"
                matches = [n for n in names if n.lower() == wanted]
                if not matches:
                    raise ValueError(f"No plate {plate} in {path.name}. Found: {names}")
                name = matches[0]
            elif len(names) == 1:
                name = names[0]
            else:
                raise ValueError(
                    f"{path.name} has several plates: {names}. Choose one with plate=N."
                )
            return z.read(name).decode("utf-8", errors="replace")
    return path.read_text(encoding="utf-8", errors="replace")


def load_gcode(
    path: str | Path,
    plate: int | None = None,
    excluded_features: Iterable[str] = DEFAULT_EXCLUDED_FEATURES,
    arc_resolution_mm: float = 0.5,
) -> GCodeFile:
    """Read a .gcode or .gcode.3mf file and parse it into segments."""
    text = read_gcode_text(path, plate)
    return parse_gcode(
        text.splitlines(),
        excluded_features=excluded_features,
        arc_resolution_mm=arc_resolution_mm,
        source=str(path),
    )


def parse_gcode(
    lines: Iterable[str],
    excluded_features: Iterable[str] = DEFAULT_EXCLUDED_FEATURES,
    arc_resolution_mm: float = 0.5,
    source: str = "",
) -> GCodeFile:
    """Parse G-code lines into part and excluded extrusion segments."""
    parser = _Parser(arc_resolution_mm)
    for line in lines:
        code, _, comment = line.partition(";")
        if comment:
            parser.handle_comment(comment)
        if code.strip():
            parser.handle_code(code)

    segs = parser.segments()
    excluded_names = {n.strip().lower() for n in excluded_features}
    is_excluded_feature = np.array(
        [_is_excluded(n, excluded_names) for n in segs.feature_names], dtype=bool
    )
    mask = is_excluded_feature[segs.feature] if len(segs) else np.zeros(0, dtype=bool)
    # If the file marks layers, anything before the first layer is start-up
    # G-code (purge lines, nozzle wipes) and is not part of the object.
    if parser.layer >= 0:
        mask = mask | (segs.layer < 0)

    return GCodeFile(
        part=segs.subset(~mask),
        excluded=segs.subset(mask),
        config=parser.config,
        header=parser.header,
        source=source,
    )


def config_number(config: dict[str, str], key: str, index: int = 0) -> float | None:
    """Read a number from the slicer config, e.g. filament_density.

    Multi-filament values like "1.27,1.24" are split and `index` picks one.
    Percentages like "15%" are returned as fractions (0.15).
    Returns None if the key is missing or not a number.
    """
    raw = config.get(key)
    if raw is None:
        return None
    parts = [p.strip() for p in raw.replace(";", ",").split(",") if p.strip()]
    if not parts:
        return None
    value = parts[index] if index < len(parts) else parts[0]
    try:
        if value.endswith("%"):
            return float(value[:-1]) / 100.0
        return float(value)
    except ValueError:
        return None


def _is_excluded(name: str, excluded: set[str]) -> bool:
    low = name.lower()
    return any(low.startswith(e) for e in excluded if e)


class _Parser:
    """Tracks machine state line by line and records extrusion segments."""

    def __init__(self, arc_resolution_mm: float) -> None:
        self.pos = [0.0, 0.0, 0.0]
        self.e = 0.0  # extruder position, used in absolute E mode
        self.abs_xyz = True  # G90 (default) / G91
        self.e_mode_abs = True  # M82 (firmware default) / M83
        self.g91 = False  # G91 also makes E relative
        self.scale = 1.0  # G21 mm (default) / G20 inches
        self.feature = ""
        self.layer = -1
        self.tool = 0
        self.arc_res = max(arc_resolution_mm, 1e-3)
        self.config: dict[str, str] = {}
        self.header: dict[str, str] = {}
        self._block: str | None = None
        self._feature_ids: dict[str, int] = {}
        self._feature_names: list[str] = []
        # one row per segment: x0, y0, z0, x1, y1, z1, filament, feature, layer, tool
        self._rows: list[tuple[float, ...]] = []

    # ---------- comments ----------
    def handle_comment(self, text: str) -> None:
        s = text.strip()
        upper = s.upper()
        if upper == "CONFIG_BLOCK_START":
            self._block = "config"
            return
        if upper == "HEADER_BLOCK_START":
            self._block = "header"
            return
        if upper in ("CONFIG_BLOCK_END", "HEADER_BLOCK_END"):
            self._block = None
            return
        if self._block == "config":
            key, sep, value = s.partition("=")
            if sep:
                self.config[key.strip()] = value.strip()
            return
        if self._block == "header":
            key, sep, value = s.partition(":")
            if sep:
                self.header[key.strip()] = value.strip()
            return

        m = _FEATURE_RE.match(s)
        if m:
            self.feature = " ".join(m.group(1).split())
        elif upper in _LAYER_MARKERS or upper.startswith("LAYER:"):
            self.layer += 1

    # ---------- commands ----------
    def handle_code(self, code: str) -> None:
        tokens = code.split()
        cmd = tokens[0].upper()
        if len(cmd) > 1 and cmd[0] in "GM" and cmd[1:].isdigit():
            cmd = cmd[0] + str(int(cmd[1:]))  # G01 -> G1

        params: dict[str, float] = {}
        for tok in tokens[1:]:
            try:
                params[tok[0].upper()] = float(tok[1:])
            except ValueError:
                pass  # e.g. Bambu's "M620 S0A": not a number, not needed

        if cmd in ("G0", "G1", "G2", "G3"):
            self._move(cmd, params)
        elif cmd == "G90":
            self.abs_xyz, self.g91 = True, False
        elif cmd == "G91":
            self.abs_xyz, self.g91 = False, True
        elif cmd == "M82":
            self.e_mode_abs = True
        elif cmd == "M83":
            self.e_mode_abs = False
        elif cmd == "G20":
            self.scale = 25.4
        elif cmd == "G21":
            self.scale = 1.0
        elif cmd == "G92":
            self._set_position(params)
        else:
            m = _TOOL_RE.match(cmd)
            if m and int(m.group(1)) <= _MAX_TOOL:
                self.tool = int(m.group(1))

    @property
    def _e_relative(self) -> bool:
        return self.g91 or not self.e_mode_abs

    def _set_position(self, p: dict[str, float]) -> None:
        if not p:  # bare G92 zeroes every axis
            self.pos = [0.0, 0.0, 0.0]
            self.e = 0.0
            return
        for i, ax in enumerate("XYZ"):
            if ax in p:
                self.pos[i] = p[ax] * self.scale
        if "E" in p:
            self.e = p["E"] * self.scale

    def _move(self, cmd: str, p: dict[str, float]) -> None:
        start = list(self.pos)
        target = list(self.pos)
        for i, ax in enumerate("XYZ"):
            if ax in p:
                v = p[ax] * self.scale
                target[i] = v if self.abs_xyz else start[i] + v

        de = 0.0
        if "E" in p:
            v = p["E"] * self.scale
            if self._e_relative:
                de = v
                self.e += v
            else:
                de = v - self.e
                self.e = v

        if cmd in ("G2", "G3"):
            points = self._arc_points(start, target, p, clockwise=(cmd == "G2"))
        else:
            points = [target]
        self._record(start, points, de)
        self.pos = target

    def _record(self, start: list[float], points: list[list[float]], de: float) -> None:
        if de <= 0:  # travel or retraction: nothing deposited
            return
        path = [start, *points]
        pairs = list(pairwise(path))
        lengths = [math.dist(a, b) for a, b in pairs]
        total = sum(lengths)
        if total <= 1e-9:  # extruding in place (un-retract / prime): not deposited
            return
        fid = self._feature_id(self.feature)
        for (a, b), length in zip(pairs, lengths):
            if length > 0:
                self._rows.append(
                    (*a, *b, de * length / total, fid, self.layer, self.tool)
                )

    def _arc_points(
        self, start: list[float], end: list[float], p: dict[str, float], clockwise: bool
    ) -> list[list[float]]:
        """Split a G2/G3 arc in the XY plane into short straight pieces."""
        x0, y0, z0 = start
        x1, y1, z1 = end
        if "I" in p or "J" in p:
            cx = x0 + p.get("I", 0.0) * self.scale
            cy = y0 + p.get("J", 0.0) * self.scale
        elif "R" in p:
            r = p["R"] * self.scale
            dx, dy = x1 - x0, y1 - y0
            d = math.hypot(dx, dy)
            if d == 0 or abs(r) < d / 2:
                return [end]  # not a valid arc; treat as a straight move
            h = math.sqrt(r * r - d * d / 4)
            side = -1.0 if clockwise else 1.0
            if r < 0:
                side = -side
            cx = (x0 + x1) / 2 + side * h * (-dy / d)
            cy = (y0 + y1) / 2 + side * h * (dx / d)
        else:
            return [end]

        radius = math.hypot(x0 - cx, y0 - cy)
        if radius == 0:
            return [end]
        a0 = math.atan2(y0 - cy, x0 - cx)
        a1 = math.atan2(y1 - cy, x1 - cx)
        sweep = a1 - a0
        if clockwise and sweep >= 0:
            sweep -= 2 * math.pi
        elif not clockwise and sweep <= 0:
            sweep += 2 * math.pi

        arc_len = math.hypot(abs(sweep) * radius, z1 - z0)
        n = max(1, math.ceil(arc_len / self.arc_res))
        points = []
        for k in range(1, n + 1):
            a = a0 + sweep * k / n
            points.append(
                [
                    cx + radius * math.cos(a),
                    cy + radius * math.sin(a),
                    z0 + (z1 - z0) * k / n,
                ]
            )
        points[-1] = list(end)  # land exactly on the commanded end point
        return points

    # ---------- output ----------
    def _feature_id(self, name: str) -> int:
        if name not in self._feature_ids:
            self._feature_ids[name] = len(self._feature_names)
            self._feature_names.append(name)
        return self._feature_ids[name]

    def segments(self) -> Segments:
        rows = np.array(self._rows, dtype=float).reshape(-1, 10)
        return Segments(
            start=rows[:, 0:3],
            end=rows[:, 3:6],
            filament=rows[:, 6],
            feature=rows[:, 7].astype(np.int64),
            layer=rows[:, 8].astype(np.int64),
            tool=rows[:, 9].astype(np.int64),
            feature_names=list(self._feature_names),
        )