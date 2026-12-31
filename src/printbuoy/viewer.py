"""Show the print, its COM and its COB in 3D, in a window or as a gif/mp4.

What you see:

- Toolpaths, colored by feature. The half that faces you is cut away at first, so
  the infill shows.
- The STL as a see-through skin around the print.
- COM and COB as dots, with an arrow from COM to COB. The dots stay the same size
  on screen however far you zoom, and are drawn on top of the plastic, so they are
  never hidden inside the part.
- The inertia as an ellipsoid: a solid ellipsoid of this size, with the same mass,
  is exactly as hard to turn as the print. The three lines are its principal axes.
  It is symmetric about the COM, so it can stick out of the part. Hidden at first.
- The infill split, if the part was balanced: a see-through sheet where the infill
  changes, with the infill on each side of it and its height from the bottom.
- The inertia tensor about the COM, in numbers, along the G-code X/Y/Z axes.

Every item has a checkbox in the window that shows or hides it.

Everything is in the G-code's coordinates, in mm.
"""

from __future__ import annotations

import math
from functools import partial
from pathlib import Path

import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkRenderer

from printbuoy.gcode import Segments, config_number
from printbuoy.massprops import MassProperties
from printbuoy.report import Report

_FEATURE_COLORS = {
    "outer wall": "#e07b1f",
    "inner wall": "#d1a800",
    "overhang wall": "#8c564b",
    "sparse infill": "#4fa58a",
    "internal solid infill": "#a98bc9",
    "top surface": "#d98cb3",
    "bottom surface": "#7f8c5a",
    "bridge": "#6bb7d6",
    "gap infill": "#9a9a9a",
}
_OTHER_COLORS = ("#b5a48b", "#7d92a8", "#c2b04a", "#93b36b")  # for any other feature
_COM_COLOR = "#d40000"
_COB_COLOR = "#0047d6"
_INERTIA_COLOR = "#303030"
_STL_COLOR = "#8fa3b5"
_SPLIT_COLOR = "#c2188f"

_WINDOW = (1120, 832)  # multiples of 16, which mp4 files need
_VIEW_ANGLE = 30  # degrees, top to bottom
_TICK_MS = 33  # time between steps while spinning
_SPIN_DEGREES = 1.0  # per step, so one turn takes about 12 seconds
_MOVIES = {".gif": (72, 12), ".mp4": (240, 30)}  # frames in one turn, frames per second

_HELP = """\
middle or left drag: rotate   ctrl+middle or shift+left drag: pan   wheel: zoom
space: spin   c: close-up of COM and COB   x: cut open / whole   h: start view   q: quit
Click a box to show or hide that item. Also t: all toolpaths   m: STL   i: inertia"""

# Names of the items that are not toolpaths
_STL = "STL"
_COM = "COM"
_COB = "COB"
_ARROW = "Arrow from COM to COB"
_INERTIA = "Inertia ellipsoid"
_TENSOR = "Inertia tensor"
_SPLIT = "Infill split"
_ALL_PATHS = "All toolpaths"

# The list of items, in pixels from the bottom left corner of the window
_LIST_LEFT, _LIST_BOTTOM, _ROW_HEIGHT, _BOX_SIZE = 8, 72, 24, 16


def show(report: Report) -> None:
    """Open an interactive window, and return when it is closed."""
    Scene(report).show()


def save_movie(report: Report, path: str | Path, frames: int | None = None) -> None:
    """Save one full turn around the part as a .gif or .mp4 file."""
    suffix = Path(path).suffix
    if suffix not in _MOVIES:
        raise ValueError(f"The movie file must end in .gif or .mp4, not {Path(path).name!r}.")
    default_frames, fps = _MOVIES[suffix]
    frames = frames or default_frames

    scene = Scene(report, off_screen=True)
    try:
        if suffix == ".gif":
            scene.plotter.open_gif(str(path), fps=fps)
        else:
            scene.plotter.open_movie(str(path), framerate=fps)
        for _ in range(frames):
            scene.plotter.write_frame()
            scene.turn(360 / frames)
    finally:
        scene.plotter.close()


class Scene:
    """The 3D scene for one report. `plotter` is the PyVista plotter that draws it."""

    def __init__(self, report: Report, off_screen: bool = False) -> None:
        self.report = report
        self.com = report.part.com
        self.cob = report.shape.cob
        self.plotter = pv.Plotter(off_screen=off_screen, window_size=list(_WINDOW))
        self.plotter.set_background("white")

        self._front = _front_direction(report.alignment.mesh.extents)
        self._timer = None  # id of the running timer while spinning
        self._close_up = False
        self._cut = True
        self._actors = {}  # item name -> everything that is drawn for it
        self._whole_paths = {}  # feature name -> its toolpaths
        self._cut_paths = {}  # feature name -> the same, with the front half gone
        self._colors = {}  # item name -> color in the list
        self._shown = {}  # item name -> True or False
        self._boxes = {}  # item name -> its checkbox
        self._split_anchors = []  # points that move to the sheet's corner on the right

        self._add_toolpaths()
        self._add_stl()
        self._add_overlay()
        self._add_labels()
        self._add_split()
        self._colors[_TENSOR] = "black"
        self._shown = {name: name != _INERTIA for name in self._colors}
        self._add_results()
        if off_screen:
            self._add_list([name for name, shown in self._shown.items() if shown])
        else:
            self._add_list([*self._colors, _ALL_PATHS])
            self._add_checkboxes()
            self.plotter.add_text(_HELP, position="lower_left", font_size=9, color="black")
        self._update()
        self.home()

    def show(self) -> None:
        """Open the window with its keys, and return when it is closed."""
        keys = {
            "space": self.toggle_spin,
            "c": self.toggle_close_up,
            "x": self.toggle_cut,
            "t": self.toggle_toolpaths,
            "m": lambda: self.set_shown(_STL, not self._shown[_STL]),
            "i": lambda: self.set_shown(_INERTIA, not self._shown[_INERTIA]),
            "h": self.home,
        }
        # The same mouse buttons as SolidWorks. The left button rotates too, for laptops.
        self.plotter.enable_custom_trackball_style(
            left="rotate",
            shift_left="pan",
            control_left="pan",
            middle="rotate",
            shift_middle="dolly",
            control_middle="pan",
            right="pan",
            shift_right="pan",
            control_right="pan",
        )
        for key, action in keys.items():
            self.plotter.add_key_event(key, action)
        self.plotter.iren.add_observer("TimerEvent", self._tick)
        self.plotter.show(title=f"printbuoy: {self.report.gcode_name}")

    # ---------- what the keys do ----------
    def home(self) -> None:
        """Go back to the start view, with the whole part in the picture."""
        self._close_up = False
        low, high = self._bounds()
        half = (high - low) / 2
        half_width = math.hypot(half[0], half[1])  # as wide as it gets while spinning
        slope = math.tan(math.radians(_VIEW_ANGLE / 2))
        aspect = _WINDOW[0] / _WINDOW[1]
        half_height = half[2] + 0.3 * half_width  # the camera looks down a little
        distance = 1.1 * max(half_height, half_width / aspect) / slope + half_width
        self._look_at((low + high) / 2, self._front, distance)

    def toggle_close_up(self) -> None:
        """Zoom in until COM and COB are clearly apart, or go back."""
        if self._close_up:
            self.home()
            return
        self._close_up = True
        gap = max(float(np.linalg.norm(self.cob - self.com)), 0.1)
        direction = np.array(self.plotter.camera.position) - self.plotter.camera.focal_point
        distance = 2.5 * gap / math.tan(math.radians(_VIEW_ANGLE / 2))
        self._look_at((self.com + self.cob) / 2, direction, distance)

    def toggle_cut(self) -> None:
        """Switch between the cut-open and the whole toolpaths."""
        self._cut = not self._cut
        self._update()

    def toggle_toolpaths(self) -> None:
        """Hide all toolpaths, or show them all if they are all hidden."""
        self.show_toolpaths(not any(self._shown[name] for name in self._whole_paths))

    def show_toolpaths(self, shown: bool) -> None:
        """Show or hide the toolpaths of every feature."""
        self._shown.update(dict.fromkeys(self._whole_paths, shown))
        self._update()

    def set_shown(self, name: str, shown: bool) -> None:
        """Show or hide one item from the list, e.g. "STL" or "Outer wall"."""
        self._shown[name] = shown
        self._update()

    def toggle_spin(self) -> None:
        """Start or stop turning."""
        if self._timer is None:
            self._timer = self.plotter.iren.create_timer(_TICK_MS)
        else:
            self.plotter.iren.destroy_timer(self._timer)
            self._timer = None

    def turn(self, degrees: float) -> None:
        """Move the camera around the vertical axis through the point it looks at."""
        c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        matrix = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        camera = self.plotter.camera
        focus = np.array(camera.focal_point)
        camera.position = focus + matrix @ (np.array(camera.position) - focus)
        camera.up = matrix @ np.array(camera.up)
        self.plotter.renderer.ResetCameraClippingRange()

    def _tick(self, *_) -> None:
        if self._timer is not None:  # other timers can end up here too
            self.turn(_SPIN_DEGREES)
            self.plotter.render()

    def _update(self) -> None:
        """Make the picture and the checkboxes match what should be shown."""
        for name, actors in self._actors.items():
            for actor in actors:
                actor.SetVisibility(self._shown[name])
        for paths, cut in ((self._whole_paths, False), (self._cut_paths, True)):
            for name, actor in paths.items():
                if actor is not None:
                    actor.SetVisibility(self._shown[name] and self._cut == cut)
        for name, box in self._boxes.items():
            if name == _ALL_PATHS:
                shown = any(self._shown[feature] for feature in self._whole_paths)
            else:
                shown = self._shown[name]
            box.GetRepresentation().SetState(int(shown))
        self.plotter.render()

    # ---------- building the scene ----------
    def _add_toolpaths(self) -> None:
        gcode = self.report.gcode
        # G-code Z is the top of the bead. Draw its middle, as massprops.py does.
        layer_height = config_number(gcode.config, "layer_height") or 0.0
        drop = np.array([0.0, 0.0, layer_height / 2])
        start, end = gcode.part.start - drop, gcode.part.end - drop
        behind = cut_segments(start, end, self.com, self._front * [1, 1, 0])

        for index, (name, color) in feature_colors(gcode.part).items():
            mask = gcode.part.feature == index
            self._whole_paths[name] = self._add_lines(start[mask], end[mask], color)
            kept = mask[behind[2]]
            self._cut_paths[name] = self._add_lines(behind[0][kept], behind[1][kept], color)
            self._colors[name] = color

    def _add_lines(self, start: np.ndarray, end: np.ndarray, color: str) -> pv.Actor | None:
        if len(start) == 0:
            return None
        return self.plotter.add_mesh(
            line_mesh(start, end), color=color, line_width=1.5, reset_camera=False, render=False
        )

    def _add_stl(self) -> None:
        mesh = self.report.alignment.mesh
        stl = self.plotter.add_mesh(
            pv.make_tri_mesh(np.array(mesh.vertices), np.array(mesh.faces)),
            color=_STL_COLOR,
            opacity=0.15,
            reset_camera=False,
            render=False,
        )
        self._actors[_STL] = [stl]
        self._colors[_STL] = _STL_COLOR

    def _add_overlay(self) -> None:
        """Add the dots, arrow and inertia in a second layer, on top of the plastic."""
        window = self.plotter.render_window
        self._overlay = vtkRenderer()
        layer = window.GetNumberOfLayers()
        window.SetNumberOfLayers(layer + 1)
        self._overlay.SetLayer(layer)
        self._overlay.SetInteractive(False)  # the mouse works on the main layer
        window.AddRenderer(self._overlay)
        # Copy the camera for each picture. With a copy, each layer can choose its own
        # nearest and furthest distance, so neither cuts off the other.
        self._overlay.AddObserver("StartEvent", self._copy_camera)

        ellipsoid = pv.Sphere(theta_resolution=24, phi_resolution=13)
        ellipsoid.points = ellipsoid.points / 0.5 * inertia_radii(self.report.part)
        axes = self.report.part.principal_axes
        ellipsoid.points = ellipsoid.points @ axes.T + self.com
        self._ellipsoid = ellipsoid
        arms = (axes * inertia_radii(self.report.part)).T  # one per row
        self._actors[_INERTIA] = [
            self._add_on_top(ellipsoid, _INERTIA_COLOR, style="wireframe", opacity=0.12),
            self._add_on_top(line_mesh(self.com - arms, self.com + arms), _INERTIA_COLOR),
        ]
        self._colors[_INERTIA] = _INERTIA_COLOR

        offset = self.cob - self.com
        if np.linalg.norm(offset) > 1e-6:
            arrow = pv.Arrow(
                start=self.com,
                direction=offset,
                scale="auto",
                shaft_radius=0.02,
                tip_radius=0.06,
            )
            self._actors[_ARROW] = [self._add_on_top(arrow, "black")]
            self._colors[_ARROW] = "black"
        for name, point, color in ((_COM, self.com, _COM_COLOR), (_COB, self.cob, _COB_COLOR)):
            dot = self._add_on_top(
                pv.PolyData(point.reshape(1, 3)),
                color,
                style="points",
                point_size=13,
                render_points_as_spheres=True,
            )
            self._actors[name] = [dot]
            self._colors[name] = color

    def _add_on_top(self, mesh: pv.PolyData, color: str, **look) -> pv.Actor:
        actor = pv.Actor(mapper=pv.DataSetMapper(mesh))
        actor.prop.color = color
        actor.prop.lighting = False
        for name, value in look.items():
            setattr(actor.prop, name, value)
        self._overlay.AddActor(actor)
        return actor

    def _copy_camera(self, *_) -> None:
        self._overlay.GetActiveCamera().DeepCopy(self.plotter.camera)
        self._overlay.ResetCameraClippingRange()

    def _move_split_labels(self, *_) -> None:
        """Keep the infill labels and height on the right of the part, whichever way it is turned."""
        camera = self.plotter.camera
        right = np.cross(np.subtract(camera.focal_point, camera.position), camera.up)
        corner = self._split_corners[np.argmax(self._split_corners @ right)]
        for anchor in self._split_anchors:
            if not np.allclose(anchor.points[0, :2], corner[:2]):
                points = np.array(anchor.points)
                points[:, :2] = corner[:2]  # keep the height
                anchor.points = points

    def _add_labels(self) -> None:
        """Write COM and COB next to their dots."""
        # They go to opposite sides, so they stay readable if the dots overlap
        higher = self.cob[2] >= self.com[2]
        for name, point, above in ((_COM, self.com, not higher), (_COB, self.cob, higher)):
            label = self.plotter.add_point_labels(
                point.reshape(1, 3),
                [f"  {name}  "],
                text_color=self._colors[name],
                font_size=18,
                shape=None,
                show_points=False,
                always_visible=True,
                reset_camera=False,
                render=False,
                justification_horizontal="left",
                justification_vertical="bottom" if above else "top",
            )
            self._actors[name].append(label)

    def _add_split(self) -> None:
        """Show the suggested place to change the infill, if the part was balanced."""
        plan = self.report.balance
        if plan is None:
            return
        low, high = self.report.alignment.mesh.bounds
        axis, zones = plan.axis, plan.zones
        others = [i for i in range(3) if i != axis]

        # A rectangle that sticks out a little on all sides of the part
        margin = 0.15 * (high - low)[others].min()
        corners = np.empty((4, 3))
        corners[:, axis] = low[axis] + zones.cut
        corners[:, others[0]] = np.array([low, high, high, low])[:, others[0]]
        corners[:, others[0]] += margin * np.array([-1, 1, 1, -1])
        corners[:, others[1]] = np.array([low, low, high, high])[:, others[1]]
        corners[:, others[1]] += margin * np.array([-1, -1, 1, 1])
        sheet = self.plotter.add_mesh(
            pv.PolyData(corners, faces=[4, 0, 1, 2, 3]),
            color=_SPLIT_COLOR,
            opacity=0.3,
            lighting=False,
            reset_camera=False,
            render=False,
        )
        edge = line_mesh(corners, np.roll(corners, -1, axis=0))
        self._actors[_SPLIT] = [sheet, self._add_on_top(edge, _SPLIT_COLOR, line_width=2)]
        self._colors[_SPLIT] = _SPLIT_COLOR

        if axis == 2:  # next to the sheet; _move_split_labels keeps them on the right
            self._split_corners = corners
            self.plotter.renderer.AddObserver("StartEvent", self._move_split_labels)
            down = np.array([0, 0, zones.cut])
            labels = [
                (f"{zones.high:.0%} infill above", corners[0], "left", "bottom"),
                (f"{zones.low:.0%} infill below", corners[0], "left", "top"),
                (f"{zones.cut:g} mm from the bottom", corners[0] - down / 2, "left", "center"),
            ]
            # A dimension line from the bottom of the part up to the sheet
            line = line_mesh(corners[:1] - down, corners[:1])
            self._split_anchors.append(line)
            self._actors[_SPLIT].append(self._add_on_top(line, _SPLIT_COLOR, line_width=2))
            ends = pv.PolyData(np.array([corners[0] - down, corners[0]]))
            self._split_anchors.append(ends)
            dots = self._add_on_top(ends, _SPLIT_COLOR, style="points", point_size=7)
            self._actors[_SPLIT].append(dots)
        else:  # over one side and under the other, so that they never overlap
            top = corners[corners[:, 2] == corners[:, 2].max()].mean(axis=0)
            under = corners[corners[:, 2] == corners[:, 2].min()].mean(axis=0)
            step = np.eye(3)[axis] / 2
            labels = [
                (f"{zones.high:.0%} infill", top + step * (high - top), "center", "bottom"),
                (
                    f"{zones.low:.0%} infill, first {zones.cut:g} mm",
                    under + step * (low - under),
                    "center",
                    "top",
                ),
            ]
        for text, point, across, up in labels:
            anchor = pv.PolyData(point.reshape(1, 3))
            anchor["text"] = [f"  {text}  "]
            self._split_anchors.append(anchor)
            label = self.plotter.add_point_labels(
                anchor,
                "text",
                text_color=_SPLIT_COLOR,
                font_size=16,
                shape=None,
                show_points=False,
                always_visible=True,
                reset_camera=False,
                render=False,
                justification_horizontal=across,
                justification_vertical=up,
            )
            self._actors[_SPLIT].append(label)

    def _add_results(self) -> None:
        b = self.report.buoyancy
        gap = float(np.linalg.norm(b.offset))
        self.plotter.add_text(
            f"Mass {self.report.part.mass:.2f} g, net buoyancy {b.net:+.2f} g: "
            f"{self.report.verdict}\nCOM to COB {gap:.2f} mm",
            position="upper_left",
            font_size=10,
            color="black",
        )

        self._actors[_TENSOR] = [
            self.plotter.add_text(
                tensor_text(self.report.part),
                position="upper_right",
                font="courier",
                font_size=9,
                color="black",
            )
        ]

    def _add_list(self, names: list[str]) -> None:
        """List the items in their colors, from the top down."""
        self._rows = {
            name: _LIST_BOTTOM + _ROW_HEIGHT * row for row, name in enumerate(reversed(names))
        }
        for name, bottom in self._rows.items():
            text = self.plotter.add_text(
                f" {name} ",
                position=(_LIST_LEFT + _BOX_SIZE + 4, bottom),
                font_size=10,
                color=self._colors.get(name, "black"),
            )
            text.prop.bold = True
            text.prop.background_color = "white"
            text.prop.background_opacity = 0.85

    def _add_checkboxes(self) -> None:
        for name, bottom in self._rows.items():
            if name == _ALL_PATHS:
                action = self.show_toolpaths
            else:
                action = partial(self.set_shown, name)
            self._boxes[name] = self.plotter.add_checkbox_button_widget(
                action,
                value=True,
                position=(_LIST_LEFT, bottom),
                size=_BOX_SIZE,
                border_size=3,
                color_on=self._colors.get(name, "black"),
                color_off="white",
            )

    # ---------- camera ----------
    def _bounds(self) -> tuple[np.ndarray, np.ndarray]:
        points = np.vstack([self.report.alignment.mesh.bounds, self._ellipsoid.points])
        return points.min(axis=0), points.max(axis=0)

    def _look_at(self, focus: np.ndarray, direction: np.ndarray, distance: float) -> None:
        camera = self.plotter.camera
        camera.view_angle = _VIEW_ANGLE
        camera.focal_point = focus
        camera.position = focus + distance * np.asarray(direction) / np.linalg.norm(direction)
        camera.up = (0, 0, 1)
        self.plotter.renderer.ResetCameraClippingRange()
        self.plotter.render()


def feature_colors(segments: Segments) -> dict[int, tuple[str, str]]:
    """Feature number -> (name, color), for the features that are in `segments`."""
    colors, others = {}, 0
    for index in np.unique(segments.feature):
        name = segments.feature_names[index] or "Unnamed"
        color = _FEATURE_COLORS.get(name.lower())
        if color is None:
            color = _OTHER_COLORS[others % len(_OTHER_COLORS)]
            others += 1
        colors[int(index)] = (name, color)
    return colors


def line_mesh(start: np.ndarray, end: np.ndarray) -> pv.PolyData:
    """One mesh with a separate line from each start to each end."""
    count = len(start)
    points = np.empty((2 * count, 3))
    points[0::2], points[1::2] = start, end
    first = np.arange(0, 2 * count, 2)
    lines = np.column_stack([np.full(count, 2), first, first + 1])  # 2 points per line
    return pv.PolyData(points, lines=lines.ravel())


def cut_segments(
    start: np.ndarray, end: np.ndarray, point: np.ndarray, normal: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove everything in front of a plane, the side that `normal` points to.

    A segment that crosses the plane is cut off there. Returns the starts and ends
    of what is left, and which of the original segments they came from.
    """
    a, b = (start - point) @ normal, (end - point) @ normal
    index = np.flatnonzero((a < 0) | (b < 0))
    a, b = a[index], b[index]
    start, end = start[index].copy(), end[index].copy()
    crosses = (a > 0) | (b > 0)
    t = np.divide(a, a - b, out=np.zeros_like(a), where=crosses)[:, None]
    middle = start + t * (end - start)
    start[a > 0] = middle[a > 0]
    end[b > 0] = middle[b > 0]
    return start, end, index


def inertia_radii(part: MassProperties) -> np.ndarray:
    """Radii in mm of the solid ellipsoid with the same mass and principal moments.

    A solid ellipsoid with radii a, b, c has the moment m (b^2 + c^2) / 5 about its
    a axis, and so on. This solves those three equations for a, b and c.
    """
    moments = part.principal_moments
    squares = 2.5 * (moments.sum() - 2 * moments) / part.mass
    return np.sqrt(np.maximum(squares, 0))  # rounding can give a tiny negative number


def tensor_text(part: MassProperties) -> str:
    """The inertia tensor and principal moments as lines of equal length."""
    rows = [
        f"{axis} " + "".join(f"{round(value) + 0:>11,}" for value in row)
        for axis, row in zip("XYZ", part.inertia)
    ]
    moments = "".join(f"{round(value):>11,}" for value in part.principal_moments)
    lines = [
        "Inertia about COM, g*mm^2",
        "  " + "".join(f"{axis:>11}" for axis in "XYZ"),
        *rows,
        "Principal moments",
        "  " + moments,
    ]
    width = max(map(len, lines))
    return "\n".join(line.ljust(width) for line in lines)


def _front_direction(size: np.ndarray) -> np.ndarray:
    """Where the camera starts: a little above the part, looking at a long side."""
    if np.argmax(size) == 1:  # longest along Y
        return np.array([1.0, -0.35, 0.3])
    return np.array([0.35, -1.0, 0.3])
