import math

import numpy as np
import pytest
import trimesh
from trimesh.creation import box, cylinder

from printbuoy.align import align_mesh, print_outline
from printbuoy.gcode import parse_gcode
from printbuoy.massprops import gcode_mass_properties
from printbuoy.mesh import mesh_properties

# Any warning a test does not ask for is a failure
pytestmark = pytest.mark.filterwarnings("error")

WIDTH, LAYER = 0.4, 0.2
SETTINGS = """
; CONFIG_BLOCK_START
; outer_wall_line_width = 0.4
; initial_layer_print_height = 0.2
; layer_height = 0.2
; filament_density = 1.25
; filament_diameter = 1.75
; CONFIG_BLOCK_END
M83
"""


def tower(bottom=(30, 20), top=(12, 8), height=40):
    """Solid that tapers from a big rectangle at Z = 0 to a small one at the top.

    Both rectangles have a corner on the Z axis, so the part leans to one side and
    every way of turning it looks different.
    """
    mesh = box((1, 1, 1))
    mesh.apply_translation((0.5, 0.5, 0.5))
    corners = mesh.vertices.copy()
    size = np.where(corners[:, 2:] > 0.5, top, bottom)
    mesh.vertices = np.hstack([corners[:, :2] * size, corners[:, 2:] * height])
    return mesh


def print_tower(bottom=(30, 20), top=(12, 8), height=40, at=(100, 50), settings=SETTINGS):
    """G-code that prints the outer wall of tower(), with its corner at `at`."""
    lines = settings.strip().splitlines()
    for i in range(round(height / LAYER)):
        # Slicers cut the part through the middle of each layer
        t = (i + 0.5) * LAYER / height
        x0, y0 = np.array(at) + WIDTH / 2
        x1, y1 = np.array(at) + np.array(bottom) * (1 - t) + np.array(top) * t - WIDTH / 2
        lines += ["; CHANGE_LAYER", "; FEATURE: Outer wall", f"G1 X{x0} Y{y0} Z{(i + 1) * LAYER}"]
        lines += [f"G1 X{x} Y{y} E1" for x, y in [(x1, y0), (x1, y1), (x0, y1), (x0, y0)]]
    return parse_gcode(lines)


def turned(mesh, degrees, axis):
    mesh.apply_transform(trimesh.transformations.rotation_matrix(math.radians(degrees), axis))
    return mesh


def test_print_outline_includes_the_bead():
    # 30 x 20 x 40 block printed with its corner at (100, 50) on the bed
    outline = print_outline(print_tower(top=(30, 20)))
    np.testing.assert_allclose(outline.bounds, [[100, 50, 0], [130, 70, 40]])
    np.testing.assert_allclose(outline.size, [30, 20, 40])
    np.testing.assert_allclose(outline.heights[:2], [0.1, 0.3])


def test_shifted_stl_lines_up():
    mesh = tower()
    mesh.apply_translation((-7, 300, -4))
    a = align_mesh(mesh, print_tower())
    np.testing.assert_allclose(a.offset, [107, -250, 4], atol=0.05)
    np.testing.assert_allclose(a.mesh.bounds, [[100, 50, 0], [130, 70, 40]], atol=0.05)
    np.testing.assert_allclose(a.size_difference, 0, atol=0.1)
    assert a.misfit < 0.05
    assert a.best_turn == (0, 0, 0)
    np.testing.assert_allclose(mesh.bounds[0], [-7, 300, -4])  # original not moved


def test_com_and_cob_agree_for_an_evenly_filled_block():
    # Every layer is the same, so both centres are the middle of the block
    g = print_tower(top=(30, 20))
    cob = mesh_properties(align_mesh(tower(top=(30, 20)), g).mesh).cob
    np.testing.assert_allclose(cob, [115, 60, 20], atol=1e-6)
    np.testing.assert_allclose(gcode_mass_properties(g).com, cob, atol=1e-6)


def test_part_on_its_side_gives_a_warning():
    mesh = turned(tower(), 90, (1, 0, 0))
    with pytest.warns(UserWarning, match=r"30.0 x 40.0 x 20.0 mm but the print is 30.0 x 20.0"):
        a = align_mesh(mesh, print_tower())
    assert a.best_turn == (270, 0, 0)


@pytest.mark.parametrize(
    "axis, turn",
    [((1, 0, 0), (180, 0, 0)), ((0, 1, 0), (0, 180, 0)), ((0, 0, 1), (0, 0, 180))],
)
def test_half_turn_gives_a_warning_though_the_size_matches(axis, turn):
    mesh, g = turned(tower(), 180, axis), print_tower()
    with pytest.warns(UserWarning, match="same size as the print, but its outline"):
        a = align_mesh(mesh, g)
    np.testing.assert_allclose(a.size_difference, 0, atol=0.1)
    assert a.best_turn == turn

    # Doing what the warning says fixes the COB, with no further warning
    fixed = align_mesh(mesh, g, turn=turn)
    right = align_mesh(tower(), g)
    assert fixed.best_turn == turn
    np.testing.assert_allclose(
        mesh_properties(fixed.mesh).cob, mesh_properties(right.mesh).cob, atol=1e-6
    )


def test_wrong_turn_still_suggests_the_right_one():
    # The suggestion replaces the turn that was passed; it is not added to it
    mesh = turned(tower(), 180, (1, 0, 0))
    with pytest.warns(UserWarning, match=r"turn=\(180, 0, 0\)"):
        align_mesh(mesh, print_tower(), turn=(0, 90, 0))


def test_small_difference_between_the_ends_is_still_noticed():
    # Straight for most of its length, and only the last 5 of 100 mm taper. This is
    # like a torpedo with a rounded nose: upside down, most layers still match.
    profile = [(0, 0), (12, 0), (12, 95), (8, 100), (0, 100)]
    mesh = trimesh.creation.revolve(profile, sections=64)
    lines = SETTINGS.strip().splitlines()
    for i in range(500):
        z = (i + 0.5) * LAYER
        r = min(12, 12 - (z - 95) * 0.8) - WIDTH / 2
        lines += ["; CHANGE_LAYER", f"G1 X{r} Y0 Z{(i + 1) * LAYER}", f"G2 X{r} Y0 I{-r} J0 E1"]
    g = parse_gcode(lines)

    assert align_mesh(mesh, g).misfit < 0.05
    with pytest.warns(UserWarning, match=r"turn=\(180, 0, 0\)"):
        align_mesh(turned(mesh, 180, (1, 0, 0)), g)


def test_no_warning_if_turning_makes_no_difference():
    # A plain cylinder looks the same either way up, and so does its COB
    lines = SETTINGS.strip().splitlines()
    for i in range(100):
        lines += ["; CHANGE_LAYER", f"G1 X9.8 Y0 Z{(i + 1) * LAYER}", "G2 X9.8 Y0 I-9.8 J0 E1"]
    a = align_mesh(turned(cylinder(10, 20, sections=360), 180, (1, 0, 0)), parse_gcode(lines))
    np.testing.assert_allclose(mesh_properties(a.mesh).cob, [0, 0, 10], atol=0.01)


def test_wrong_part_gives_a_warning():
    with pytest.warns(UserWarning, match="No quarter or half turn makes it fit"):
        align_mesh(tower(height=55), print_tower())  # different size
    with pytest.warns(UserWarning, match="No quarter or half turn makes it fit"):
        align_mesh(tower(top=(30, 20)), print_tower())  # same size, different shape


def test_brim_does_not_move_the_part():
    g = print_tower()
    brim = """
        ; FEATURE: Brim
        G1 X0 Y0 Z0.2
        G1 X90 E5
    """
    settings = SETTINGS + "; CHANGE_LAYER" + brim
    with_brim = print_tower(settings=settings)
    assert len(with_brim.excluded) == 1
    np.testing.assert_allclose(print_outline(with_brim).bounds, print_outline(g).bounds)


def test_line_width_as_a_percentage_of_the_nozzle():
    settings = SETTINGS.replace("width = 0.4", "width = 80%\n; nozzle_diameter = 0.5")
    outline = print_outline(print_tower(top=(30, 20), settings=settings))
    np.testing.assert_allclose(outline.size, [30, 20, 40])


def test_file_without_layer_markers():
    lines = "M83\nG1 X0 Y0 Z1\nG1 X10 Y5 E1\nG1 X0 Y0 Z2\nG1 X10 Y5 E1"
    outline = print_outline(parse_gcode(lines.splitlines()))
    np.testing.assert_allclose(outline.bounds, [[0, 0, 1], [10, 5, 2]])
    assert len(outline.heights) == 2


def test_empty_gcode():
    with pytest.raises(ValueError, match="nothing to align to"):
        align_mesh(tower(), parse_gcode([]))