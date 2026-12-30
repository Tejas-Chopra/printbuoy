import math
from itertools import pairwise

import numpy as np
import pytest

from printbuoy.gcode import Segments, parse_gcode
from printbuoy.massprops import gcode_mass_properties, mass_properties, segment_masses


def rods(*ends):
    """Build segments from (start, end) pairs, each with 1 mm of filament."""
    pts = np.array(ends, dtype=float)
    n = len(pts)
    zeros = np.zeros(n, dtype=int)
    return Segments(pts[:, 0], pts[:, 1], np.ones(n), zeros, zeros, zeros, ["Outer wall"])


def parse(text):
    return parse_gcode(text.strip().splitlines())


def test_mass_from_filament():
    # 1000 mm of 2 mm filament = 1000 * pi mm^3 = pi cm^3; at 1.5 g/cm^3 = 1.5 pi g
    s = rods([(0, 0, 0), (10, 0, 0)])
    s.filament[:] = 1000
    assert segment_masses(s, density=1.5, diameter=2)[0] == pytest.approx(1.5 * math.pi)


def test_single_rod():
    # 12 g, 10 mm long, along X: I = m L^2 / 12 = 100 across the rod, 0 along it
    p = mass_properties(rods([(5, 7, 3), (15, 7, 3)]), [12])
    assert p.mass == pytest.approx(12)
    np.testing.assert_allclose(p.com, [10, 7, 3])
    np.testing.assert_allclose(p.inertia, np.diag([0, 100, 100]), atol=1e-9)


def test_diagonal_rod_principal_axis_points_along_it():
    # Length 5 in the XY plane, so the principal moments are 0, 25, 25
    p = mass_properties(rods([(0, 0, 0), (3, 4, 0)]), [12])
    np.testing.assert_allclose(p.principal_moments, [0, 25, 25], atol=1e-9)
    assert abs(p.principal_axes[:, 0] @ [0.6, 0.8, 0]) == pytest.approx(1)
    # Ixy = -(m/12) * dx * dy = -12: checks the sign of the off-diagonal terms
    assert p.inertia[0, 1] == pytest.approx(-12)


def test_two_unequal_rods():
    # 1 g at x=0 and 3 g at x=8, both 6 mm long along Z. COM at x = 24/4 = 6.
    # Izz = 1*6^2 + 3*2^2 = 48; Ixx = 4*6^2/12 = 12; Iyy = 48 + 12 = 60
    p = mass_properties(rods([(0, 0, 0), (0, 0, 6)], [(8, 0, 0), (8, 0, 6)]), [1, 3])
    np.testing.assert_allclose(p.com, [6, 0, 3])
    np.testing.assert_allclose(p.inertia, np.diag([12, 60, 48]), atol=1e-9)


def test_square_frame():
    # Four rods of mass m, side L: Ixx = Iyy = 2/3 m L^2, Izz = 4/3 m L^2
    m, L = 3.0, 10.0
    c = [(0, 0, 0), (L, 0, 0), (L, L, 0), (0, L, 0)]
    p = mass_properties(rods(*[(c[i], c[(i + 1) % 4]) for i in range(4)]), [m] * 4)
    np.testing.assert_allclose(p.com, [L / 2, L / 2, 0])
    np.testing.assert_allclose(
        p.inertia, np.diag([2 / 3, 2 / 3, 4 / 3]) * m * L**2, atol=1e-9
    )


def test_ring_from_arc():
    # Thin ring: Izz = M R^2, Ixx = Iyy = M R^2 / 2
    g = parse("""
        M83
        G1 X30 Y20
        G2 X30 Y20 I-10 J0 E5
    """)
    p = gcode_mass_properties(g, density=1.27, diameter=1.75)
    np.testing.assert_allclose(p.com, [20, 20, 0], atol=1e-9)
    expected = np.diag([0.5, 0.5, 1]) * p.mass * 10**2
    np.testing.assert_allclose(p.inertia, expected, rtol=2e-3, atol=1e-6)


def test_splitting_a_rod_changes_nothing():
    a, b = np.array([1.0, 2, 3]), np.array([9.0, -4, 5])
    cuts = [a + (b - a) * t for t in (0, 0.2, 0.7, 1)]
    whole = mass_properties(rods((a, b)), [10])
    split = mass_properties(rods(*pairwise(cuts)), [2, 5, 3])
    np.testing.assert_allclose(split.com, whole.com)
    np.testing.assert_allclose(split.inertia, whole.inertia, atol=1e-9)


def test_moving_and_rotating_the_part():
    rng = np.random.default_rng(0)
    pts, masses = rng.uniform(-50, 50, (20, 2, 3)), rng.uniform(1, 5, 20)
    c, s = math.cos(0.7), math.sin(0.7)
    rot = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    shift = np.array([100, -30, 12])
    p = mass_properties(rods(*pts), masses)
    q = mass_properties(rods(*(pts @ rot.T + shift)), masses)
    np.testing.assert_allclose(q.com, rot @ p.com + shift)
    np.testing.assert_allclose(q.inertia, rot @ p.inertia @ rot.T, atol=1e-6)
    np.testing.assert_allclose(q.principal_moments, p.principal_moments)
    # The axes must be right-handed and rebuild the inertia tensor
    axes = q.principal_axes
    assert np.linalg.det(axes) == pytest.approx(1)
    np.testing.assert_allclose(
        axes @ np.diag(q.principal_moments) @ axes.T, q.inertia, atol=1e-6
    )


SETTINGS = """
    ; CONFIG_BLOCK_START
    ; filament_density = 1.0,2.0
    ; filament_diameter = 1.75,1.75
    ; layer_height = 0.2
    ; CONFIG_BLOCK_END
    M83
    G1 X0 Y0 Z0.2
"""


def test_brim_is_left_out_and_com_is_half_a_layer_down():
    g = parse(SETTINGS + """
        ; FEATURE: Brim
        G1 X100 E50
        ; FEATURE: Outer wall
        G1 X110 E1
    """)
    p = gcode_mass_properties(g)
    assert p.mass == pytest.approx(math.pi * 0.875**2 / 1000)
    np.testing.assert_allclose(p.com, [105, 0, 0.1])


def test_each_tool_uses_its_own_density():
    # Same filament length in both rods, but the second is twice as dense:
    # COM = (1*5 + 2*15) / 3
    g = parse(SETTINGS + """
        T0
        G1 X10 E1
        T1
        G1 X20 E1
    """)
    assert gcode_mass_properties(g).com[0] == pytest.approx(35 / 3)
    assert gcode_mass_properties(g, density=1.3).com[0] == pytest.approx(10)


def test_clear_errors():
    with pytest.raises(ValueError, match="No extruded material"):
        gcode_mass_properties(parse(""))
    with pytest.raises(ValueError, match="filament_density"):
        gcode_mass_properties(parse("M83\nG1 X10 E1"))
    with pytest.raises(ValueError, match="positive"):
        segment_masses(rods([(0, 0, 0), (1, 0, 0)]), density=0)
    with pytest.raises(ValueError, match="one mass per segment"):
        mass_properties(rods([(0, 0, 0), (1, 0, 0)]), [1, 2])