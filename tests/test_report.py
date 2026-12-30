import json
import math
from dataclasses import replace

import numpy as np
import pytest
from trimesh.creation import box

from printbuoy.cli import main
from printbuoy.report import build_report

# With this diameter, 1 mm of filament at 1 g/cm^3 weighs exactly 1 g
DIAMETER = math.sqrt(4000 / math.pi)

SETTINGS = f"""\
; CONFIG_BLOCK_START
; filament_density = 1.0
; filament_diameter = {DIAMETER}
; outer_wall_line_width = 0.4
; initial_layer_print_height = 1
; layer_height = 1
; sparse_infill_density = 20%
; CONFIG_BLOCK_END
M83
"""


def write_print(folder, wall=60.0, infill=30.0, height=50, name="block.gcode"):
    """A 40 x 40 mm block at (100, 100) on the bed, printed in 1 mm layers.

    The walls are spread evenly, and all the infill is in the bottom half, so the
    block is bottom-heavy.
    """
    lo, hi = 100.2, 139.8  # the nozzle runs half a line inside the surface
    lines = [SETTINGS]
    for z in range(1, height + 1):
        e = wall / height / 4
        lines += ["; CHANGE_LAYER", "; FEATURE: Outer wall", f"G1 X{lo} Y{lo} Z{z}"]
        lines += [f"G1 X{x} Y{y} E{e}" for x, y in [(hi, lo), (hi, hi), (lo, hi), (lo, lo)]]
        if infill and z <= height / 2:
            e = infill / (height / 2)
            lines += ["; FEATURE: Sparse infill", f"G1 X{lo} Y120", f"G1 X{hi} Y120 E{e}"]
    path = folder / name
    path.write_text("\n".join(lines))
    return path


def write_stl(folder, size=(40, 40, 50)):
    path = folder / "block.stl"
    box(size).export(path)
    return path


@pytest.fixture
def files(tmp_path):
    """A 90 g print of an 80 cm^3 block: 60 g of walls and 30 g of infill."""
    return write_print(tmp_path), write_stl(tmp_path)


def test_numbers_for_a_simple_block(files):
    r = build_report(*files, water=1)
    assert r.warnings == ()
    assert r.part.mass == pytest.approx(90)
    assert r.shape.volume == pytest.approx(80)
    assert r.buoyancy.net == pytest.approx(-10)
    assert r.verdict == "sinks"
    # Walls are centred at Z = 25 and infill at Z = 12.5, so COM Z = 1875 / 90
    np.testing.assert_allclose(r.part.com, [120, 120, 1875 / 90], atol=1e-6)
    np.testing.assert_allclose(r.shape.cob, [120, 120, 25], atol=1e-6)
    assert r.up_side == "+Z"
    assert r.tilt == pytest.approx(0, abs=0.01)
    assert r.density == pytest.approx(1)
    # Neutral needs 20 g of infill instead of 30 g
    assert r.neutral_infill == pytest.approx(0.2 * 20 / 30)


def test_measured_mass_scales_the_plastic(files):
    sliced = build_report(*files, water=1)
    r = build_report(*files, water=1, measured_mass=85.5)  # 5% lighter
    assert r.part.mass == pytest.approx(85.5)
    assert r.sliced_mass == pytest.approx(90)
    assert r.density == pytest.approx(0.95)
    assert r.buoyancy.net == pytest.approx(-5.5)
    np.testing.assert_allclose(r.part.com, sliced.part.com)
    np.testing.assert_allclose(r.part.inertia, 0.95 * sliced.part.inertia)
    np.testing.assert_allclose(r.part.principal_moments, 0.95 * sliced.part.principal_moments)
    # 57 g of walls and 28.5 g of infill at 20%; neutral needs 23 g of infill
    assert r.split.mass_at(0.2) == pytest.approx(85.5)
    assert r.neutral_infill == pytest.approx(0.2 * 23 / 28.5)


def test_measured_mass_and_its_density_agree(files):
    # The report tells people to use this density on their next slice
    weighed = build_report(*files, measured_mass=86)
    r = build_report(*files, density=weighed.density)
    assert r.part.mass == pytest.approx(86)
    assert r.neutral_infill == pytest.approx(weighed.neutral_infill)
    assert f"--density {weighed.density:.4f}" in weighed.to_text()
    assert "--density" not in r.to_text()


@pytest.mark.parametrize(
    "mass, measured, verdict",
    [
        (77, False, "floats"),
        (79, False, "too close to call"),
        (81, False, "too close to call"),
        (83, False, "sinks"),
        # A weighed print has a smaller margin
        (79, True, "floats"),
        (79.5, True, "too close to call"),
        (81, True, "sinks"),
    ],
)
def test_verdict(tmp_path, mass, measured, verdict):
    # The block displaces 80 g
    gcode = write_print(tmp_path, wall=mass - 30)
    r = build_report(
        gcode, write_stl(tmp_path), water=1, measured_mass=mass if measured else None
    )
    assert r.verdict == verdict
    assert verdict.upper() in r.to_text()
    assert ("weigh the print" in r.to_text()) == (verdict == "too close to call" and not measured)


@pytest.mark.parametrize(
    "offset, side, tilt, words",
    [
        ((0, 0, 2), "+Z", 0, "the top of the print"),
        ((0, 0, -2), "-Z", 0, "the bottom of the print"),
        ((0, -2, 0), "-Y", 0, "the -Y side of the print"),
        ((1, 0, math.sqrt(3)), "+Z", 30, "the top of the print, tilted about 30 degrees"),
        ((0, 0, 0.05), None, 0, "no clear side"),
        ((0, 0, 0), None, 0, "no clear side"),
    ],
)
def test_side_that_points_up(files, offset, side, tilt, words):
    r = build_report(*files)
    r = replace(r, buoyancy=replace(r.buoyancy, offset=np.array(offset, dtype=float)))
    assert r.up_side == side
    assert r.tilt == pytest.approx(tilt, abs=1e-6)
    assert words in r.to_text()


def test_no_infill_still_gives_everything_else(tmp_path):
    r = build_report(write_print(tmp_path, infill=0), write_stl(tmp_path), measured_mass=59)
    assert r.part.mass == pytest.approx(59)
    assert r.split is None and r.neutral_infill is None
    assert "no sparse infill" in r.to_text()
    assert r.to_dict()["neutral_infill_percent"] is None


def test_neutral_is_out_of_reach(tmp_path):
    r = build_report(write_print(tmp_path, wall=100), write_stl(tmp_path))
    assert r.neutral_infill is None
    assert "cannot be as light" in r.to_text()
    assert r.split.infill == pytest.approx(0.2)


def test_warnings_end_up_in_the_report(tmp_path):
    gcode = write_print(tmp_path)
    r = build_report(gcode, write_stl(tmp_path, size=(40, 40, 60)), measured_mass=45)
    assert len(r.warnings) == 2
    assert r.to_text().startswith("WARNING: The STL is 40.0 x 40.0 x 60.0 mm")
    assert "-50% from the sliced mass" in r.warnings[1]
    assert r.to_dict()["warnings"] == list(r.warnings)


def test_measured_mass_must_be_positive(files):
    for bad in (0, -5, math.nan, math.inf):
        with pytest.raises(ValueError, match="measured mass"):
            build_report(*files, measured_mass=bad)


def test_command_prints_and_saves(files, tmp_path, capsys):
    out = tmp_path / "result.json"
    assert main([str(files[0]), str(files[1]), "--water", "1", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "90.00 g" in text and "-10.00 g" in text and "SINKS" in text
    assert text.isascii()  # safe in any Windows terminal
    saved = json.loads(out.read_text())
    assert saved["net_buoyancy_g"] == pytest.approx(-10)
    assert saved["neutral_infill_percent"] == pytest.approx(100 * 0.2 * 20 / 30)
    assert saved["verdict"] == "sinks"
    assert np.shape(saved["inertia_g_mm2"]) == (3, 3)


def test_command_uses_the_slicer_settings_unless_told_otherwise(files, tmp_path):
    def run(*options):
        out = tmp_path / "result.json"
        assert main([*map(str, files), "--json", str(out), *options]) == 0
        return json.loads(out.read_text())

    assert run()["mass_g"] == pytest.approx(90)
    assert run("--density", "1.1")["mass_g"] == pytest.approx(99)
    assert run("--diameter", str(DIAMETER / 2))["mass_g"] == pytest.approx(22.5)
    assert run("--measured-mass", "88")["mass_g"] == pytest.approx(88)
    assert run("--infill", "40")["infill_percent"] == pytest.approx(40)
    assert run("--turn", "0", "-90", "0")["warnings"]  # now it lies on its side


def test_command_explains_problems(files, tmp_path, capsys):
    assert main([str(files[0]), str(tmp_path / "missing.stl")]) == 1
    assert "error: No STL file" in capsys.readouterr().err
    assert main([str(tmp_path / "missing.gcode"), str(files[1])]) == 1
    assert "missing.gcode" in capsys.readouterr().err
    for bad in ("0", "-1", "abc", "nan"):
        with pytest.raises(SystemExit):
            main([*map(str, files), "--measured-mass", bad])
        assert "is not a positive number" in capsys.readouterr().err