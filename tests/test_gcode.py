import math
import zipfile

import numpy as np
import pytest

from printbuoy.gcode import config_number, load_gcode, parse_gcode


def parse(text, **kwargs):
    return parse_gcode(text.strip().splitlines(), **kwargs)


def test_straight_line_relative_extrusion():
    g = parse("""
        M83
        G1 X0 Y0 Z0.2 F3000
        G1 X100 E5
    """)
    assert len(g.part) == 1
    np.testing.assert_allclose(g.part.start[0], [0, 0, 0.2])
    np.testing.assert_allclose(g.part.end[0], [100, 0, 0.2])
    assert g.part.filament[0] == pytest.approx(5)


def test_absolute_extrusion_and_g92_reset():
    g = parse("""
        M82
        G1 X10 E2
        G1 X20 E5
        G92 E0
        G1 X30 E1
    """)
    np.testing.assert_allclose(g.part.filament, [2, 3, 1])


def test_retract_travel_unretract_deposit_nothing():
    g = parse("""
        M83
        G1 X10 E1
        G1 E-0.8
        G0 X50
        G1 E0.8
        G1 X60 E1
    """)
    assert len(g.part) == 2
    assert g.part.filament.sum() == pytest.approx(2)
    np.testing.assert_allclose(g.part.start[1], [50, 0, 0])


def test_ccw_semicircle_arc():
    g = parse("""
        M83
        G1 X10 Y0
        G3 X-10 Y0 I-10 J0 E3
    """)
    assert g.part.lengths.sum() == pytest.approx(math.pi * 10, rel=1e-3)
    assert g.part.filament.sum() == pytest.approx(3)
    assert (g.part.end[:, 1] >= -1e-9).all()  # counter-clockwise goes over the top


def test_cw_semicircle_goes_underneath():
    g = parse("""
        M83
        G1 X10 Y0
        G2 X-10 Y0 I-10 J0 E3
    """)
    assert (g.part.end[:, 1] <= 1e-9).all()


def test_full_circle_arc():
    g = parse("""
        M83
        G1 X10 Y0
        G2 X10 Y0 I-10 J0 E1
    """)
    assert g.part.lengths.sum() == pytest.approx(2 * math.pi * 10, rel=1e-3)


def test_removed_features_are_excluded():
    g = parse("""
        M83
        ; FEATURE: Outer wall
        G1 X10 E1
        ; FEATURE: Prime tower
        G1 X20 E2
        ; FEATURE: Support interface
        G1 X30 E3
        ; FEATURE: Sparse infill
        G1 X40 E4
    """)
    assert g.part.filament_by_feature() == {"Outer wall": 1.0, "Sparse infill": 4.0}
    assert g.excluded.filament.sum() == pytest.approx(5)


def test_purge_before_first_layer_is_excluded():
    g = parse("""
        M83
        G1 X0 Y0 Z0.3
        G1 X50 E10
        ; CHANGE_LAYER
        ; FEATURE: Outer wall
        G1 X60 E1
    """)
    assert g.part.filament.sum() == pytest.approx(1)
    assert g.excluded.filament.sum() == pytest.approx(10)
    assert g.part.layer[0] == 0


def test_file_without_layer_markers_keeps_everything():
    g = parse("""
        M83
        G1 X10 E1
        G1 X20 E1
    """)
    assert len(g.part) == 2


def test_config_and_header_blocks():
    g = parse("""
        ; HEADER_BLOCK_START
        ; total filament weight [g] : 12.34
        ; HEADER_BLOCK_END
        ; CONFIG_BLOCK_START
        ; filament_diameter = 1.75,1.75
        ; filament_density = 1.27,1.24
        ; sparse_infill_density = 15%
        ; CONFIG_BLOCK_END
    """)
    assert g.header["total filament weight [g]"] == "12.34"
    assert config_number(g.config, "filament_diameter") == 1.75
    assert config_number(g.config, "filament_density", index=1) == 1.24
    assert config_number(g.config, "sparse_infill_density") == pytest.approx(0.15)
    assert config_number(g.config, "missing_key") is None


def test_relative_positioning_g91():
    g = parse("""
        G91
        M83
        G1 X10 E1
        G1 X10 E1
    """)
    np.testing.assert_allclose(g.part.start[1], [10, 0, 0])
    np.testing.assert_allclose(g.part.end[1], [20, 0, 0])


def test_g92_sets_position():
    g = parse("""
        G92 X100 Y100
        M83
        G1 X110 E1
    """)
    np.testing.assert_allclose(g.part.start[0], [100, 100, 0])


def test_tool_changes_tracked_and_special_codes_ignored():
    g = parse("""
        M83
        T1
        G1 X10 E1
        T1000
        G1 X20 E1
    """)
    assert list(g.part.tool) == [1, 1]


def test_empty_file():
    g = parse("")
    assert len(g.part) == 0
    assert g.part.filament_by_feature() == {}


def test_load_plain_gcode_and_bambu_3mf(tmp_path):
    text = "M83\nG1 X10 E1\n"
    plain = tmp_path / "part.gcode"
    plain.write_text(text)
    assert len(load_gcode(plain).part) == 1

    archive = tmp_path / "part.gcode.3mf"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("Metadata/plate_1.gcode", text)
        z.writestr("Metadata/plate_2.gcode", "M83\nG1 X10 E1\nG1 X20 E1\n")
    assert len(load_gcode(archive, plate=2).part) == 2
    with pytest.raises(ValueError, match="several plates"):
        load_gcode(archive)

    project = tmp_path / "project.3mf"
    with zipfile.ZipFile(project, "w") as z:
        z.writestr("3D/3dmodel.model", "<model/>")
    with pytest.raises(ValueError, match="contains no G-code"):
        load_gcode(project)