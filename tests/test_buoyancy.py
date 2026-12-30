import math

import numpy as np
import pytest

from printbuoy.buoyancy import InfillSplit, buoyancy, split_infill
from printbuoy.gcode import parse_gcode
from printbuoy.massprops import MassProperties, gcode_mass_properties
from printbuoy.mesh import MeshProperties

# With this diameter, 1 mm of filament at 1 g/cm^3 weighs exactly 1 g
DIAMETER = math.sqrt(4000 / math.pi)

SETTINGS = f"""
    ; CONFIG_BLOCK_START
    ; filament_density = 1.0
    ; filament_diameter = {DIAMETER}
    ; layer_height = 0.2
    ; sparse_infill_density = 20%
    ; CONFIG_BLOCK_END
    M83
"""

# 30 g of wall centred on X = 10 and 10 g of infill centred on X = 50
PRINT = """
    ; CHANGE_LAYER
    ; FEATURE: Outer wall
    G1 X0 Y0 Z0.2
    G1 X20 E30
    ; FEATURE: Sparse infill
    G1 X40
    G1 X60 E10
"""


def parse(text):
    return parse_gcode(text.strip().splitlines())


def part(mass, com=(0, 0, 0)):
    return MassProperties(mass, np.array(com), np.eye(3), np.ones(3), np.eye(3))


def shape(volume, cob=(0, 0, 0)):
    return MeshProperties(volume, np.array(cob), np.ones(3), 1)


@pytest.mark.parametrize("mass, net", [(90, 10), (100, 0), (105, -5)])
def test_floats_neutral_or_sinks(mass, net):
    # 100 cm^3 displaces 100 g of water at 1 g/cm^3
    b = buoyancy(part(mass), shape(100), water=1)
    assert b.displaced == pytest.approx(100)
    assert b.net == pytest.approx(net)


def test_denser_water_pushes_harder():
    assert buoyancy(part(100), shape(100), water=1.025).net == pytest.approx(2.5)
    assert buoyancy(part(100), shape(100)).net == pytest.approx(-0.3)  # fresh, 25 C


def test_offset_points_from_com_to_cob():
    b = buoyancy(part(1, com=(1, 2, 3)), shape(1, cob=(1, 0, 7)))
    np.testing.assert_allclose(b.offset, [0, -2, 4])


def test_split_infill():
    s = split_infill(parse(SETTINGS + PRINT))
    assert s.infill == pytest.approx(0.2)
    assert s.fixed_mass == pytest.approx(30)
    assert s.infill_mass == pytest.approx(10)
    np.testing.assert_allclose(s.fixed_com, [10, 0, 0.1])  # half a layer below the nozzle
    np.testing.assert_allclose(s.infill_com, [50, 0, 0.1])


def test_prediction_at_the_current_infill_changes_nothing():
    g = parse(SETTINGS + PRINT)
    s, whole = split_infill(g), gcode_mass_properties(g)
    assert s.mass_at(s.infill) == pytest.approx(whole.mass)
    np.testing.assert_allclose(s.com_at(s.infill), whole.com)
    assert s.infill_for(whole.mass) == pytest.approx(s.infill)


def test_prediction_at_a_new_infill():
    # 20% -> 60% makes 10 g of infill 30 g, so COM X = (30*10 + 30*50) / 60 = 30
    s = split_infill(parse(SETTINGS + PRINT))
    assert s.mass_at(0.6) == pytest.approx(60)
    np.testing.assert_allclose(s.com_at(0.6), [30, 0, 0.1])
    assert s.infill_for(60) == pytest.approx(0.6)
    # No infill at all leaves only the walls
    assert s.mass_at(0) == pytest.approx(30)
    np.testing.assert_allclose(s.com_at(0), [10, 0, 0.1])


def test_suggested_infill_is_neutral():
    g = parse(SETTINGS + PRINT)
    b = buoyancy(gcode_mass_properties(g), shape(50), water=1.02)
    assert b.net == pytest.approx(11)  # 51 g of water, 40 g part
    s = split_infill(g)
    infill = s.infill_for(b.displaced)
    assert infill == pytest.approx(0.42)  # 21 g of infill instead of 10 g
    assert buoyancy(part(s.mass_at(infill)), shape(50), water=1.02).net == pytest.approx(0)


def test_brim_is_not_part_of_the_split():
    s = split_infill(parse(SETTINGS + PRINT + "; FEATURE: Brim\nG1 X100 E500"))
    assert s.mass_at(0.2) == pytest.approx(40)


def test_overrides():
    s = split_infill(parse(SETTINGS + PRINT), density=2, infill=0.5)
    assert s.fixed_mass == pytest.approx(60)
    assert s.mass_at(0.25) == pytest.approx(70)  # half of the 20 g of infill


@pytest.mark.parametrize(
    "feature, setting",
    [("Internal infill", "fill_density = 20%"), ("FILL", "sparse_infill_density = 20")],
)
def test_other_slicer_names(feature, setting):
    text = (SETTINGS + PRINT).replace("sparse_infill_density = 20%", setting)
    s = split_infill(parse(text.replace("Sparse infill", feature)))
    assert s.infill == pytest.approx(0.2)
    assert s.infill_mass == pytest.approx(10)


def test_mass_that_no_infill_can_reach():
    # 30 g of walls, and at most 50 g of infill
    s = InfillSplit(0.2, 10, np.zeros(3), 30, np.zeros(3))
    assert s.infill_for(30) == pytest.approx(0)
    assert s.infill_for(80) == pytest.approx(1)
    with pytest.raises(ValueError, match="cannot be as light as 29.00 g"):
        s.infill_for(29)
    with pytest.raises(ValueError, match="cannot be as heavy as 81.00 g"):
        s.infill_for(81)


def test_clear_errors():
    with pytest.raises(ValueError, match="Water density"):
        buoyancy(part(1), shape(1), water=0)
    with pytest.raises(ValueError, match="no sparse infill, so"):
        split_infill(parse(SETTINGS + PRINT.replace("Sparse infill", "Inner wall")))
    with pytest.raises(ValueError, match="only sparse infill"):
        split_infill(parse(SETTINGS + PRINT.replace("Outer wall", "Sparse infill")))
    with pytest.raises(ValueError, match="no sparse infill setting"):
        split_infill(parse((SETTINGS + PRINT).replace("sparse_infill_density", "other")))
    with pytest.raises(ValueError, match="0.15 for 15%"):
        split_infill(parse(SETTINGS + PRINT), infill=15)
    with pytest.raises(ValueError, match="0.15 for 15%"):
        split_infill(parse(SETTINGS + PRINT)).mass_at(15)