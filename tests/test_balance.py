import json
from dataclasses import replace

import numpy as np
import pytest
from test_report import SETTINGS, write_print, write_stl

from printbuoy.balance import Zones
from printbuoy.cli import main
from printbuoy.report import build_report

# The block is 40 x 40 x 50 mm, so with water at 1 g/cm^3 it displaces 80 g and its
# COB is at Z = 25. It has 50 g of walls, spread evenly, and 1 g of infill per 1 mm
# layer, all printed at 50%. Neutral needs 30 g of infill, which is 30% everywhere.


def write_block(folder, low=0.5, high=0.5, cut=25, name="block.gcode"):
    lo, hi = 100.2, 139.8
    lines = [SETTINGS.replace("= 20%", "= 50%")]
    for z in range(1, 51):
        lines += ["; CHANGE_LAYER", "; FEATURE: Outer wall", f"G1 X{lo} Y{lo} Z{z}"]
        lines += [f"G1 X{x} Y{y} E0.25" for x, y in [(hi, lo), (hi, hi), (lo, hi), (lo, lo)]]
        infill = 2 * (low if z <= cut else high)  # g per layer
        lines += ["; FEATURE: Sparse infill", f"G1 X{lo} Y120", f"G1 X{hi} Y120 E{infill}"]
    path = folder / name
    path.write_text("\n".join(lines))
    return path


@pytest.fixture
def files(tmp_path):
    return write_block(tmp_path), write_stl(tmp_path)


def test_already_balanced_part_only_needs_neutral_infill(files):
    r = build_report(*files, water=1, balance=0)
    zones = r.balance.zones
    assert (zones.low, zones.high) == (0.3, 0.3)
    assert r.balance.net == pytest.approx(0, abs=1e-6)
    np.testing.assert_allclose(r.balance.offset, 0, atol=1e-6)


@pytest.mark.parametrize("wanted, low, high", [(1, 0.364, 0.236), (-1, 0.236, 0.364)])
def test_offset_by_hand(files, wanted, low, high):
    # Infill sits 12.5 mm either side of the middle. Moving the COM by 1 mm takes
    # 80 g*mm, so 3.2 g more than the 15 g on one side and 3.2 g less on the other.
    # Each side is 50 g at 100%, so 18.2 g is 36.4% and 11.8 g is 23.6%.
    r = build_report(*files, water=1, balance=wanted)
    zones = r.balance.zones
    assert zones.cut == 25
    assert zones.low == pytest.approx(low, abs=0.005)
    assert zones.high == pytest.approx(high, abs=0.005)
    assert r.balance.offset[2] == pytest.approx(wanted, abs=0.1)  # whole percents


@pytest.mark.parametrize("wanted", [0, 1.5, -1.5])
def test_prediction_matches_a_print_made_that_way(tmp_path, wanted):
    stl = write_stl(tmp_path)
    plan = build_report(
        write_block(tmp_path, 0.6, 0.4), stl, water=1, balance=wanted, zones=Zones(25, 0.6, 0.4)
    ).balance
    new = write_block(tmp_path, plan.zones.low, plan.zones.high, plan.zones.cut, "new.gcode")
    r = build_report(new, stl, water=1, balance=wanted, zones=plan.zones)
    assert r.part.mass == pytest.approx(plan.mass)
    np.testing.assert_allclose(r.buoyancy.offset, plan.offset, atol=1e-6)
    assert r.balance.zones == plan.zones  # nothing left to change
    assert "already has the closest" in r.to_text()


def test_moves_a_bottom_heavy_com(tmp_path):
    # Here only the bottom half has infill, so it cannot reach all the way to 0
    r = build_report(write_print(tmp_path), write_stl(tmp_path), water=1, balance=3)
    assert r.buoyancy.offset[2] > 4
    assert r.balance.offset[2] == pytest.approx(3, abs=0.1)
    assert r.balance.zones.low < r.balance.zones.high


def test_sideways(files):
    # The infill lines run along X, so each one is cut in two
    r = build_report(*files, water=1, balance=1, axis="x")
    assert r.balance.zones.cut == 20
    assert r.balance.offset[0] == pytest.approx(1, abs=0.05)
    assert "--axis x" in r.to_text()
    assert "from the low X end" in r.to_text()


def test_out_of_reach_offset(files):
    r = build_report(*files, water=1, balance=20)
    assert r.balance is None
    assert "cannot give a COM to COB offset of 20 mm along Z" in r.to_text()
    assert r.part.mass == pytest.approx(100)  # everything else still works


def test_cannot_be_neutral(tmp_path):
    r = build_report(write_print(tmp_path, wall=100), write_stl(tmp_path), balance=0)
    assert "cannot be neutral" in r.balance_problem
    r = build_report(write_print(tmp_path, infill=0), write_stl(tmp_path), balance=0)
    assert "no sparse infill" in r.balance_problem


def test_measured_mass_is_used(files):
    weighed = build_report(*files, water=1, balance=1, measured_mass=95)
    r = build_report(*files, water=1, balance=1, density=weighed.density)
    assert weighed.balance.zones == r.balance.zones
    assert weighed.balance.zones.low > 0.37  # lighter plastic needs more infill
    assert f"--density {weighed.density:.4f}" in weighed.to_text()


def test_command(files, tmp_path, capsys):
    out = tmp_path / "result.json"
    args = [*map(str, files), "--water", "1", "--json", str(out)]
    assert main([*args, "--balance"]) == 0
    text = capsys.readouterr().out
    assert "--balance 0 --zones" in text and text.isascii()
    assert json.loads(out.read_text())["balance"]["low_infill_percent"] == pytest.approx(30)
    assert main([*args, "--balance", "-1"]) == 0
    assert json.loads(out.read_text())["balance"]["wanted_offset_mm"] == -1
    assert main(args) == 0
    assert json.loads(out.read_text())["balance"] is None
    capsys.readouterr()
    assert main([*args, "--balance", "--zones", "25", "50", "50"]) == 0
    assert "50.0% below 25 mm" in capsys.readouterr().out


def test_command_explains_problems(files, capsys):
    args = [*map(str, files)]
    for bad in (["--axis", "z"], ["--zones", "25", "50", "50"], ["--balance", "abc"]):
        with pytest.raises(SystemExit):
            main([*args, *bad])
    assert main([*args, "--balance", "--zones", "25", "50", "150"]) == 1
    assert "up to 100%" in capsys.readouterr().err


def test_no_balance_unless_asked(files):
    r = build_report(*files)
    assert r.balance is None and "Balance" not in r.to_text()
    assert replace(r, balance_problem="x").to_text().endswith("x")
