import math
from pathlib import Path

import pytest

from printbuoy.gcode import config_number, load_gcode

SLUG = Path(__file__).parent / "fixtures" / "Slug_v4.gcode.3mf"


@pytest.mark.skipif(not SLUG.exists(), reason="private Slug file not on this machine")
def test_real_slice_mass_matches_bambu():
    g = load_gcode(SLUG)
    diameter = config_number(g.config, "filament_diameter")
    density = config_number(g.config, "filament_density")
    filament_mm = g.part.filament.sum() + g.excluded.filament.sum()
    mass_g = filament_mm * math.pi * (diameter / 2) ** 2 * density / 1000
    bambu_g = float(g.header["total filament weight [g]"].split(",")[0])
    print(f"\nours {mass_g:.3f} g, Bambu {bambu_g:.3f} g, off by {100 * (mass_g / bambu_g - 1):+.3f}%")
    assert mass_g == pytest.approx(bambu_g, rel=0.005)  # 0.5%: allows for rounding and small counting differences