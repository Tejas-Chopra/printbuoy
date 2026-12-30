# printbuoy
Computes COM, COB, inertia tensor and neutral-buoyancy infill from a G-code + STL.

## Setup
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"

## Usage
    printbuoy part.gcode part.stl --density 1.25 --water 0.997