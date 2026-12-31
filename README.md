# printbuoy

Work out from a sliced 3D print, before you print it, whether the part will float
or sink underwater, which way up it will settle, and which infill makes it neutral.

It reads the G-code (what is really printed) and the STL (the outside shape), and gives:

- mass, center of mass (COM) and inertia tensor, from every extrusion move
- volume and center of buoyancy (COB), from the STL
- net buoyancy, and the sparse infill that would make the part neutral
- a 3D view of the toolpaths, STL, COM, COB and inertia

Written for Bambu Studio first. It also understands the comments that Orca, Prusa and
Cura put in their G-code.

## Setup

You need Python 3.10 or newer. In Windows PowerShell:

    git clone https://github.com/Tejas-Chopra/printbuoy
    cd printbuoy
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"

## Usage

You need two files of the same part:

- the sliced file: in Bambu Studio, slice the plate and choose "Export plate sliced file"
  (`.gcode.3mf`). A plain `.gcode` file works too.
- a closed STL of the part, in mm

Then:

    printbuoy part.gcode.3mf part.stl

This prints all the numbers. If the part was turned in the slicer, printbuoy says so and
suggests the `--turn` to use. `printbuoy --help` lists every option.

### 3D view

    printbuoy part.gcode.3mf part.stl --view

This opens a window with the toolpaths, STL, COM, COB and inertia tensor. Click a checkbox
to show or hide an item. The other keys are listed in the window. The mouse buttons are the
same as in SolidWorks:

| Action | Mouse |
|---|---|
| Rotate | Middle drag, or left drag |
| Pan | Ctrl + middle drag, or Shift + left drag |
| Zoom | Wheel, or Shift + middle drag |

`--gif FILE` and `--mp4 FILE` save a turning view.

## Tests

    pytest
