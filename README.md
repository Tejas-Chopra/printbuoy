# printbuoy

[![Tests](https://github.com/Tejas-Chopra/printbuoy/actions/workflows/tests.yml/badge.svg)](https://github.com/Tejas-Chopra/printbuoy/actions/workflows/tests.yml)

Find out **before you print** whether a 3D printed part will float or sink underwater,
which way up it will settle, and which infill makes it neutral.

Give it the sliced G-code (what is really printed) and the STL (the outside shape). It
works out:

- mass, center of mass (COM) and inertia tensor, from every extrusion move
- volume and center of buoyancy (COB), from the STL
- net buoyancy, and the sparse infill that would make the part neutral
- a 3D view of the toolpaths, STL, COM, COB and inertia

![The 3D view of a torpedo, cut open to show the infill, with its COM and COB marked](docs/viewer.png)

## Setup

You need [Python](https://www.python.org/downloads/) 3.10 or newer and
[Git](https://git-scm.com/downloads). In Windows PowerShell:

    git clone https://github.com/Tejas-Chopra/printbuoy
    cd printbuoy
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -e .

If PowerShell says that running scripts is disabled, run this, then the `Activate.ps1`
line again:

    Set-ExecutionPolicy -Scope Process RemoteSigned

On Mac or Linux, use `python3 -m venv .venv` and `source .venv/bin/activate` instead.

Each time you open a new terminal, go to the `printbuoy` folder and run the activate line
again. The `printbuoy` command only works after that.

## Usage

### 1. Export two files of the same part

- **The sliced file.** In Bambu Studio, set the filament and infill you plan to use, slice
  the plate, then choose "Export plate sliced file". You get a `.gcode.3mf` file. Put only
  this one part on the plate. For other slicers, see [below](#other-slicers).
- **The STL**, in mm, as one closed solid. Export it from the same CAD version that you
  sliced.

### 2. Run it

    printbuoy part.gcode.3mf part.stl

If the files are in another folder, use their full paths, in quotes if they have spaces.

Part of the output for a made-up 100 mm torpedo:

    Mass
      Mass               46.35 g (from the slice)
      COM                (128.00, 128.00, 40.58) mm

    Shape
      Volume             56.51 cm^3
      COB                (128.00, 128.00, 40.31) mm

    In water (0.997 g/cm^3)
      Net buoyancy       +9.99 g (+ floats, - sinks)
      Result             FLOATS
      COM to COB         (0.00, 0.00, -0.27) mm
      Points up          the bottom of the print

    Infill
      Sliced at          60.0%
      Each 1% adds       about 0.56 g
      Neutral at         about 77.7%

Read any `WARNING` at the top first. If the part was turned in the slicer, the warning
suggests the `--turn` to use.

### 3. Change the infill and check again

Slice again at the "Neutral at" infill, export, and run printbuoy on the new file. The
suggestion is an estimate, and it is less accurate for a big change. Repeat until it stops
changing. The torpedo above went from 77.7% to 79.0% on the second run.

Then print it. "Too close to call" means that the net buoyancy is smaller than the normal
difference between a slice and a real print, so only a water test can tell.

### Options

| Option | Use it for |
|---|---|
| `--water 1.025` | Sea water. The default is fresh water, 0.997 g/cm^3 |
| `--turn X Y Z` | A part that was turned in the slicer, in degrees |
| `--plate N` | A sliced file with several plates |
| `--density D` | Your own filament density, in g/cm^3 |
| `--json FILE` | Saving the results to a file |
| `--view` | The 3D view |

`printbuoy --help` lists every option.

### Other slicers

printbuoy was written for Bambu Studio and is checked against real Bambu files. It takes
the filament density, filament diameter and infill from the settings in the sliced file.
OrcaSlicer saves its settings in the same way.

PrusaSlicer and Cura do not, so give those three yourself:

    printbuoy part.gcode part.stl --density 1.27 --diameter 1.75 --infill 60

Use the numbers from your own filament and slice. Without the settings, printbuoy also
does not know the layer height, so the COM and COB heights can be off by about one layer.
This has been tried with PrusaSlicer, but not with Cura.

## 3D view

    printbuoy part.gcode.3mf part.stl --view

![Turning the part, zooming in on the COM and COB, and hiding items in the 3D view](docs/viewer.gif)

This opens a window with the toolpaths, STL, COM, COB and inertia tensor. Click a checkbox
to show or hide an item. The other keys are listed in the window. The mouse buttons are the
same as in SolidWorks:

| Action | Mouse |
|---|---|
| Rotate | Middle drag, or left drag |
| Pan | Ctrl + middle drag, or Shift + left drag |
| Zoom | Wheel, or Shift + middle drag |

`--gif FILE` and `--mp4 FILE` save a turning view.

## Optional: after printing

A real print can weigh a few percent more or less than its slice. The filament's true
density differs a little from the slicer's setting, and so does the amount the printer
pushes out. For a part that is close to neutral, that is enough to make it float when the
slice said it would sink, or the other way around.

If you have already printed the part, weigh it dry, without brim or supports, and pass the
weight in grams:

    printbuoy part.gcode.3mf part.stl --measured-mass 45

Use the exact sliced file that the print was made from. All the results are corrected to
match the scale, and the output shows the "Effective density" of your print. For the next
slice with the same filament and printer, pass that number with `--density`, and the
prediction starts out closer. A scale that reads to 0.1 g is best.

Two things that weighing does not correct: a print that came out slightly bigger or smaller
than the STL, and air bubbles stuck to the part in the water. Wipe them off before you judge
a water test.

## Tests

    pip install -e ".[dev]"
    pytest

GitHub runs the tests on every push to `main` and every pull request.
