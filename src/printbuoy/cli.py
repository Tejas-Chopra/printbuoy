import argparse


def main():
    p = argparse.ArgumentParser(prog="printbuoy")
    p.add_argument("gcode", help=".gcode or .gcode.3mf file")
    p.add_argument("stl", help="closed STL of the outer shape")
    p.add_argument("--density", type=float, default=1.25, help="filament g/cm^3")
    p.add_argument("--diameter", type=float, default=1.75, help="filament mm")
    p.add_argument("--water", type=float, default=0.997, help="water g/cm^3")
    p.add_argument("--gif", help="save a rotating render to this file")
    args = p.parse_args()
    print("printbuoy is set up. Inputs:", args)


if __name__ == "__main__":
    main()