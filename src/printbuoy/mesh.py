"""Read an STL and get the volume and centre of buoyancy (COB) of the part.

A fully submerged part pushes aside its own volume of water, so its COB is the
centroid of the shape the STL encloses. Infill does not matter here: only the
outside surface does. This assumes the print does not let water in.

An STL is only a list of triangles, so volume means nothing unless they form a
closed (watertight) surface. That is checked first.

Units: the STL must be in mm (the file itself does not record its units).
Volume is in cm^3, so volume x density in g/cm^3 gives grams.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

_MM3_PER_CM3 = 1000.0


@dataclass(frozen=True)
class MeshProperties:
    """Geometry of a closed mesh, in the STL's own coordinates."""

    volume: float  # cm^3
    cob: np.ndarray  # (3,) mm, centroid of the enclosed volume
    size: np.ndarray  # (3,) mm, bounding box along X/Y/Z
    shells: int  # number of separate closed surfaces; 1 for a simple part


def load_mesh(path: str | Path) -> trimesh.Trimesh:
    """Read an STL (binary or text) and check that it is one closed surface."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No STL file at {path}")
    # An STL repeats each corner in every triangle that uses it. Loading merges
    # the repeats, which is what lets us see which triangles share an edge.
    mesh = trimesh.load_mesh(path, file_type="stl")
    if len(mesh.faces) == 0:
        raise ValueError(f"{path.name} contains no triangles.")

    # Slivers can collapse to a line when corners merge. They enclose nothing,
    # but would make the watertight check fail.
    a, b, c = mesh.faces.T
    mesh.update_faces((a != b) & (b != c) & (c != a))

    check_closed(mesh, path.name)
    if mesh.volume < 0:  # every triangle faces inward, so flip them all
        mesh.invert()
    return mesh


def check_closed(mesh: trimesh.Trimesh, name: str = "The mesh") -> None:
    """Raise ValueError unless the mesh encloses a well-defined volume."""
    if not mesh.is_watertight:
        raise ValueError(
            f"{name} is not watertight (the surface has holes or bad edges), so it "
            "has no defined volume. Repair it or export it from CAD again."
        )
    if not mesh.is_winding_consistent:
        raise ValueError(
            f"{name} has some triangles facing the wrong way, so its volume would "
            "be wrong. Repair it or export it from CAD again."
        )


def mesh_properties(mesh: trimesh.Trimesh) -> MeshProperties:
    """Volume, COB and size of a closed mesh in mm."""
    check_closed(mesh)
    shells = count_shells(mesh)
    if shells > 1:
        warnings.warn(
            f"The mesh has {shells} separate surfaces. Overlapping bodies are counted "
            "twice, and a sealed internal cavity is subtracted even though it still "
            "displaces water. Check the volume against CAD.",
            stacklevel=2,
        )
    # trimesh joins every triangle to the origin to make a tetrahedron, then adds
    # up the signed volumes. The parts outside the shape cancel out.
    return MeshProperties(
        volume=abs(float(mesh.volume)) / _MM3_PER_CM3,
        cob=np.array(mesh.center_mass),
        size=np.array(mesh.extents),
        shells=shells,
    )


def count_shells(mesh: trimesh.Trimesh) -> int:
    """Number of separate surfaces, i.e. groups of triangles that share corners."""
    # Give every corner its own number as a label, then keep lowering the labels in
    # each triangle to the smallest one there, until each surface shares one label.
    faces = mesh.faces
    labels = np.arange(len(mesh.vertices))
    while True:
        corner_labels = labels[faces]
        smallest = corner_labels.min(axis=1, keepdims=True)
        if np.array_equal(corner_labels, np.broadcast_to(smallest, faces.shape)):
            return len(np.unique(corner_labels))
        # Lower the corner each label came from too, so a change spreads quickly.
        np.minimum.at(labels, corner_labels, smallest)
        labels = labels[labels]