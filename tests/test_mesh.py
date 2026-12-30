import math

import numpy as np
import pytest
import trimesh
from trimesh.creation import box, cylinder, icosphere

from printbuoy.mesh import load_mesh, mesh_properties


def tetrahedron():
    """Corner tetrahedron with legs 30, 60 and 90 mm along X, Y and Z."""
    corners = [(0, 0, 0), (30, 0, 0), (0, 60, 0), (0, 0, 90)]
    faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    return trimesh.Trimesh(corners, faces)


def moved(mesh, offset):
    mesh.apply_translation(offset)
    return mesh


@pytest.mark.parametrize("file_type", ["stl", "stl_ascii"])
def test_box_from_file(tmp_path, file_type):
    # 20 x 30 x 40 mm = 24 cm^3, and the COB is the middle of the box
    path = tmp_path / "box.stl"
    moved(box((20, 30, 40)), (100, -50, 20)).export(path, file_type=file_type)
    p = mesh_properties(load_mesh(path))
    assert p.volume == pytest.approx(24)
    np.testing.assert_allclose(p.cob, [100, -50, 20], atol=1e-5)
    np.testing.assert_allclose(p.size, [20, 30, 40], rtol=1e-6)
    assert p.shells == 1


def test_tetrahedron():
    # V = 30*60*90/6 = 27000 mm^3. The COB is the average of the four corners,
    # which is not the middle of the bounding box.
    p = mesh_properties(tetrahedron())
    assert p.volume == pytest.approx(27)
    np.testing.assert_allclose(p.cob, [7.5, 15, 22.5])


def test_cylinder():
    # A 360-sided prism is very slightly smaller than the true cylinder
    p = mesh_properties(cylinder(radius=10, height=100, sections=360))
    assert p.volume == pytest.approx(math.pi * 10**2 * 100 / 1000, rel=1e-4)
    np.testing.assert_allclose(p.cob, [0, 0, 0], atol=1e-9)


def test_dome_cob_is_three_eighths_of_the_radius():
    # Solid hemisphere, R = 20: V = 2/3 pi R^3, COB 3R/8 = 7.5 mm above the flat face
    ball = icosphere(subdivisions=5, radius=20)
    z = ball.vertices[:, 2]
    ball.vertices[:, 2] = np.maximum(z, 0)  # press the lower half flat
    p = mesh_properties(ball)
    assert p.volume == pytest.approx(2 / 3 * math.pi * 20**3 / 1000, rel=5e-3)
    np.testing.assert_allclose(p.cob, [0, 0, 7.5], atol=0.05)


def test_moving_and_rotating_the_part():
    turn = trimesh.transformations.rotation_matrix(0.7, (1, 2, 3))
    shift = np.array([128, 128, 5])
    p, mesh = mesh_properties(tetrahedron()), tetrahedron()
    mesh.apply_transform(turn)
    q = mesh_properties(moved(mesh, shift))
    assert q.volume == pytest.approx(p.volume)
    np.testing.assert_allclose(q.cob, turn[:3, :3] @ p.cob + shift)


def test_inside_out_file_is_fixed(tmp_path):
    mesh = tetrahedron()
    mesh.invert()
    mesh.export(tmp_path / "part.stl")
    loaded = load_mesh(tmp_path / "part.stl")
    assert loaded.volume == pytest.approx(27000)  # positive again, in mm^3
    np.testing.assert_allclose(mesh_properties(loaded).cob, [7.5, 15, 22.5], rtol=1e-6)


def test_collapsed_triangle_is_ignored(tmp_path):
    corners = tetrahedron().triangles
    sliver = [[corners[0][0], corners[0][1], corners[0][1]]]
    soup = np.concatenate([corners, sliver])
    mesh = trimesh.Trimesh(soup.reshape(-1, 3), np.arange(15).reshape(-1, 3), process=False)
    mesh.export(tmp_path / "part.stl")
    assert mesh_properties(load_mesh(tmp_path / "part.stl")).volume == pytest.approx(27)


def test_missing_triangle_is_not_watertight(tmp_path):
    mesh = box((10, 10, 10))
    mesh.update_faces(np.arange(len(mesh.faces)) > 0)
    mesh.export(tmp_path / "open.stl")
    with pytest.raises(ValueError, match="open.stl is not watertight"):
        load_mesh(tmp_path / "open.stl")


def test_one_flipped_triangle_is_an_error():
    mesh = box((10, 10, 10))
    faces = mesh.faces.copy()
    faces[0] = faces[0][::-1]
    with pytest.raises(ValueError, match="wrong way"):
        mesh_properties(trimesh.Trimesh(mesh.vertices, faces, process=False))


def test_separate_surfaces_give_a_warning():
    # 10 mm cubes centred at x = 0 and x = 40, so the COB is halfway between them
    pair = trimesh.util.concatenate(box((10, 10, 10)), moved(box((10, 10, 10)), (40, 0, 0)))
    with pytest.warns(UserWarning, match="2 separate surfaces"):
        p = mesh_properties(pair)
    assert p.shells == 2
    assert p.volume == pytest.approx(2)
    np.testing.assert_allclose(p.cob, [20, 0, 0], atol=1e-9)


def test_missing_file():
    with pytest.raises(FileNotFoundError, match="no_such_part.stl"):
        load_mesh("no_such_part.stl")


def test_rounding_noise_between_triangles_is_not_a_hole(tmp_path):
    # Nudge 5% of the stored coordinates by the smallest step a 32-bit STL can hold,
    # so triangles that share a corner disagree slightly about where it is
    clean = moved(cylinder(radius=12, height=130, sections=300), (24, 24, 69))
    corners = clean.triangles.astype(np.float32)
    nudge = np.random.default_rng(0).random(corners.shape) < 0.05
    corners[nudge] = np.nextafter(corners[nudge], np.float32(1000))
    path = tmp_path / "part.stl"
    trimesh.Trimesh(**trimesh.triangles.to_kwargs(corners), process=False).export(path)

    assert not trimesh.load_mesh(path).is_watertight  # the noise does matter
    p = mesh_properties(load_mesh(path))
    assert p.volume == pytest.approx(clean.volume / 1000, rel=1e-5)
    np.testing.assert_allclose(p.cob, [24, 24, 69], atol=1e-3)