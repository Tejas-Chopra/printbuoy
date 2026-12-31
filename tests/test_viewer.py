from dataclasses import replace

import imageio.v2 as imageio
import numpy as np
import pytest
from test_report import write_print, write_stl

from printbuoy import viewer
from printbuoy.cli import main
from printbuoy.report import build_report
from printbuoy.viewer import (
    _BOX_SIZE,
    _LIST_LEFT,
    Scene,
    cut_segments,
    feature_colors,
    inertia_radii,
    line_mesh,
    save_movie,
    tensor_text,
)


@pytest.fixture
def files(tmp_path):
    """The bottom-heavy 40 x 40 x 50 mm block from test_report.py."""
    return write_print(tmp_path), write_stl(tmp_path)


@pytest.fixture
def scene(files):
    scene = Scene(build_report(*files), off_screen=True)
    yield scene
    scene.plotter.close()


def picture(scene):
    scene.plotter.render()
    return scene.plotter.screenshot(return_img=True).astype(int)


def pixel_at(scene, point):
    """Color of the picture where this 3D point should be."""
    image = picture(scene)
    renderer = scene.plotter.renderer
    renderer.SetWorldPoint(*point, 1)
    renderer.WorldToDisplay()
    x, y, _ = renderer.GetDisplayPoint()
    return image[image.shape[0] - 1 - round(y), round(x)]


def visible(paths):
    return [bool(a.GetVisibility()) for a in paths.values() if a is not None]


def test_line_mesh():
    start = np.array([[0, 0, 0], [5, 5, 5]])
    end = np.array([[1, 0, 0], [5, 5, 7]])
    mesh = line_mesh(start, end)
    assert mesh.n_lines == 2
    assert mesh.length == pytest.approx(np.linalg.norm([5, 5, 7]))
    np.testing.assert_allclose(mesh.points, [[0, 0, 0], [1, 0, 0], [5, 5, 5], [5, 5, 7]])


def test_cut_segments():
    # The plane is X = 1, and everything with a larger X goes
    start = np.array([[0, 0, 0], [0, 0, 0], [3, 4, 0], [2, 0, 0], [1, 0, 0]], dtype=float)
    end = np.array([[1, 0, 0], [2, 2, 0], [0, 1, 0], [3, 0, 0], [1, 5, 0]], dtype=float)
    a, b, index = cut_segments(start, end, np.array([1.0, 9, 9]), np.array([1.0, 0, 0]))
    assert index.tolist() == [0, 1, 2]  # the last one lies in the plane itself
    np.testing.assert_allclose(a, [[0, 0, 0], [0, 0, 0], [1, 2, 0]])
    np.testing.assert_allclose(b, [[1, 0, 0], [1, 1, 0], [0, 1, 0]])
    assert start[2, 0] == 3  # the original is not changed


def test_inertia_radii(files):
    # A solid ellipsoid of 5 g with radii 3, 2, 1 mm: moments b^2 + c^2, and so on
    part = replace(
        build_report(*files).part, mass=5.0, principal_moments=np.array([5.0, 10.0, 13.0])
    )
    np.testing.assert_allclose(inertia_radii(part), [3, 2, 1])


def test_tensor_text(files):
    inertia = np.array([[106836.4, -0.2, 2], [-0.2, 1234567, -7], [2, -7, 13384]])
    part = replace(
        build_report(*files).part, inertia=inertia, principal_moments=np.array([1.0, 20, 3000])
    )
    lines = tensor_text(part).splitlines()
    assert [line.split() for line in lines[1:5]] == [
        ["X", "Y", "Z"],
        ["X", "106,836", "0", "2"],
        ["Y", "0", "1,234,567", "-7"],
        ["Z", "2", "-7", "13,384"],
    ]
    assert lines[-1].split() == ["1", "20", "3,000"]
    assert len({len(line) for line in lines}) == 1  # so the columns line up


def test_every_feature_has_its_own_color(files):
    part = build_report(*files).gcode.part
    part = replace(part, feature_names=["Outer wall", "Something new"])
    colors = feature_colors(part)
    assert [name for name, _ in colors.values()] == ["Outer wall", "Something new"]
    assert len({color for _, color in colors.values()}) == 2


def test_dots_are_drawn_where_com_and_cob_are(scene):
    np.testing.assert_allclose(scene.com, [120, 120, 1875 / 90], atol=1e-6)
    for _ in range(3):  # also from the back, where plastic is in front of them
        red, blue = pixel_at(scene, scene.com), pixel_at(scene, scene.cob)
        assert red[0] > 150 and red[1:].max() < 60
        assert blue[2] > 150 and blue[:2].max() < 110
        scene.turn(120)


def test_toolpaths_sit_inside_the_stl(scene):
    # The nozzle runs from Z = 1 to 50, so the middles of the beads are at 0.5 to 49.5
    bounds = np.array([a.GetBounds() for a in scene._whole_paths.values()])
    np.testing.assert_allclose([bounds[:, 4].min(), bounds[:, 5].max()], [0.5, 49.5], atol=1e-4)
    np.testing.assert_allclose(
        scene._actors["STL"][0].GetBounds(), [100, 140, 100, 140, 0, 50], atol=1e-4
    )


def test_cut_removes_the_half_that_faces_you(scene):
    assert visible(scene._cut_paths) == [True, True]
    assert visible(scene._whole_paths) == [False, False]
    to_camera = np.array(scene.plotter.camera.position) - scene.com
    to_camera[2] = 0  # the cut is straight up and down
    walls = scene._cut_paths["Outer wall"].mapper.dataset.points - scene.com
    assert (walls @ to_camera).max() == pytest.approx(0, abs=0.01)
    assert (walls @ to_camera).min() < -1000
    scene.toggle_cut()
    assert visible(scene._cut_paths) == [False, False]
    assert visible(scene._whole_paths) == [True, True]


def test_each_item_can_be_hidden(scene):
    # The inertia ellipsoid is easy to mistake for the part, so it starts hidden
    assert [name for name, shown in scene._shown.items() if not shown] == ["Inertia ellipsoid"]
    before = picture(scene)
    for name in scene._shown:
        scene.set_shown(name, not scene._shown[name])
        if name != "Arrow from COM to COB":  # behind the dots from this far away
            assert np.abs(picture(scene) - before).max() > 20, name
        scene.set_shown(name, not scene._shown[name])
        np.testing.assert_array_equal(picture(scene), before)


def test_hidden_features_stay_hidden_when_cutting(scene):
    scene.set_shown("Sparse infill", False)
    assert visible(scene._cut_paths) == [True, False]
    scene.toggle_cut()
    assert visible(scene._whole_paths) == [True, False]
    assert visible(scene._cut_paths) == [False, False]


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_infill_split_is_drawn_at_the_cut(files, axis):
    # This block is 40 x 40 x 50 mm, with its low corner at (100, 100, 0)
    report = build_report(*files, water=1, balance=3, axis="z")
    index = "xyz".index(axis)
    report = replace(report, balance=replace(report.balance, axis=index))
    scene = Scene(report, off_screen=True)
    try:
        sheet = np.array(scene._actors["Infill split"][0].GetBounds()).reshape(3, 2)
        cut = [100, 100, 0][index] + report.balance.zones.cut
        np.testing.assert_allclose(sheet[index], cut)
        for other in {0, 1, 2} - {index}:  # sticks out of the part on both sides
            assert sheet[other][0] < [100, 100, 0][other]
            assert sheet[other][1] > [140, 140, 50][other]
        before = picture(scene)
        scene.set_shown("Infill split", False)
        assert np.abs(picture(scene) - before).max() > 50
    finally:
        scene.plotter.close()


def test_infill_labels_stay_on_the_right(files):
    scene = Scene(build_report(*files, water=1, balance=3), off_screen=True)
    try:
        renderer = scene.plotter.renderer
        for _ in range(4):
            picture(scene)
            for anchor in scene._split_anchors:
                renderer.SetWorldPoint(*anchor.points[0], 1)
                renderer.WorldToDisplay()
                assert renderer.GetDisplayPoint()[0] > 0.55 * scene.plotter.window_size[0]
            scene.turn(90)
    finally:
        scene.plotter.close()


def test_height_of_the_split(files):
    report = build_report(*files, water=1, balance=3)
    cut = report.balance.zones.cut
    scene = Scene(report, off_screen=True)
    try:
        picture(scene)
        lines = [a for a in scene._split_anchors if a.n_lines]
        assert len(lines) == 1
        np.testing.assert_allclose(lines[0].points[:, 2], [0, cut])  # from the bottom, up
        texts = [str(a["text"][0]) for a in scene._split_anchors if "text" in a.array_names]
        assert any(f"{cut:g} mm from the bottom" in text for text in texts)
    finally:
        scene.plotter.close()


def test_no_infill_split_unless_balanced(scene):
    assert "Infill split" not in scene._shown


def test_all_toolpaths_at_once(scene):
    scene.set_shown("Outer wall", False)
    scene.toggle_toolpaths()  # some are still there, so hide them all
    assert visible(scene._cut_paths) == [False, False]
    scene.toggle_toolpaths()
    assert visible(scene._cut_paths) == [True, True]


def test_clicking_the_checkboxes(files):
    scene = Scene(build_report(*files))
    plotter = scene.plotter
    plotter.show(interactive_update=True, auto_close=False)
    mouse = plotter.iren.interactor

    def click(name):
        mouse.SetEventInformation(_LIST_LEFT + _BOX_SIZE // 2, scene._rows[name] + _BOX_SIZE // 2)
        mouse.MouseMoveEvent()
        mouse.LeftButtonPressEvent()
        mouse.LeftButtonReleaseEvent()

    def checked(name):
        return bool(scene._boxes[name].GetRepresentation().GetState())

    try:
        assert set(scene._boxes) == {*scene._shown, "All toolpaths"}
        for name in scene._shown:
            shown = scene._shown[name]
            assert checked(name) == shown
            click(name)
            assert scene._shown[name] != shown and checked(name) != shown
            click(name)
            assert scene._shown[name] == shown and checked(name) == shown
        click("All toolpaths")
        assert not checked("Outer wall") and not checked("Sparse infill")
        click("Outer wall")
        assert checked("All toolpaths")
    finally:
        plotter.close()


def test_turning_goes_around_the_part(scene):
    camera = scene.plotter.camera
    before = np.array(camera.position)
    scene.turn(180)
    half = np.array(camera.position)
    assert half[2] == pytest.approx(before[2])  # same height, other side
    np.testing.assert_allclose((half + before)[:2] / 2, np.array(camera.focal_point)[:2])
    scene.turn(180)
    np.testing.assert_allclose(camera.position, before)


def test_whole_part_fits_in_the_start_view(scene):
    for _ in range(4):
        image = picture(scene)
        # The text starts at the left edge, so look below it
        edges = np.concatenate([image[-1], image[200:, 0], image[:, -1]])
        assert (edges == 255).all()  # only white background at the edges
        scene.turn(45)


def test_close_up_and_back(scene):
    camera = scene.plotter.camera
    start = np.array(camera.position)
    scene.toggle_close_up()
    np.testing.assert_allclose(camera.focal_point, (scene.com + scene.cob) / 2)
    assert camera.distance < 0.25 * np.linalg.norm(start - scene.com)
    scene.toggle_close_up()
    np.testing.assert_allclose(camera.position, start)


def test_com_and_cob_in_the_same_place(files):
    r = build_report(*files)
    r = replace(r, part=replace(r.part, com=r.shape.cob.copy()))
    scene = Scene(r, off_screen=True)  # there is no arrow to draw
    scene.toggle_close_up()
    assert np.isfinite(scene.plotter.camera.position).all()
    scene.plotter.close()


@pytest.mark.parametrize("name", ["turn.gif", "turn.mp4"])
def test_save_movie(files, tmp_path, name):
    path = tmp_path / name
    save_movie(build_report(*files), path, frames=4)
    frames = [np.asarray(f)[..., :3].astype(int) for f in imageio.get_reader(path)]
    assert len(frames) == 4
    assert np.abs(frames[0] - frames[2]).max() > 50  # it really turns


def test_save_movie_needs_a_known_ending(files, tmp_path):
    with pytest.raises(ValueError, match="gif or .mp4"):
        save_movie(build_report(*files), tmp_path / "turn.avi")


def test_command_saves_and_shows(files, tmp_path, capsys, monkeypatch):
    calls = []
    monkeypatch.setattr(viewer, "save_movie", lambda report, path: calls.append(path))
    monkeypatch.setattr(viewer, "show", lambda report: calls.append("window"))
    assert main([*map(str, files), "--view", "--gif", "a.gif", "--mp4", "b.mp4"]) == 0
    assert calls == ["a.gif", "b.mp4", "window"]
    assert "Saved a.gif" in capsys.readouterr().out

    with pytest.raises(SystemExit):
        main([*map(str, files), "--gif", "a.mp4"])
    assert "does not end in .gif" in capsys.readouterr().err


def test_mouse_works_as_in_solidworks(files, monkeypatch):
    scene = Scene(build_report(*files))
    plotter = scene.plotter
    show = plotter.show
    # Come straight back instead of waiting until someone closes the window
    monkeypatch.setattr(
        plotter, "show", lambda **options: show(interactive_update=True, auto_close=False)
    )
    mouse = plotter.iren.interactor
    camera = plotter.camera

    def drag(button, ctrl=0, shift=0):
        """Drag from a clean start view. Returns what changed: direction, target, distance."""
        scene.home()
        before = np.array(camera.direction), np.array(camera.focal_point), camera.distance
        mouse.SetEventInformation(560, 400, ctrl, shift)
        getattr(mouse, f"{button}ButtonPressEvent")()
        mouse.SetEventInformation(620, 440, ctrl, shift)
        mouse.MouseMoveEvent()
        getattr(mouse, f"{button}ButtonReleaseEvent")()
        after = np.array(camera.direction), np.array(camera.focal_point), camera.distance
        return [not np.allclose(a, b, atol=1e-3) for a, b in zip(before, after)]

    rotated, panned, zoomed = [True, False, False], [False, True, False], [False, False, True]
    try:
        scene.show()
        assert drag("Middle") == rotated
        assert drag("Left") == rotated
        assert drag("Middle", ctrl=1) == panned
        assert drag("Left", shift=1) == panned
        assert drag("Right") == panned
        assert drag("Middle", shift=1) == zoomed
    finally:
        plotter.close()
