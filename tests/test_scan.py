import numpy as np
import pytest
from inspectra.board import BoardNotFound, BoardPose, find_board, overview_homography
from inspectra.cnc import CncError, Grbl
from simulator import sim_config

from inspectra.grid import check_reach, plan_grid
from simulator.world import SimLink, SimWorld

FOV = (40, 30)


@pytest.mark.parametrize("w,h", [(20, 15), (40, 30), (41, 31), (100, 70), (160, 100), (280, 190)])
def test_grid_covers_any_board_size(w, h):
    tiles, (rows, cols) = plan_grid(w, h, FOV, .15)
    seen = np.zeros((h, w), bool)
    for t in tiles:
        x0, y0, x1, y1 = t.rect(FOV)
        seen[max(int(np.ceil(y0 - 1e-6)), 0):int(y1 + 1e-6), max(int(np.ceil(x0 - 1e-6)), 0):int(x1 + 1e-6)] = True
    assert seen.all() and len(tiles) == rows * cols


def test_grid_is_a_snake():
    tiles, _ = plan_grid(100, 70, FOV, .15)
    for a, b in zip(tiles, tiles[1:]):
        assert abs(a.row - b.row) + abs(a.col - b.col) == 1


def test_smart_scan_skips_empty_tiles():
    tiles, _ = plan_grid(200, 150, FOV, .15, rois=[(5, 5, 10, 10)])
    assert [t.index for t in tiles if t.inspect] == [0]


@pytest.mark.parametrize("angle", [0, 7, -20])
def test_board_is_measured(angle):
    cfg = sim_config()
    w = SimWorld(cfg, pose=BoardPose(110, 60, angle, 100, 70))
    p = find_board(w.overview(), overview_homography(cfg))
    assert p.width == pytest.approx(100, abs=.8) and p.height == pytest.approx(70, abs=.8) and p.angle_deg == pytest.approx(angle, abs=.4)


def test_empty_bed_is_reported():
    cfg = sim_config()
    img = np.random.default_rng(0).integers(15, 25, (1000, 1500, 3)).astype(np.uint8)
    with pytest.raises(BoardNotFound):
        find_board(img, overview_homography(cfg))


def test_board_outside_travel_is_refused():
    tiles, _ = plan_grid(100, 70, FOV)
    with pytest.raises(ValueError):
        check_reach(tiles, BoardPose(250, 100, 0, 100, 70), (300, 200, 60))


def test_cnc_limits_axes_and_stop():
    cfg = sim_config(machine__settle_s=0)
    link = SimLink(); g = Grbl(link, cfg)
    g.move(10, 20)
    assert link.pos[:2] == [10, 20]
    with pytest.raises(CncError): g.move(-5, 0)
    with pytest.raises(CncError): g.move(0, 0, 5)               # no Z motor yet
    cfg["machine"]["axes"] = ["X", "Y", "Z"]
    g.move(1, 2, 30)
    assert link.pos == [1, 2, 30]
    g.stop()
    with pytest.raises(CncError): g.move(5, 5)


def test_grbl_error_is_not_ignored():
    link = SimLink(); link.replies.append("error:9")
    with pytest.raises(CncError): Grbl(link, sim_config()).command("G1 X1")
