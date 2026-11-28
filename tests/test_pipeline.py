"""Offline tests for the pick pipeline and box detection (no robot, no API)."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from orchestrator.boxdetect import detect_box
from orchestrator.config import load_pose

DATA = Path(__file__).parent / "data"


# ---------------- box detection ----------------

@pytest.fixture(scope="module")
def box_frame():
    return cv2.imread(str(DATA / "overview_box.png"))


def _center(r):
    return np.array(r.center)


def test_box_and_all_flaps_found(box_frame):
    d = detect_box(box_frame)
    assert d.found and abs(d.angle_deg) < 5
    assert all(r.found for r in d.flaps.values())
    # base inside the box opening seen in the sample frame (hand-measured ~x260-830, y275-800)
    xs = [p[0] for p in d.base.polygon]; ys = [p[1] for p in d.base.polygon]
    assert 230 < min(xs) < 290 and 800 < max(xs) < 860
    assert 250 < min(ys) < 310 and 770 < max(ys) < 830


def test_flap_labels_are_on_the_right_sides(box_frame):
    d = detect_box(box_frame)
    b = _center(d.base)
    assert _center(d.flaps["up"])[1] < b[1] and _center(d.flaps["down"])[1] > b[1]
    assert _center(d.flaps["left"])[0] < b[0] and _center(d.flaps["right"])[0] > b[0]


def test_right_flap_stops_at_corner_notch(box_frame):
    # the top flap overlaps the right side in rows ~166-270; the right flap starts after the notch
    d = detect_box(box_frame)
    assert min(p[1] for p in d.flaps["right"].polygon) > 250


@pytest.mark.parametrize("scale,angle", [(0.514, 0), (1.0, 10), (1.0, -10)])
def test_box_robust_to_resolution_and_rotation(box_frame, scale, angle):
    img = cv2.resize(box_frame, None, fx=scale, fy=scale)
    h, w = img.shape[:2]
    img = cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0), (w, h),
                         borderValue=(235, 235, 235))
    d = detect_box(img)
    assert d.found and sum(r.found for r in d.flaps.values()) >= 3
    assert abs(abs(d.angle_deg) - abs(angle)) < 3


def test_no_box_in_blank_frame():
    assert not detect_box(np.full((480, 640, 3), 230, np.uint8)).found


# ---------------- box detection, fixed camera (calibrated base) ----------------

@pytest.fixture(scope="module")
def fixed():
    """Earlier calibration (camera position v2) kept as a fixture: it has an empty-box reference."""
    from orchestrator.boxdetect import load_calibration
    cal = load_calibration(DATA / "box_v2.yaml")
    assert cal is not None and cal.reference is not None, "tests/data/box_v2.yaml + reference missing"
    return cal


# ---- current calibration (config/box.yaml, camera position v3): rim, floor, walls, drop zone ----

@pytest.fixture(scope="module")
def v3():
    from orchestrator.boxdetect import detect, load_calibration
    cal = load_calibration()
    assert cal is not None and cal.rim is not None, "config/box.yaml needs rim + base"
    return detect(cv2.imread(str(DATA / "overview_v3.jpg")), cal), cal


def test_v3_floor_is_inside_rim_and_walls_between(v3):
    d, cal = v3
    rim = np.array(d.rim.polygon, np.float32)
    for p in d.base.polygon:  # every floor corner inside (or on) the rim
        assert cv2.pointPolygonTest(rim, (float(p[0]), float(p[1])), False) >= 0
    assert set(d.walls) == {"back", "right", "front", "left"}
    assert d.walls["back"].found and d.walls["right"].found  # the faces visible from this camera
    floor_area, rim_area = d.base.area_px, d.rim.area_px
    walls_area = sum(w.area_px for w in d.walls.values())
    assert abs(rim_area - floor_area - walls_area) < 0.03 * rim_area  # walls fill rim minus floor


def test_v3_all_flaps_outside_rim(v3):
    d, _ = v3
    rim = np.zeros((480, 640), np.uint8)
    cv2.fillPoly(rim, [np.array(d.rim.polygon, np.int32)], 1)
    for name, r in d.flaps.items():
        assert r.found, name
        m = np.zeros_like(rim)
        cv2.fillPoly(m, [np.array(r.polygon, np.int32)], 1)
        assert (m & rim).sum() <= 0.10 * m.sum() + 1, f"flap {name} overlaps the opening"


def test_v3_drop_zone_and_floor_checks(v3):
    from orchestrator.boxdetect import mask_on_base, point_on_base
    d, _ = v3
    dz = np.array(d.drop_zone.polygon, np.float32)
    floor = np.array(d.base.polygon, np.float32)
    for p in dz:
        assert cv2.pointPolygonTest(floor, (float(p[0]), float(p[1])), True) >= 10  # well inside floor
    assert point_on_base(d, d.drop_zone.center, margin_px=20)
    assert point_on_base(d, (470, 240))          # the ball, on the floor
    assert not point_on_base(d, (400, 172))      # on the back wall
    assert not point_on_base(d, (400, 380))      # on the front flap, outside the box
    on_wall = np.zeros((480, 640), bool)
    on_wall[165:185, 350:450] = True            # a mask lying on the back wall
    assert mask_on_base(d, on_wall) < 0.2


def test_fixed_base_is_the_calibrated_opening(fixed):
    from orchestrator.boxdetect import detect_box_fixed
    d = detect_box_fixed(fixed.reference, fixed)
    assert d.found and d.mode == "fixed"
    assert np.allclose(np.array(d.base.polygon), fixed.base, atol=1)
    assert d.occupancy < 0.01  # empty box vs its own reference


def test_fixed_flaps_on_the_right_sides_and_outside_base(fixed):
    from orchestrator.boxdetect import detect_box_fixed
    d = detect_box_fixed(fixed.reference, fixed)
    b = np.array(d.base.center)
    for name in ("up", "left", "right"):
        assert d.flaps[name].found, name
    assert d.flaps["up"].center[1] < b[1]
    assert d.flaps["left"].center[0] < b[0] and d.flaps["right"].center[0] > b[0]
    base = np.zeros(fixed.reference.shape[:2], np.uint8)
    cv2.fillPoly(base, [np.array(d.base.polygon, np.int32)], 1)
    for r in d.flaps.values():
        if r.found:
            m = np.zeros_like(base)
            cv2.fillPoly(m, [np.array(r.polygon, np.int32)], 1)
            assert (m & base).sum() <= 0.10 * m.sum() + 1, f"{r.name} overlaps the base too much"


def test_fixed_detects_object_in_base(fixed):
    from orchestrator.boxdetect import detect_box_fixed
    im = fixed.reference.copy()
    cv2.circle(im, (470, 360), 28, (25, 25, 25), -1)
    d = detect_box_fixed(im, fixed)
    assert d.occupancy > 0.03
    x0, y0, x1, y1 = d.changed_bbox
    assert x0 <= 470 <= x1 and y0 <= 360 <= y1


def test_fixed_ignores_global_lighting_change(fixed):
    from orchestrator.boxdetect import detect_box_fixed
    brighter = cv2.convertScaleAbs(fixed.reference, alpha=1.0, beta=18)
    assert detect_box_fixed(brighter, fixed).occupancy < 0.03


# ---------------- poses ----------------

def test_pose_alias_and_placeholder(tmp_path):
    f = tmp_path / "poses.yaml"
    f.write_text("home: null\ncheckpoint: home\n")
    assert load_pose("home", f) is None and load_pose("checkpoint", f) is None
    f.write_text("home: [1, 2, 3, 4, 5, 6]\ncheckpoint: home\n")
    assert load_pose("checkpoint", f) == [1, 2, 3, 4, 5, 6]


def test_repo_poses_file_is_valid():
    load_pose("home"); load_pose("checkpoint")  # placeholder or 6 joints, never an error


# ---------------- pipeline ----------------
# The pick-only pipeline (wrist-camera "gone from the table" check, stop before placing) was replaced by
# the full pack mission: see tests/test_stage_agent.py.


def test_pick_pipeline_is_a_compatibility_shim_for_the_pack_mission():
    from orchestrator.pipeline import PickPipeline
    assert hasattr(PickPipeline, "run") and hasattr(PickPipeline, "find_box")
