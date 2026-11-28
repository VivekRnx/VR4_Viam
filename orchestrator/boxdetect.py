"""Classical-CV detection of the open shipping box in the overview camera.

Finds the box, its base (the opening the items go into) and the four flaps,
each as a (possibly rotated) rectangle in image pixels, labelled
up / down / left / right relative to the image.

Method (no ML, ~5-15 ms per 640x480 frame):
  1. Cardboard mask: brown in HSV (hue ~0-25, some saturation). The table, robot
     and power strip are white/grey (no saturation); the black items are dark.
  2. Largest cardboard blob = box + open flaps. minAreaRect gives its rotation;
     the frame is rotated so the box is axis-aligned.
  3. Fold lines (flap <-> wall) show up as long straight brightness edges. A
     gradient profile across a central band finds them: top/bottom folds from
     vertical gradients, left/right folds from horizontal gradients. The blob's
     outer border is masked out so it can't be mistaken for a fold.
  4. Base = rectangle between the four folds. Each flap = the cardboard
     between its fold and the blob's outer edge on that side.
  5. Everything is rotated back into the original image coordinates.

Usage:
  python -m orchestrator box --image tests/data/overview_box.png
  python -m orchestrator box                 # live overview-cam frame
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

# HSV thresholds for cardboard (OpenCV: H 0-180, S/V 0-255). Measured on the station's overview-cam.
HUE_MAX = 25
SAT_MIN, SAT_MAX = 35, 200
VAL_MIN, VAL_MAX = 45, 240
MIN_BOX_FRACTION = 0.03     # blob must cover >= 3% of the frame
MIN_FLAP_THICKNESS = 0.03   # flap must stick out >= 3% of the box size to count as open

FLAPS = ("up", "down", "left", "right")


@dataclass
class Region:
    name: str
    found: bool
    polygon: list[list[int]] = field(default_factory=list)  # 4 corners, image pixels
    center: list[int] = field(default_factory=list)
    area_px: int = 0


@dataclass
class BoxDetection:
    found: bool
    angle_deg: float = 0.0
    outline: list[list[int]] = field(default_factory=list)  # whole box + flaps contour (simplified)
    base: Region | None = None
    flaps: dict[str, Region] = field(default_factory=dict)
    note: str = ""
    mode: str = "topdown"            # "topdown" (detected base) or "fixed" (calibrated base)
    occupancy: float = 0.0           # fixed mode: fraction of the base that differs from the empty box
    changed_bbox: list[int] = field(default_factory=list)  # fixed mode: x0,y0,x1,y1 of what's in the base
    rim: Region | None = None        # fixed mode: the box opening
    walls: dict[str, Region] = field(default_factory=dict)  # fixed mode: inner walls (rim -> floor)
    drop_zone: Region | None = None  # fixed mode: safe area of the floor to drop into
    has_reference: bool = False      # fixed mode: occupancy only meaningful with an empty-box reference

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        if not self.found:
            return f"box not found ({self.note})"
        open_flaps = [n for n, r in self.flaps.items() if r.found]
        s = (f"box found ({self.mode}), angle {self.angle_deg:+.1f} deg, base center {self.base.center}, "
             f"flaps: {', '.join(open_flaps) or 'none'}")
        if self.mode == "fixed":
            if self.walls:
                s += f", walls seen: {', '.join(n for n, r in self.walls.items() if r.found) or 'none'}"
            s += f", floor occupancy {self.occupancy:.0%}" if self.has_reference else ", no empty-box reference"
        return s


def cardboard_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    mask = ((h <= HUE_MAX) | (h >= 175)) & (s >= SAT_MIN) & (s <= SAT_MAX) & (v >= VAL_MIN) & (v <= VAL_MAX)
    mask = mask.astype(np.uint8) * 255
    k = max(3, int(0.01 * min(bgr.shape[:2])) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask


def _peaks(profile: np.ndarray, lo: int, hi: int, rel: float = 0.5) -> list[int]:
    """Indices of local maxima in profile[lo:hi] that reach rel * (max in that range)."""
    lo, hi = max(lo, 1), min(hi, len(profile) - 1)
    if hi <= lo:
        return []
    seg = profile[lo:hi]
    thr = rel * float(seg.max())
    if thr <= 0:
        return []
    return [i for i in range(lo, hi)
            if profile[i] >= thr and profile[i] >= profile[i - 1] and profile[i] >= profile[i + 1]]


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    k = max(3, k | 1)
    return np.convolve(x, np.ones(k) / k, mode="same")


def detect_box(bgr: np.ndarray) -> BoxDetection:
    H, W = bgr.shape[:2]
    mask = cardboard_mask(bgr)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return BoxDetection(False, note="no cardboard-colored region")
    blob = max(contours, key=cv2.contourArea)
    if cv2.contourArea(blob) < MIN_BOX_FRACTION * H * W:
        return BoxDetection(False, note="cardboard region too small")

    # --- 1. rotate so the box is axis-aligned --------------------------------------------
    (cx, cy), _, angle = cv2.minAreaRect(blob)
    # OpenCV versions disagree on the angle range ([-90,0) vs (0,90]). A rectangle is the same
    # every 90 deg, so fold into [-45, 45]: the smallest rotation, which keeps "up" pointing up.
    while angle > 45:
        angle -= 90
    while angle < -45:
        angle += 90
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    rot = cv2.warpAffine(bgr, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    blob_mask = np.zeros((H, W), np.uint8)
    cv2.drawContours(blob_mask, [blob], -1, 255, cv2.FILLED)
    rmask = cv2.warpAffine(blob_mask, M, (W, H), flags=cv2.INTER_NEAREST)
    Minv = cv2.invertAffineTransform(M)

    ys, xs = np.nonzero(rmask)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    bw, bh = x1 - x0 + 1, y1 - y0 + 1

    # --- 2. fold lines from gradient profiles -------------------------------------------
    gray = cv2.GaussianBlur(cv2.cvtColor(rot, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    e = max(3, int(0.02 * min(bw, bh)))
    inner = cv2.erode(rmask, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * e + 1, 2 * e + 1)))
    gx[inner == 0] = 0
    gy[inner == 0] = 0

    cxa, cxb = x0 + int(0.3 * bw), x0 + int(0.7 * bw)   # central band
    cya, cyb = y0 + int(0.3 * bh), y0 + int(0.7 * bh)
    prof_y = _smooth(gy[:, cxa:cxb].mean(axis=1), int(0.01 * bh))
    prof_x = _smooth(gx[cya:cyb, :].mean(axis=0), int(0.01 * bw))

    top_c = _peaks(prof_y, y0 + int(0.04 * bh), y0 + int(0.45 * bh))
    bot_c = _peaks(prof_y, y0 + int(0.55 * bh), y0 + int(0.96 * bh))
    lef_c = _peaks(prof_x, x0 + int(0.04 * bw), x0 + int(0.45 * bw))
    rig_c = _peaks(prof_x, x0 + int(0.55 * bw), x0 + int(0.96 * bw))
    # outermost strong edge = the fold (the next one in is the bottom of the inner wall)
    top = min(top_c) if top_c else y0
    bot = max(bot_c) if bot_c else y1
    lef = min(lef_c) if lef_c else x0
    rig = max(rig_c) if rig_c else x1

    def back(x_a: float, y_a: float, x_b: float, y_b: float) -> list[list[int]]:
        pts = np.array([[x_a, y_a], [x_b, y_a], [x_b, y_b], [x_a, y_b]], np.float32).reshape(-1, 1, 2)
        return cv2.transform(pts, Minv).reshape(-1, 2).round().astype(int).tolist()

    def region(name: str, xa: int, ya: int, xb: int, yb: int, found: bool) -> Region:
        poly = back(xa, ya, xb, yb)
        c = np.mean(poly, axis=0).round().astype(int).tolist()
        return Region(name, found, poly, c, int(max(0, xb - xa) * max(0, yb - ya)))

    base = region("base", lef, top, rig, bot, True)

    # --- 3. flaps --------------------------------------------------------------------------
    # For every row (side flaps) or column (up/down flaps) take the outermost cardboard pixel and
    # measure how far it sticks out beyond the fold. Neighbouring flaps overlap at the corners but
    # are separated by a notch where that distance drops, so each flap is the contiguous run,
    # grown from the middle of its side, where it sticks out >= 75% as far as in the middle.
    filled = rmask > 0
    any_row, any_col = filled.any(axis=1), filled.any(axis=0)
    first_x = np.where(any_row, filled.argmax(axis=1), W)                   # leftmost per row
    last_x = np.where(any_row, W - 1 - filled[:, ::-1].argmax(axis=1), -1)  # rightmost per row
    first_y = np.where(any_col, filled.argmax(axis=0), H)                   # topmost per column
    last_y = np.where(any_col, H - 1 - filled[::-1, :].argmax(axis=0), -1)  # bottommost per column

    def grow(out: np.ndarray, center: int, half: int) -> tuple[int, int] | None:
        core = out[max(0, center - half):center + half + 1]
        if core.size == 0 or np.median(core) <= 0:
            return None
        thr = 0.75 * float(np.median(core))
        if out[center] < thr:
            return None
        a = b = center
        while a - 1 >= 0 and out[a - 1] >= thr:
            a -= 1
        while b + 1 < len(out) and out[b + 1] >= thr:
            b += 1
        return a, b

    cy_mid, cx_mid = (top + bot) // 2, (lef + rig) // 2
    hy, hx = max(2, (bot - top) // 5), max(2, (rig - lef) // 5)
    flaps: dict[str, Region] = {}
    for name in FLAPS:
        if name == "right":
            thick, run = x1 - rig, grow((last_x - rig).astype(float), cy_mid, hy)
            box = run and (rig, run[0], int(last_x[run[0]:run[1] + 1].max()), run[1])
        elif name == "left":
            thick, run = lef - x0, grow((lef - first_x).astype(float), cy_mid, hy)
            box = run and (int(first_x[run[0]:run[1] + 1].min()), run[0], lef, run[1])
        elif name == "up":
            thick, run = top - y0, grow((top - first_y).astype(float), cx_mid, hx)
            box = run and (run[0], int(first_y[run[0]:run[1] + 1].min()), run[1], top)
        else:  # down
            thick, run = y1 - bot, grow((last_y - bot).astype(float), cx_mid, hx)
            box = run and (run[0], bot, run[1], int(last_y[run[0]:run[1] + 1].max()))
        min_thick = MIN_FLAP_THICKNESS * (bw if name in ("left", "right") else bh)
        flaps[name] = region(name, *box, True) if box and thick >= min_thick else Region(name, False)

    outline = cv2.approxPolyDP(blob, 0.01 * cv2.arcLength(blob, True), True).reshape(-1, 2).tolist()
    return BoxDetection(True, round(float(angle), 2), outline, base, flaps)


COLORS = {"base": (0, 200, 0), "up": (255, 140, 0), "down": (200, 0, 200), "left": (0, 160, 255), "right": (255, 0, 120)}


def draw(bgr: np.ndarray, det: BoxDetection) -> np.ndarray:
    out = bgr.copy()
    t = max(2, int(0.003 * max(out.shape[:2])))
    fs = 0.5 + 0.0006 * max(out.shape[:2])
    if not det.found:
        cv2.putText(out, f"NO BOX: {det.note}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 255), t)
        return out
    def label(text, at, color, scale=fs, thick=t):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        x, y = int(at[0] - tw // 2), int(at[1] + th // 2)
        cv2.rectangle(out, (x - 3, y - th - 3), (x + tw + 3, y + 4), (255, 255, 255), cv2.FILLED)
        cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)

    # walls: translucent orange bands between rim and floor (fixed mode)
    if det.walls:
        layer = out.copy()
        for r in det.walls.values():
            cv2.fillPoly(layer, [np.array(r.polygon, np.int32)], (0, 140, 255))
        out[:] = cv2.addWeighted(layer, 0.45, out, 0.55, 0)
        cv2.polylines(out, [np.array(det.rim.polygon, np.int32)], True, (0, 110, 230), 1)
        small = fs * 0.55
        for name, r in det.walls.items():
            if r.found:  # edge-on walls (a few px) are shaded but not labelled
                label(f"wall {name}", np.array(r.polygon, np.float32).mean(axis=0), (0, 90, 200), small, 1)

    box_c = np.array(det.rim.center if det.rim else det.base.center, np.float32)
    for r in [f for f in det.flaps.values() if f.found]:
        color = COLORS[r.name]
        cv2.polylines(out, [np.array(r.polygon, np.int32)], True, color, t)
        c = np.array(r.center, np.float32)
        label(f"flap {r.name}", c + (c - box_c) * 0.3, color)  # nudged outward, off the walls
    cv2.polylines(out, [np.array(det.base.polygon, np.int32)], True, COLORS["base"], t)  # floor on top
    if det.drop_zone is not None:
        dz = np.array(det.drop_zone.polygon, np.int32)
        for i in range(4):  # dashed outline
            a, b = dz[i].astype(float), dz[(i + 1) % 4].astype(float)
            for s in np.arange(0, 1, 0.1):
                p0, p1 = a + (b - a) * s, a + (b - a) * min(1, s + 0.05)
                cv2.line(out, tuple(p0.astype(int)), tuple(p1.astype(int)), COLORS["base"], 1)
        cv2.drawMarker(out, tuple(det.drop_zone.center), COLORS["base"], cv2.MARKER_CROSS, 14, 2)
    label("base (floor)" if det.walls else "base", np.array(det.base.center) + [0, -18], COLORS["base"])

    missing = [n for n, r in det.flaps.items() if not r.found]
    if missing:
        cv2.putText(out, "closed/not seen: " + ", ".join(missing), (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 255), t)
    if det.mode == "fixed":
        text = f"on floor: {det.occupancy:.0%}" if det.has_reference else "no empty-box reference yet"
        cv2.putText(out, text, (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (0, 120, 0), t)
        if det.changed_bbox:
            x0, y0, x1, y1 = det.changed_bbox
            cv2.rectangle(out, (x0, y0), (x1, y1), (0, 0, 255), 1)
    return out


# ----------------------------------------------------------------------------------------------
# Fixed-camera mode: the base (box opening) is calibrated once (config/box.yaml); only the flaps
# and what's inside the base are computed per frame.
#
# Why: from an angled camera with the flaps standing up, the "fold lines" the top-down detector
# looks for are weak brown-on-brown edges, while the box FLOOR has strong seams (where its bottom
# flaps meet). The top-down detector took a floor seam for the left fold. With camera and box
# fixed, the opening never changes, so it is measured once instead of guessed every frame.
# ----------------------------------------------------------------------------------------------

FIXED_SAT_MIN = 28          # the front wall reads a bit paler from this angle (S ~35)
MAX_FLAP_BASE_OVERLAP = 0.10  # a flap may overlap the base by at most 10% of its own area
MIN_FLAP_AREA = 0.004       # flap must cover >= 0.4% of the frame to count
CHANGE_DIFF = 28            # grey-level difference vs the empty-box reference that counts as change


@dataclass
class BoxCalibration:
    base: np.ndarray            # (4, 2) floor corners, pixels at frame_size, clockwise from back-left
    frame_size: tuple[int, int]  # (w, h)
    reference: np.ndarray | None = None  # empty-box BGR frame at frame_size
    rim: np.ndarray | None = None        # (4, 2) opening corners; None = same as base (no walls)

    def _scale(self, pts: np.ndarray, w: int, h: int) -> np.ndarray:
        return (pts * [w / self.frame_size[0], h / self.frame_size[1]]).astype(np.float32)

    def scaled_base(self, w: int, h: int) -> np.ndarray:
        return self._scale(self.base, w, h)

    def scaled_rim(self, w: int, h: int) -> np.ndarray:
        return self._scale(self.rim if self.rim is not None else self.base, w, h)


def load_calibration(path=None) -> BoxCalibration | None:
    from pathlib import Path

    import yaml
    path = Path(path) if path else Path(__file__).resolve().parent.parent / "config" / "box.yaml"
    if not path.exists():
        return None
    d = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not d.get("base"):
        return None
    ref = None
    if d.get("reference") and (path.parent / d["reference"]).exists():
        ref = cv2.imread(str(path.parent / d["reference"]))
    rim = np.array(d["rim"], np.float32) if d.get("rim") else None
    return BoxCalibration(np.array(d["base"], np.float32), tuple(d.get("frame_size", (640, 480))), ref, rim)


WALLS = ("back", "right", "front", "left")
MIN_WALL_AREA_PX = 1200  # thinner = seen edge-on from this camera: still a wall, but not "visible"
DROP_INSET = 0.18  # safe drop zone = floor shrunk 18% toward its centre (keeps items off the walls)


def wall_quads(rim: np.ndarray, base: np.ndarray) -> dict[str, np.ndarray]:
    """The 4 inner walls as the bands between each rim edge and the matching floor edge.
    Corners are clockwise from back-left, so edge i runs from corner i to corner i+1."""
    out = {}
    for i, name in enumerate(WALLS):
        j = (i + 1) % 4
        out[name] = np.array([rim[i], rim[j], base[j], base[i]], np.float32)
    return out


def safe_drop_zone(base: np.ndarray, inset: float = DROP_INSET) -> np.ndarray:
    c = base.mean(axis=0)
    return (c + (base - c) * (1 - inset)).astype(np.float32)


MAX_QUAD_SPILL = 0.10  # at most 10% of a fitted flap quad may lie on non-cardboard pixels


def fit_quad(blob: np.ndarray) -> np.ndarray | None:
    """Fit a flap blob (uint8 mask) with a 4-corner polygon that follows its cardboard edges.

    1st choice: OpenCV's best 4-gon around the blob's convex hull (straight edges along the flap's
    sides, robust to small notches). If that spills onto non-cardboard pixels by more than
    MAX_QUAD_SPILL of its area, use a 4-point approximation of the blob's own contour instead -
    its corners lie ON the flap edge, so it can't reach beyond the flap."""
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    candidates = []
    try:
        candidates.append(cv2.approxPolyN(hull, 4, ensure_convex=True).reshape(-1, 2).astype(np.float32))
    except (cv2.error, AttributeError):
        pass
    peri = cv2.arcLength(cnt, True)
    for frac in np.linspace(0.005, 0.1, 40):  # smallest epsilon that gives exactly 4 corners
        ap = cv2.approxPolyDP(cnt, frac * peri, True).reshape(-1, 2)
        if len(ap) == 4:
            candidates.append(ap.astype(np.float32))
            break
    if not candidates:
        x, y, bw, bh = cv2.boundingRect(cnt)
        candidates.append(np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]], np.float32))
    area = blob.sum()
    for quad in candidates:
        m = np.zeros_like(blob)
        cv2.fillPoly(m, [quad.round().astype(np.int32)], 1)
        spill = ((m > 0) & (blob == 0)).sum() / max(1, m.sum())
        if spill <= MAX_QUAD_SPILL and m.sum() >= 0.7 * area:
            return quad
    return candidates[-1]


def _sector_masks(h: int, w: int, base: np.ndarray) -> dict[str, np.ndarray]:
    """Split the image into up/right/down/left sectors around the base, using rays from the
    base centre through its 4 corners (like the 4 trapezoids of a picture frame)."""
    c = base.mean(axis=0)
    yy, xx = np.mgrid[0:h, 0:w]
    ang = np.arctan2(yy - c[1], xx - c[0])
    ca = [np.arctan2(p[1] - c[1], p[0] - c[0]) for p in base]  # TL, TR, BR, BL corner angles

    def between(a0, a1):
        a0, a1 = a0 % (2 * np.pi), a1 % (2 * np.pi)
        a = ang % (2 * np.pi)
        return (a >= a0) & (a < a1) if a0 <= a1 else (a >= a0) | (a < a1)
    return {"up": between(ca[0], ca[1]), "right": between(ca[1], ca[2]),
            "down": between(ca[2], ca[3]), "left": between(ca[3], ca[0])}


def detect_box_fixed(bgr: np.ndarray, cal: BoxCalibration) -> BoxDetection:
    h, w = bgr.shape[:2]
    base = cal.scaled_base(w, h)   # floor
    rim = cal.scaled_rim(w, h)     # opening (== floor when no rim is calibrated)
    base_i, rim_i = base.round().astype(np.int32), rim.round().astype(np.int32)
    base_mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(base_mask, [base_i], 1)
    rim_mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(rim_mask, [rim_i], 1)

    # flaps: cardboard OUTSIDE the rim, connected to the box (touching the rim after a small dilation)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hh, ss, vv = cv2.split(hsv)
    card = (((hh <= HUE_MAX) | (hh >= 175)) & (ss >= FIXED_SAT_MIN) & (ss <= SAT_MAX)
            & (vv >= VAL_MIN) & (vv <= VAL_MAX)).astype(np.uint8)
    card = cv2.morphologyEx(card, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    card = cv2.morphologyEx(card, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    outside = card & (1 - rim_mask)
    near_rim = cv2.dilate(rim_mask, np.ones((9, 9), np.uint8))
    n, lab = cv2.connectedComponents(outside)
    touching = np.unique(lab[(near_rim > 0) & (outside > 0)])
    box_outside = np.isin(lab, touching[touching > 0])

    sectors = _sector_masks(h, w, rim)
    flaps: dict[str, Region] = {}
    for name in FLAPS:
        px = (box_outside & sectors[name]).astype(np.uint8)
        if px.sum() < MIN_FLAP_AREA * h * w:
            flaps[name] = Region(name, False)
            continue
        # the flap = largest blob in its sector; fit it as a trapezoid (4 corners) along its edges
        n_c, lab_c, stats_c, _ = cv2.connectedComponentsWithStats(px)
        blob = (lab_c == 1 + int(np.argmax(stats_c[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        quad = fit_quad(blob)
        if quad is None:
            flaps[name] = Region(name, False)
            continue
        center = quad.mean(axis=0).round().astype(int).tolist()
        flaps[name] = Region(name, True, quad.astype(int).tolist(), center, int(blob.sum()))

    # what's in the base: difference from the empty-box reference (brightness-normalised)
    occupancy, changed_bbox = 0.0, []
    if cal.reference is not None:
        ref = cal.reference if cal.reference.shape[:2] == (h, w) else cv2.resize(cal.reference, (w, h))
        g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.int16)
        r = cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.int16)
        inside = base_mask > 0
        shift = int(np.median(g[inside]) - np.median(r[inside]))  # global lighting change
        diff = (np.abs(g - r - shift) > CHANGE_DIFF).astype(np.uint8) & base_mask
        diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        occupancy = float(diff.sum() / max(1, inside.sum()))
        if diff.any():
            ys, xs = np.nonzero(diff)
            changed_bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

    def reg(name: str, pts: np.ndarray, min_area: int = 0) -> Region:
        p = pts.round().astype(np.int32)
        area = int(abs(cv2.contourArea(p)))
        return Region(name, area > min_area, p.tolist(), p.mean(axis=0).round().astype(int).tolist(), area)

    top = base[1] - base[0]
    angle = float(np.degrees(np.arctan2(top[1], top[0])))
    base_region = reg("base", base)
    rim_region = reg("rim", rim)
    # a wall seen nearly edge-on (a few px) is reported but marked not-visible
    walls = {n: reg(f"wall {n}", q, min_area=MIN_WALL_AREA_PX) for n, q in wall_quads(rim, base).items()} \
        if cal.rim is not None else {}
    drop = reg("drop zone", safe_drop_zone(base))
    outline = cv2.convexHull(np.vstack([rim_i] + [np.array(f.polygon) for f in flaps.values() if f.found]
                                       ).astype(np.int32)).reshape(-1, 2).tolist()
    return BoxDetection(True, round(angle, 2), outline, base_region, flaps, mode="fixed",
                        occupancy=round(occupancy, 4), changed_bbox=changed_bbox, rim=rim_region,
                        walls=walls, drop_zone=drop, has_reference=cal.reference is not None)


def point_on_base(det: BoxDetection, xy, margin_px: int = 0) -> bool:
    """True if image point xy is on the floor (at least margin_px inside it), i.e. not on a wall."""
    poly = np.array(det.base.polygon, np.float32)
    return cv2.pointPolygonTest(poly, (float(xy[0]), float(xy[1])), True) >= margin_px


def mask_on_base(det: BoxDetection, mask: np.ndarray) -> float:
    """Fraction of an object's mask (e.g. from SAM 3 on overview-cam) that lies on the floor."""
    base = np.zeros(mask.shape[:2], np.uint8)
    cv2.fillPoly(base, [np.array(det.base.polygon, np.int32)], 1)
    m = mask.astype(bool)
    return float((m & (base > 0)).sum() / max(1, m.sum()))


def detect(bgr: np.ndarray, cal: BoxCalibration | None = None, use_calibration: bool = True) -> BoxDetection:
    """Calibrated fixed-base detection when config/box.yaml exists, else the top-down detector."""
    if use_calibration:
        cal = cal or load_calibration()
        if cal is not None:
            return detect_box_fixed(bgr, cal)
    return detect_box(bgr)


def detect_bytes(data: bytes, use_calibration: bool = True) -> tuple[BoxDetection, np.ndarray]:
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("could not decode image")
    return detect(bgr, use_calibration=use_calibration), bgr
