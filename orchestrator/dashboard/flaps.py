"""Read-only, local overview-camera flap outlines. Hidden flaps stay unknown.

This uses the existing fixed-box image calibration, not an inferred 3D pose.
It never changes the lid controller's configured flap assumptions.
"""
import base64

import cv2
import numpy as np

from ..boxdetect import FLAPS, detect_bytes, load_calibration


def track_frame(data: bytes) -> dict:
    cal = load_calibration()
    if cal is None or cal.rim is None:
        raise ValueError("Overview box calibration missing: config/box.yaml needs rim and base corners")
    detection, image = detect_bytes(data)
    if image is None:
        raise ValueError("Could not decode overview image")
    # Colour segmentation is an estimate: a hidden flap or a cardboard-coloured
    # occluder cannot establish a closed state from one overview frame.
    regions = {}
    for name in FLAPS:
        region = detection.flaps.get(name)
        visible = bool(region and region.found and len(region.polygon) == 4)
        regions[name] = {"state": "candidate" if visible else "unknown",
                         "polygon": region.polygon if visible else []}
        if visible:
            pts = np.array(region.polygon, np.int32)
            cv2.polylines(image, [pts], True, (0, 255, 230), 2, cv2.LINE_AA)
            at = tuple(np.mean(pts, axis=0).astype(int))
            label = name + " flap?"
            cv2.putText(image, label, at, cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(image, label, at, cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 230), 1, cv2.LINE_AA)
    ok, jpg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("Could not encode tracked overview image")
    return {"image": "data:image/jpeg;base64," + base64.b64encode(jpg).decode('ascii'),
            "flaps": regions, "calibration": "config/box.yaml",
            "note": "Image estimates; not seen means unknown. Recalibrate if the box or camera moves."}
