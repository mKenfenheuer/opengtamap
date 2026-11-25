"""Trace-along: a line that follows a road on the poster between clicked points.

Used by server.py for POST /api/trace. Needs numpy, scipy, scikit-image and
opencv-python-headless, which the rest of the editor does not; without them
the endpoint answers 501 and the editor keeps the clicked points as drawn.

The person drawing decides the topology (which lane, which ramp, where it
starts and ends); this module only makes the line exact. Between each pair of
clicks it finds the cheapest path over a cost raster in which road pixels are
cheap, the middle of a road is cheapest, and everything else is expensive:
the thin grey separators between parallel lanes cost about thirty times a lane
pixel, so a path stays in the lane it started in unless the clicks say
otherwise. The pixel path is then smoothed with a spline and pinned exactly
to the clicked points, which keeps a snap to a neighbouring road intact.
"""
import json, os, threading
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
_lock = threading.Lock()
_cost = None
_crs = None


def _load():
    global _cost, _crs
    with _lock:
        if _cost is not None:
            return
        import cv2
        _crs = json.load(open(os.path.join(ROOT, 'data', 'crs.json')))
        clean = os.path.join(ROOT, 'build', 'poster-clean.jpg')
        src = clean if os.path.exists(clean) else os.path.join(ROOT, 'source', _crs['poster_file'])
        img = cv2.imread(src)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        s = hsv[..., 1].astype(np.float32); v = hsv[..., 2].astype(np.float32)
        # 1 for the poster's white and pale blue-grey roads, 0 for anything coloured
        road = np.clip((v - 170) / 60, 0, 1) * np.clip((75 - s) / 50, 0, 1)
        dist = cv2.distanceTransform((road > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        cost = 1 + 60 * (1 - road) ** 2 + 4 / (1 + dist)
        _cost = cost.astype(np.float32)


def _to_px(lon, lat):
    D = _crs['degrees_per_poster_px']; cx, cy = _crs['poster_origin_px']
    return lon / D + cx, cy - lat / D


def _to_ll(x, y):
    D = _crs['degrees_per_poster_px']; cx, cy = _crs['poster_origin_px']
    return [round((x - cx) * D, 7), round((cy - y) * D, 7)]


def _segment(a, b, pad=60):
    from skimage.graph import route_through_array
    H, W = _cost.shape
    x0 = int(max(0, min(a[0], b[0]) - pad)); x1 = int(min(W - 1, max(a[0], b[0]) + pad))
    y0 = int(max(0, min(a[1], b[1]) - pad)); y1 = int(min(H - 1, max(a[1], b[1]) + pad))
    win = _cost[y0:y1 + 1, x0:x1 + 1]
    start = (int(round(a[1])) - y0, int(round(a[0])) - x0)
    end = (int(round(b[1])) - y0, int(round(b[0])) - x0)
    path, total = route_through_array(win, start, end, fully_connected=True, geometric=True)
    pts = np.array([[c + x0, r + y0] for r, c in path], float)
    return pts, total / max(1.0, len(path))


def _smooth(pts, a, b):
    from scipy.interpolate import splprep, splev
    q = pts[1:-1]
    trim = min(4, max(0, (len(q) - 8) // 4))
    if trim:
        q = q[trim:-trim]
    if len(q) < 6:
        return np.vstack([a, q, b]) if len(q) else np.vstack([a, b])
    q = q[np.r_[True, np.any(np.diff(q, axis=0) != 0, axis=1)]]
    try:
        tck, _ = splprep([q[:, 0], q[:, 1]], s=len(q) * 1.0, k=3)
        n = max(4, int(np.sum(np.linalg.norm(np.diff(q, axis=0), axis=1)) / 4))
        xs, ys = splev(np.linspace(0, 1, n), tck)
        body = np.column_stack([xs, ys])
    except Exception:
        body = q
    return np.vstack([a, body, b])


def trace(points):
    """points: [[lon, lat], ...] as clicked. Returns {'coordinates': [...], 'offroad': bool}."""
    _load()
    px = [np.array(_to_px(*p)) for p in points]
    out = [px[0]]
    worst = 0.0
    for a, b in zip(px, px[1:]):
        pts, mean_cost = _segment(a, b)
        worst = max(worst, mean_cost)
        out.extend(_smooth(pts, a, b)[1:])
    line = np.array(out)
    # drop points closer than a quarter pixel to the straight line through
    # their neighbours: curves keep their points, straights lose them
    keep = [0]
    for i in range(1, len(line) - 1):
        p0, p1, p2 = line[keep[-1]], line[i], line[i + 1]
        u, w = p2 - p0, p0 - p1
        d = abs(u[0] * w[1] - u[1] * w[0]) / (np.linalg.norm(u) + 1e-9)
        if d > 0.25:
            keep.append(i)
    keep.append(len(line) - 1)
    # mean cost per step near 1-3 means the path ran on road; far above it, the
    # clicks were not on a road the poster draws, and the editor says so
    return {'coordinates': [_to_ll(*line[i]) for i in keep], 'offroad': worst > 12}
