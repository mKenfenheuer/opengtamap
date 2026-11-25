#!/usr/bin/env python3
"""Training tiles: real OpenStreetMap data drawn in the style of the GTA VI map.

    python3 ml/make_tiles.py build/ml/miami.pkl build/ml/tiles [--count 6000] [--preview 12]

Every tile is 256 x 256 m at 0.5 m per pixel (512 px), the scale of GTADB
level 6. The picture imitates the GTA map: light grey streets on mid-grey
ground with rounded block corners, cream motorways with white edges,
blue-grey buildings, turquoise water, two greens, sand. Its answer is the
road network the picture shows, as OSM has it: every drivable road as a line
in pixel coordinates with its class, simplified to 1.5 px. A model trained
on these pairs learns to read the road network off the GTA map.

Written per tile: NNNNN.jpg and NNNNN.json ({"roads": [{"c": class, "p": [[x, y], ...]}]}).
"""
import argparse, json, math, os, pickle, random
from collections import defaultdict
import cv2, numpy as np

PX = 2.0                      # pixels per metre
SIZE = 512
M = SIZE / PX                 # 256 m

GROUND = (168, 160, 152)      # BGR
ROAD = (216, 208, 208)
BUILD = (190, 168, 150)
BUILD_LINE = (165, 140, 122)
WATER = (176, 152, 72)
SAND = (144, 176, 192)
GREEN = (128, 144, 104)
GREEN_DARK = (120, 136, 96)
CREAM = (192, 222, 232)
WHITE = (236, 238, 238)
RAIL = (214, 196, 176)
RAIL_LINE = (170, 150, 130)

# road surface width in metres (both directions; a dual carriageway is two ways in OSM)
WIDTH = {'motorway': 11, 'motorway_link': 7.5, 'trunk': 12, 'trunk_link': 7.5, 'primary': 14, 'primary_link': 8,
         'secondary': 13, 'secondary_link': 8, 'tertiary': 12, 'tertiary_link': 8, 'residential': 10.5,
         'unclassified': 10, 'living_street': 9, 'road': 9, 'service': 7, 'pedestrian': 8, 'track': 5}
CLASS = {'motorway': 'motorway', 'motorway_link': 'motorway_link', 'trunk': 'trunk', 'trunk_link': 'trunk_link',
         'primary': 'primary', 'primary_link': 'primary', 'secondary': 'secondary', 'secondary_link': 'secondary',
         'tertiary': 'tertiary', 'tertiary_link': 'tertiary', 'residential': 'residential', 'unclassified': 'unclassified',
         'living_street': 'residential', 'road': 'unclassified', 'service': 'service'}


def index(features, cell=256.0):
    grid = defaultdict(list)
    for i, f in enumerate(features):
        pts = f[3] if f[2] is not None else f[3][0]
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        for gx in range(int(min(xs) // cell), int(max(xs) // cell) + 1):
            for gy in range(int(min(ys) // cell), int(max(ys) // cell) + 1):
                grid[(gx, gy)].append(i)
    return grid


def dp(pts, tol):
    pts = np.asarray(pts, float)
    if len(pts) < 3: return pts
    keep = np.zeros(len(pts), bool); keep[0] = keep[-1] = True; st = [(0, len(pts) - 1)]
    while st:
        a, b = st.pop()
        if b <= a + 1: continue
        d = pts[b] - pts[a]; L = np.hypot(*d)
        seg = pts[a + 1:b]
        dist = np.hypot(*(seg - pts[a]).T) if L < 1e-9 else np.abs((seg[:, 0] - pts[a, 0]) * d[1] - (seg[:, 1] - pts[a, 1]) * d[0]) / L
        k = int(np.argmax(dist))
        if dist[k] > tol: keep[a + 1 + k] = True; st += [(a, a + 1 + k), (a + 1 + k, b)]
    return pts[keep]


def clip_line(pts, lo=-0.5, hi=SIZE - 0.5):
    """Cuts a polyline at the tile edge; returns the pieces inside."""
    from shapely.geometry import LineString, box
    g = LineString(pts).intersection(box(lo, lo, hi, hi))
    parts = getattr(g, 'geoms', [g])
    return [np.array(p.coords) for p in parts if p.geom_type == 'LineString' and p.length > 3]


def render(feats, x0, y0, rng):
    """One tile with its upper-left corner at local metres (x0, y0 + M)."""
    def P(pts):
        a = np.asarray(pts, float)
        return np.column_stack([(a[:, 0] - x0) * PX, (y0 + M - a[:, 1]) * PX])
    img = np.zeros((SIZE, SIZE, 3), np.uint8); img[:] = GROUND
    def jitter(c, s=6):
        # brightness only: the GTA map's colours vary in lightness, not in hue
        o = int(rng.integers(-s, s + 1))
        return tuple(int(np.clip(v + o + rng.integers(-1, 2), 0, 255)) for v in c)

    # land and sea from the coastline: land lies on the left of its direction
    coast = [P(f[3]) for f in feats if f[0] == 'coastline']
    if coast:
        barrier = np.zeros((SIZE, SIZE), np.uint8)
        for c in coast: cv2.polylines(barrier, [np.round(c).astype(np.int32)], False, 1, 2)
        n, lab = cv2.connectedComponents((1 - barrier).astype(np.uint8), connectivity=4)
        votes = np.zeros((n, 2))
        for c in coast:
            for k in range(len(c) - 1):
                d = c[k + 1] - c[k]; L = np.hypot(*d)
                if L < 1: continue
                m = (c[k] + c[k + 1]) / 2; nrm = np.array([-d[1], d[0]]) / L     # right of the direction (image y points down)
                for side, sgn in ((0, 1), (1, -1)):                              # 0: right = sea, 1: left = land
                    q = np.round(m + sgn * nrm * 4).astype(int)
                    if 0 <= q[0] < SIZE and 0 <= q[1] < SIZE: votes[lab[q[1], q[0]], side] += 1
        sea = np.zeros(n, bool)
        for i in range(1, n): sea[i] = votes[i, 0] > votes[i, 1]
        img[sea[lab]] = jitter(WATER, 4)
        img[(barrier > 0) & np.isin(lab, np.flatnonzero(sea))] = WATER
    # areas
    for kind, col in (('grass', GREEN), ('wood', GREEN_DARK), ('sand', SAND), ('water', WATER)):
        c_ = jitter(col, 5)
        for f in feats:
            if f[0] == kind and f[2] is not None and len(f[3]) >= 3 and f[2][0] == f[2][-1]:
                cv2.fillPoly(img, [np.round(P(f[3])).astype(np.int32)], c_, cv2.LINE_AA)
            elif f[0] == kind + '_mp':
                ring, holes = f[3]
                cv2.fillPoly(img, [np.round(P(ring)).astype(np.int32)], c_, cv2.LINE_AA)
                for h in holes: cv2.fillPoly(img, [np.round(P(h)).astype(np.int32)], GROUND, cv2.LINE_AA)
    for f in feats:
        if f[0] == 'waterway': cv2.polylines(img, [np.round(P(f[3])).astype(np.int32)], False, WATER, int(16 * PX), cv2.LINE_AA)

    # streets: one light surface, then closed so block corners come out round
    scale = rng.uniform(0.85, 1.2)
    roads = [f for f in feats if f[0] == 'road' and f[1].get('tunnel') not in ('yes', 'culvert')]
    street = np.zeros((SIZE, SIZE), np.uint8)
    for f in roads:
        hw = f[1].get('highway')
        if hw in ('motorway', 'motorway_link'): continue
        w = max(2, int(round(WIDTH.get(hw, 8) * scale * PX)))
        cv2.polylines(street, [np.round(P(f[3])).astype(np.int32)], False, 255, w, cv2.LINE_AA)
    r = int(rng.integers(8, 16))
    street = cv2.morphologyEx(street, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    road_col = np.array(jitter(ROAD, 5), np.float32)
    a = (street.astype(np.float32) / 255)[..., None]
    img = (img * (1 - a) + road_col * a).astype(np.uint8)

    # buildings, over the ground and under the motorways
    for f in feats:
        if f[0] not in ('building', 'building_mp'): continue
        ring = f[3] if f[0] == 'building' else f[3][0]
        if len(ring) < 3: continue
        pts = np.round(P(ring)).astype(np.int32)
        col = jitter(BUILD, 12)
        cv2.fillPoly(img, [pts], col, cv2.LINE_AA)
        cv2.polylines(img, [pts], True, jitter(BUILD_LINE, 8), 1, cv2.LINE_AA)
        if rng.random() < 0.35 and cv2.contourArea(pts) > 400:          # a roof detail
            x, y, w, h = cv2.boundingRect(pts)
            cx, cy = x + w // 2, y + h // 2; dw, dh = max(2, w // 5), max(2, h // 5)
            cv2.rectangle(img, (cx - dw, cy - dh), (cx + dw, cy + dh), tuple(min(255, v + 18) for v in col), -1)

    # railways (elevated, light blue bands), then motorways on top, bridges last
    for f in feats:
        if f[0] == 'rail':
            p = np.round(P(f[3])).astype(np.int32)
            cv2.polylines(img, [p], False, RAIL_LINE, int(9 * PX), cv2.LINE_AA)
            cv2.polylines(img, [p], False, RAIL, int(7 * PX), cv2.LINE_AA)
    mw = sorted([f for f in roads if f[1].get('highway') in ('motorway', 'motorway_link', 'trunk', 'trunk_link') and
                 (f[1].get('highway', '').startswith('motorway') or f[1].get('bridge') == 'yes')],
                key=lambda f: int(f[1].get('layer', '0')) if str(f[1].get('layer', '0')).lstrip('-').isdigit() else 0)
    for f in mw:
        hw = f[1]['highway']; w = WIDTH.get(hw, 9) * scale
        p = np.round(P(f[3])).astype(np.int32)
        if hw.startswith('motorway'):
            cv2.polylines(img, [p], False, WHITE, int((w + 3) * PX), cv2.LINE_AA)
            cv2.polylines(img, [p], False, jitter(CREAM, 4), int(w * PX), cv2.LINE_AA)
            if hw == 'motorway':
                cv2.polylines(img, [p], False, tuple(v - 14 for v in CREAM), 1, cv2.LINE_AA)
        else:                                                              # a trunk bridge: like a street on a deck
            cv2.polylines(img, [p], False, WHITE, int((w + 2) * PX), cv2.LINE_AA)
            cv2.polylines(img, [p], False, ROAD, int(w * PX), cv2.LINE_AA)
    # an icon now and then, as the GTA map has (helipads, shops)
    for _ in range(rng.integers(0, 3)):
        c = (int(rng.integers(30, SIZE - 30)), int(rng.integers(30, SIZE - 30)))
        cv2.circle(img, c, 14, (240, 240, 240), 2, cv2.LINE_AA)
        cv2.putText(img, 'H', (c[0] - 7, c[1] + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 2, cv2.LINE_AA)
    # the GTA tiles are smooth and JPEG-compressed
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 0.9))
    q = int(rng.integers(70, 92))
    img = cv2.imdecode(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)

    # the answer
    out = []
    for f in roads:
        hw = f[1].get('highway')
        if hw not in CLASS: continue
        for piece in clip_line(P(f[3])):
            s = dp(piece, 1.5)
            pts = [[int(round(x)), int(round(y))] for x, y in s]
            pts = [p for k, p in enumerate(pts) if k == 0 or p != pts[k - 1]]
            if len(pts) >= 2: out.append({'c': CLASS[hw], 'p': pts})
    return img, out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('pkl'); ap.add_argument('out')
    ap.add_argument('--count', type=int, default=6000)
    ap.add_argument('--preview', type=int, default=0, help='also write a picture with the answer drawn on N tiles')
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()
    d = pickle.load(open(a.pkl, 'rb'))
    feats = d['features']; grid = index(feats)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    cells = [c for c, v in grid.items() if sum(1 for i in v if feats[i][0] == 'road') >= 3]
    # interchanges are the hard case: cells with motorways or trunk roads count three times
    big = [c for c in cells if any(feats[i][0] == 'road' and feats[i][1].get('highway', '').startswith(('motorway', 'trunk')) for i in grid[c])]
    cells = cells + big + big
    rng.shuffle(cells)
    done = 0
    for gx, gy in cells:
        if done >= a.count: break
        x0 = gx * 256.0 + rng.uniform(0, 256) - 128; y0 = gy * 256.0 + rng.uniform(0, 256) - 128
        near = set()
        for cx in range(int(x0 // 256) - 1, int((x0 + M) // 256) + 2):
            for cy in range(int(y0 // 256) - 1, int((y0 + M) // 256) + 2):
                near.update(grid.get((cx, cy), []))
        tile_feats = [feats[i] for i in sorted(near)]
        img, roads = render(tile_feats, x0, y0, rng)
        if len(roads) < 3: continue
        name = f'{done:05d}'
        cv2.imwrite(f'{a.out}/{name}.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        json.dump({'roads': roads}, open(f'{a.out}/{name}.json', 'w'), separators=(',', ':'))
        if done < a.preview:
            v = img.copy()
            for r in roads:
                cv2.polylines(v, [np.array(r['p'], np.int32)], False, (0, 0, 230), 2, cv2.LINE_AA)
                for p in r['p']: cv2.circle(v, tuple(p), 3, (0, 120, 0), -1)
            cv2.imwrite(f'{a.out}/preview_{name}.jpg', np.hstack([img, v]))
        done += 1
    print(f'{done} tiles -> {a.out}')
