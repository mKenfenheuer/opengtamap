#!/usr/bin/env python3
"""Turns the surface model's output into polygons with OSM tags.

    python3 ml/area_vectorize.py CLS.png EDGE.png OUT.geojson --origin X0,Y1 [--draw IMG.png OUT.jpg]

CLS.png and EDGE.png come from ml/area_infer.py; X0,Y1 are the in-game metres
of the picture's upper-left corner (0.5 m per pixel).

Surfaces: every class but ground, road and rail becomes polygons with holes,
traced on the class mask after specks under 50 m^2 are removed and gaps
under 1 m are closed; outlines are simplified to 0.5 m.

    water    natural=water
    park     landuse=grass          (light green: parks in town, meadows outside)
    natural  natural=scrub          (the dark green countryside and woods)
    sand     natural=beach where it touches water, natural=sand elsewhere
    paved    highway=pedestrian + area=yes   (squares and plazas)

Buildings: the building mask with the predicted edges cut out falls apart into
one piece per building; each piece grows back by the width of the cut (but
never into another piece or out of the building mask), is traced and
simplified to 0.5 m. Pieces under 8 m^2 are dropped. building=yes.
"""
import argparse, json
import cv2, numpy as np

PX = 2.0
M = 111320.0
C_GROUND, C_WATER, C_PARK, C_NATURAL, C_SAND, C_PAVED, C_BUILDING, C_ROAD, C_RAIL = range(9)
SURFACES = {C_WATER: {'natural': 'water'}, C_PARK: {'landuse': 'grass'}, C_NATURAL: {'natural': 'scrub'},
            C_SAND: {'natural': 'sand'}, C_PAVED: {'highway': 'pedestrian', 'area': 'yes'}}


def polygons(mask, min_px, eps=1.0):
    """Outer rings with their holes, in pixel (x, y)."""
    cs, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    if hier is None: return out
    hier = hier[0]
    for i, c in enumerate(cs):
        if hier[i][3] != -1: continue                    # a hole, handled with its parent
        if cv2.contourArea(c) < min_px: continue
        ring = cv2.approxPolyDP(c, eps, True)[:, 0]
        if len(ring) < 3: continue
        holes = []
        j = hier[i][2]
        while j != -1:
            if cv2.contourArea(cs[j]) >= min_px:
                h = cv2.approxPolyDP(cs[j], eps, True)[:, 0]
                if len(h) >= 3: holes.append(h)
            j = hier[j][0]
        out.append((ring, holes))
    return out


def buildings(cls, edge, min_px=32):
    b = cls == C_BUILDING
    core = b & (edge < 128)
    n, lab = cv2.connectedComponents(core.astype(np.uint8), connectivity=4)
    # grow every piece back into the cut, one pixel at a time, inside the building mask
    for _ in range(3):
        grown = cv2.dilate(lab.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32)
        free = b & (lab == 0) & (grown > 0)
        lab[free] = grown[free]
    out = []
    for i in range(1, n):
        m = lab == i
        if m.sum() < min_px: continue
        for ring, holes in polygons(m, min_px, eps=1.0):
            out.append((ring, holes))
    return out


def to_world(ring, x0, y1):
    return [[round((x0 + x / PX) / M, 9), round((y1 - y / PX) / M, 9)] for x, y in list(ring) + [ring[0]]]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cls'); ap.add_argument('edge'); ap.add_argument('out')
    ap.add_argument('--origin', required=True); ap.add_argument('--draw', nargs=2)
    a = ap.parse_args()
    x0, y1 = (float(v) for v in a.origin.split(','))
    cls = cv2.imread(a.cls, cv2.IMREAD_GRAYSCALE); edge = cv2.imread(a.edge, cv2.IMREAD_GRAYSCALE)
    feats, drawn = [], []
    water = cls == C_WATER
    for c, tags in SURFACES.items():
        m = (cls == c).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        for ring, holes in polygons(m, min_px=200):
            t = dict(tags)
            if c == C_SAND:
                rm = np.zeros_like(m); cv2.fillPoly(rm, [ring.astype(np.int32)], 1)
                if (cv2.dilate(rm, np.ones((9, 9), np.uint8)).astype(bool) & water).any(): t = {'natural': 'beach'}
            feats.append({'type': 'Feature', 'properties': t,
                          'geometry': {'type': 'Polygon', 'coordinates': [to_world(ring, x0, y1)] + [to_world(h, x0, y1) for h in holes]}})
            drawn.append((c, ring, holes))
    bl = buildings(cls, edge)
    for ring, holes in bl:
        feats.append({'type': 'Feature', 'properties': {'building': 'yes'},
                      'geometry': {'type': 'Polygon', 'coordinates': [to_world(ring, x0, y1)] + [to_world(h, x0, y1) for h in holes]}})
        drawn.append((C_BUILDING, ring, holes))
    json.dump({'type': 'FeatureCollection', 'features': feats}, open(a.out, 'w'))
    from collections import Counter
    print(len(feats), 'polygons:', dict(Counter(json.dumps(f['properties'], sort_keys=True) for f in feats)))
    if a.draw:
        img = cv2.imread(a.draw[0]); rng = np.random.default_rng(1)
        col = {C_WATER: (255, 120, 0), C_PARK: (0, 200, 0), C_NATURAL: (0, 120, 0), C_SAND: (0, 200, 255), C_PAVED: (200, 200, 200)}
        for c, ring, holes in drawn:
            colr = tuple(int(v) for v in rng.integers(0, 255, 3)) if c == C_BUILDING else col[c]
            cv2.polylines(img, [ring.astype(np.int32)] + [h.astype(np.int32) for h in holes], True, colr, 2 if c != C_BUILDING else 1, cv2.LINE_AA)
        cv2.imwrite(a.draw[1], img, [cv2.IMWRITE_JPEG_QUALITY, 88])
