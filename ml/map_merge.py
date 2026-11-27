#!/usr/bin/env python3
"""Puts the models' output for the whole map together.

    python3 ml/map_merge.py MAP_DIR

MAP_DIR holds win/ (ml/map_windows.py: the windows and windows.json),
roads/ (SAM-Road per window: NAME.json, NAME_road.png) and areas/
(ml/area_infer.py per window: NAME_cls.png, NAME_edge.png). Of every window
only its core is used, the middle 1792 px; cores tile the map without gaps.

Roads: each window's graph is straightened (ml/refine.py), its lines clipped
to the core and moved to in-game metres. Line ends within 4 m of each other
become one point, which joins the lines across the seams between windows and
at the junctions. Class from the map: a line on cream is a motorway;
otherwise the width of the light road surface it runs on decides
(>= 20 m primary, >= 13 m secondary, >= 5 m residential, narrower service;
the GTA map draws even the main roads in the hills only 5-8 m wide, so a
class from the network itself would be better there).

Surfaces: each window's class map and building edges become polygons
(ml/area_vectorize.py) on its core; areas of one class that the seams cut
apart are united again, and so are building pieces that meet at a seam.

Writes MAP_DIR/roads.geojson and MAP_DIR/areas.geojson (lon = X / 111320,
lat = Y / 111320), with a line of counts.
"""
import json, os, sys
from collections import Counter, defaultdict
import cv2, numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon, box, mapping
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import refine as RF
import area_vectorize as AV

PX, M, CORE0, CORE1 = 2.0, 111320.0, 128, 1920


def width_m(img, line):
    """Median width of the light road surface under a line, in metres."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    light = ((hsv[..., 2] >= 195) & (hsv[..., 1] <= 45)).astype(np.uint8)
    dt = cv2.distanceTransform(light, cv2.DIST_L2, 5)
    q = RF.resample(np.asarray(line, float), 4.0)
    r = np.clip(np.round(q[:, 0]).astype(int), 0, img.shape[0] - 1); c = np.clip(np.round(q[:, 1]).astype(int), 0, img.shape[1] - 1)
    return float(np.median(dt[r, c])) * 2 / PX


def roads(d, wins):
    lines = []                                    # (class, [(X, Y), ...])
    for k, w in enumerate(wins):
        n = w['name']
        f = f'{d}/roads/{n}.json'
        if not os.path.exists(f): continue
        g = json.load(open(f))
        if not g['edges']: continue
        img = cv2.imread(f'{d}/win/{n}.png'); road = cv2.imread(f'{d}/roads/{n}_road.png', cv2.IMREAD_GRAYSCALE)
        cream = RF.cream_mask(img)
        core = box(CORE0, CORE0, CORE1, CORE1)
        for l in RF.refine(g['nodes'], g['edges'], road, img):
            ln = LineString(l[:, ::-1])                   # (col, row)
            part = ln.intersection(core)
            for p in getattr(part, 'geoms', [part]):
                if p.geom_type != 'LineString' or p.length < 4: continue
                xy = np.array(p.coords)                  # (col, row)
                rc = xy[:, ::-1]
                if RF.on_mask(rc, cream) >= 0.6: cl = 'motorway'
                else:
                    wd = width_m(img, rc)
                    cl = 'primary' if wd >= 20 else 'secondary' if wd >= 13 else 'residential' if wd >= 5 else 'service'
                lines.append((cl, [(w['X0'] + x / PX, w['Y1'] - y / PX) for x, y in xy]))
        if (k + 1) % 20 == 0: print(f'roads: {k + 1}/{len(wins)} windows, {len(lines)} lines', flush=True)
    # ends within 4 m become one point
    ends = np.array([p for _, l in lines for p in (l[0], l[-1])])
    t = cKDTree(ends); parent = list(range(len(ends)))
    def root(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i, j in t.query_pairs(4.0): parent[root(i)] = root(j)
    groups = defaultdict(list)
    for i in range(len(ends)): groups[root(i)].append(i)
    snapped = ends.copy()
    for g in groups.values(): snapped[g] = ends[g].mean(0)
    feats = []
    for k, (cl, l) in enumerate(lines):
        l = list(l); l[0] = tuple(snapped[2 * k]); l[-1] = tuple(snapped[2 * k + 1])
        if LineString(l).length < 2: continue
        feats.append({'type': 'Feature', 'properties': {'highway': cl},
                      'geometry': {'type': 'LineString', 'coordinates': [[round(x / M, 9), round(y / M, 9)] for x, y in l]}})
    return feats


def areas(d, wins):
    by_class = defaultdict(list); seam_bld, bld = [], []
    for k, w in enumerate(wins):
        n = w['name']
        f = f'{d}/areas/{n}_cls.png'
        if not os.path.exists(f): continue
        cls = cv2.imread(f, cv2.IMREAD_GRAYSCALE)[CORE0:CORE1, CORE0:CORE1]
        edge = cv2.imread(f'{d}/areas/{n}_edge.png', cv2.IMREAD_GRAYSCALE)[CORE0:CORE1, CORE0:CORE1]
        ox, oy = w['X0'] + CORE0 / PX, w['Y1'] - CORE0 / PX
        world = lambda ring: [(ox + x / PX, oy - y / PX) for x, y in ring]
        for c, tags in AV.SURFACES.items():
            m = cv2.morphologyEx((cls == c).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            for ring, holes in AV.polygons(m, min_px=200):
                p = Polygon(world(ring), [world(h) for h in holes]).buffer(0)
                if not p.is_empty: by_class[c].append(p)
        size = CORE1 - CORE0
        for ring, holes in AV.buildings(cls, edge):
            p = Polygon(world(ring), [world(h) for h in holes]).buffer(0)
            if p.is_empty: continue
            x0, y0 = ring.min(0); x1, y1 = ring.max(0)
            (seam_bld if min(x0, y0) <= 1 or max(x1, y1) >= size - 2 else bld).append(p)
        if (k + 1) % 20 == 0: print(f'areas: {k + 1}/{len(wins)} windows', flush=True)
    feats = []
    def add(geom, tags):
        for p in getattr(geom, 'geoms', [geom]):
            if p.geom_type != 'Polygon' or p.area < 8: continue
            p = p.simplify(0.4)
            feats.append({'type': 'Feature', 'properties': tags, 'geometry': mapping(Polygon(
                [(x / M, y / M) for x, y in p.exterior.coords], [[(x / M, y / M) for x, y in h.coords] for h in p.interiors]))})
    for c, ps in by_class.items():
        tags = AV.SURFACES[c]
        # unite across seams: grow a hair so pieces that meet at a seam touch
        u = unary_union([p.buffer(0.3) for p in ps]).buffer(-0.3)
        if c == AV.C_SAND:
            water = unary_union(by_class.get(AV.C_WATER, [])).buffer(4)
            for p in getattr(u, 'geoms', [u]):
                add(p, {'natural': 'beach'} if p.intersects(water) else {'natural': 'sand'})
        else:
            add(u, tags)
    for p in bld: add(p, {'building': 'yes'})
    if seam_bld:
        u = unary_union([p.buffer(0.3) for p in seam_bld]).buffer(-0.3)
        add(u, {'building': 'yes'})
    return feats


if __name__ == '__main__':
    d = sys.argv[1]
    wins = json.load(open(f'{d}/win/windows.json'))
    rf = roads(d, wins)
    json.dump({'type': 'FeatureCollection', 'features': rf}, open(f'{d}/roads.geojson', 'w'))
    print('roads:', len(rf), dict(Counter(f['properties']['highway'] for f in rf)), flush=True)
    af = areas(d, wins)
    json.dump({'type': 'FeatureCollection', 'features': af}, open(f'{d}/areas.geojson', 'w'))
    print('areas:', len(af), dict(Counter(json.dumps(f['properties'], sort_keys=True) for f in af)), flush=True)
