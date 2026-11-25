#!/usr/bin/env python3
"""The coastline of Leonida from the GTADB map, as OpenStreetMap coastline ways.

    python3 tools/coastline.py [--out build/coastline.osc]

Writes an osmChange file that creates the coastline; apply it to the map
database with `python osm/admin.py apply build/coastline.osc --user
"OpenGTAMap import" --comment "..."`.

The sea is the water that reaches the edge of the map: every pixel of a water
colour (as the vectoriser classes them) connected to the border, plus every
body of water that a bridge or causeway cuts off from it (over 0.02 km² and
closer than 25 m, or over 0.2 km² and closer than 80 m). Everything else is land, so lakes, ponds and swimming pools stay
land and are mapped as natural=water areas of their own; so do channels
narrower than 8 m. The land mask comes from GTADB level 5
(1 m per pixel), is smoothed by a Gaussian of 1.5 m so the outline does not
follow the pixel staircase, and is traced into rings simplified to 0.75 m.

As in OSM, every ring runs with the land on its left (counter-clockwise for an
island) and is cut into ways of at most 1,900 nodes that share their end
nodes; renderers join them back into rings.
"""
import argparse, json, math, os, sys
import resource
import cv2, numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LEVEL = 4                                   # GTADB level 4: 2 m per pixel
SRC = os.path.join(ROOT, 'source', 'gtadb', 'maps', 'tiles', '6', 'day', str(LEVEL))
M_PER_DEG = json.load(open(os.path.join(ROOT, 'data', 'crs.json')))['metres_per_degree']
MPPX = 32768 / (2 ** (LEVEL + 2) * 256)
WAY_MAX = 1900


def _mem(t):
    if os.environ.get('MEMDEBUG'): print(f'{t}: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB', flush=True)


def land_mask():
    files = [f for f in os.listdir(SRC) if f.endswith('.jpg')]
    rc = [tuple(map(int, f[:-4].split(',')[1:])) for f in files]
    r0, r1 = min(r for r, _ in rc), max(r for r, _ in rc)
    c0, c1 = min(c for _, c in rc), max(c for _, c in rc)
    H, W = (r1 - r0 + 1) * 256, (c1 - c0 + 1) * 256
    water = np.ones((H + 2, W + 2), bool)          # a frame of sea all round
    for r, c in rc:
        img = cv2.medianBlur(cv2.imread(f'{SRC}/{LEVEL},{r},{c}.jpg'), 3)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        w = (hsv[..., 0] >= 86) & (hsv[..., 0] <= 106) & (hsv[..., 1] >= 70)
        y, x = (r - r0) * 256 + 1, (c - c0) * 256 + 1
        water[y:y + 256, x:x + 256] = w
    _mem('water'); lab, n = ndi.label(water); _mem('labelled')
    size = np.bincount(lab.ravel(), minlength=n + 1); size[0] = 0
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    is_sea = np.zeros(n + 1, bool); is_sea[list(border)] = True
    # Bridges and causeways cut bays off from the open sea in the drawing. A
    # body of water over 0.02 km² that comes within 25 m of the sea is sea
    # too, and one over 0.2 km² (a bay behind a causeway with islands in it)
    # within 80 m; repeated until nothing changes. The reach is measured on a
    # 4 m grid. Big inland lakes are much further from the coast.
    k = max(1, int(round(4 / MPPX)))
    small_shape = (lab.shape[1] // k, lab.shape[0] // k)
    area = size * MPPX ** 2
    for reach_m, min_area in ((25, 20000), (80, 200000)):
        r_ = int(round(reach_m / (k * MPPX)))
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1))
        while True:
            sea = is_sea[lab]
            _mem('loop'); reach = cv2.dilate(cv2.resize(sea.astype(np.uint8), small_shape, interpolation=cv2.INTER_AREA), disk)
            reach = cv2.resize(reach, (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
            near = np.unique(lab[reach & water & ~sea])
            new = [c for c in near if c and not is_sea[c] and area[c] >= min_area]
            print(f'  bays behind bridges ({reach_m} m): {len(new)} more bodies of water count as sea', flush=True)
            if not new: break
            is_sea[new] = True
    sea = is_sea[lab]
    del lab, water, reach
    # channels under 8 m (swamp creeks, slots between piers) stay land; they
    # are mapped as water areas of their own
    o_ = 2 * int(round(4 / MPPX)) + 1
    sea = cv2.morphologyEx(sea.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (o_, o_))).astype(bool)
    lab, _ = ndi.label(sea)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    sea_core = np.isin(lab, list(border))
    big = np.bincount(lab.ravel()) * MPPX ** 2 >= 20000; big[0] = False
    sea = sea_core | (big[lab] & (lab > 0))
    del lab
    land = ~sea
    # bridges are drawn in the colours of land: strips of land narrower than
    # 16 m (bridges, piers, breakwaters) are not coast
    o_ = 2 * int(round(8 / MPPX)) + 1
    land = cv2.morphologyEx(land.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (o_, o_))).astype(bool)
    # specks: land under 100 m² is foam or a buoy, sea under 400 m² inside land a pond the colour test missed
    lab, n = ndi.label(land); sz = np.bincount(lab.ravel()); sz[0] = 0; land = sz[lab] >= 100 / MPPX ** 2
    lab, n = ndi.label(~land); sz = np.bincount(lab.ravel()); land |= (sz[lab] < 400 / MPPX ** 2) & (lab > 0)
    del lab
    smooth = cv2.GaussianBlur(land.astype(np.float32), (0, 0), 1.5 / MPPX) > 0.5
    # pixel (x, y) of the padded mask -> world metres
    X0 = (c0 * 256 - 1) * MPPX - 16384
    Y1 = 16384 - (r0 * 256 - 1) * MPPX
    return smooth.astype(np.uint8), X0, Y1


def rings(mask, X0, Y1):
    cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for i, c in enumerate(cnts):
        if cv2.contourArea(c) * MPPX ** 2 < 100: continue
        a = cv2.approxPolyDP(c, 0.75 / MPPX, True)[:, 0, :].astype(float)
        if len(a) < 3: continue
        pts = [((X0 + (x + 0.5) * MPPX) / M_PER_DEG, (Y1 - (y + 0.5) * MPPX) / M_PER_DEG) for x, y in a]
        # land on the left: islands counter-clockwise, holes (lakes in the sea's sense) clockwise
        is_hole = hier[0][i][3] >= 0
        s = sum(pts[k][0] * pts[(k + 1) % len(pts)][1] - pts[(k + 1) % len(pts)][0] * pts[k][1] for k in range(len(pts)))
        ccw = s > 0
        if ccw == is_hole: pts = pts[::-1]
        out.append(pts)
    return out


def osc(rings_):
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<osmChange version="0.6" generator="OpenGTAMap coastline">', '<create>']
    nid = wid = 0
    ways = []
    for pts in rings_:
        ids = []
        for lon, lat in pts:
            nid -= 1; ids.append(nid)
            lines.append(f'<node id="{nid}" lat="{lat:.7f}" lon="{lon:.7f}" version="0"/>')
        ids.append(ids[0])
        k = 0
        while k < len(ids) - 1:
            part = ids[k:k + WAY_MAX]
            if len(ids) - (k + len(part)) == 1: part = ids[k:]        # no one-node tail
            ways.append(part); k += len(part) - 1
    for part in ways:
        wid -= 1
        lines.append(f'<way id="{wid}" version="0">' + ''.join(f'<nd ref="{n}"/>' for n in part) + '<tag k="natural" v="coastline"/></way>')
    lines += ['</create>', '</osmChange>']
    return '\n'.join(lines) + '\n', -nid, -wid


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'build', 'coastline.osc'))
    a = ap.parse_args()
    mask, X0, Y1 = land_mask()
    print(f'land mask {mask.shape[1]} x {mask.shape[0]} px, {mask.mean() * 100:.1f} % land', flush=True)
    rs = rings(mask, X0, Y1)
    text, n_nodes, n_ways = osc(rs)
    open(a.out, 'w').write(text)
    print(f'{len(rs)} rings, {n_nodes} nodes, {n_ways} ways -> {a.out}')
