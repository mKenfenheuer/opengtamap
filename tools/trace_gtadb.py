#!/usr/bin/env python3
"""Traces the official GTA VI map (GTADB "day" tiles) into vector features.

    python3 tools/trace_gtadb.py --image crop.jpg --origin X Y --mppx 0.5 --out out.geojson

Input is the in-game map as published by GTADB (CC BY 4.0, "GTA VI Map Tiles
(CC BY 4.0) — https://map.gtadb.org"), fetched with
`git sparse-checkout set maps/tiles/6/day` into source/gtadb. Unlike the
Rockstar poster it has no labels or shields, and it draws every kind of thing
in its own flat colour, which is what makes it traceable:

    streets      light grey-violet bands   (208, 209, 218)
    highways     cream bands with warm white edges and lane stripes, one band
                 per carriageway; an overpass is drawn over what it crosses
    blocks       grey                      (157, 164, 172)
    buildings    blue-grey, crisp edges    (151, 167, 189), (173, 185, 202)
    water        (83, 168, 191);  parks (110, 150, 136)

Coordinates: in-game metres (X east, Y north, as GTADB and the game use them),
written as degrees on the equator: lon = X / 111320, lat = Y / 111320.

Junctions and crossings follow OpenStreetMap: roads meet only at a shared
node. Two highway bands crossing straight through each other are an overpass
and get no node; a street interrupted by a highway band on top of it is
rejoined across it, also without a node (an underpass).
"""
import argparse, json, math, os, sys
import cv2, numpy as np
from scipy import ndimage as ndi
from shapely.geometry import LineString, Polygon, mapping

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from netlib import network, smooth_line, length

M_PER_DEG = 111320.0


def masks(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i].astype(np.int16) for i in range(3))
    cream = (h >= 15) & (h <= 40) & (s >= 18) & (s <= 70) & (v >= 175)
    warm_white = (h >= 15) & (h <= 50) & (s <= 22) & (v >= 205)
    highway = cream | (warm_white & cv2.dilate(cream.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool))
    highway = cv2.morphologyEx(highway.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    street = (h >= 100) & (h <= 135) & (s <= 24) & (v >= 200) & ~highway
    street = cv2.morphologyEx(street.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    building = (h >= 98) & (h <= 120) & (s >= 26) & (s <= 90) & (v >= 150) & (v <= 232)
    building = cv2.morphologyEx(building.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    water = (h >= 88) & (h <= 102) & (s >= 85)
    park = (h >= 65) & (h <= 90) & (s >= 35) & (s <= 120) & (v >= 110) & (v <= 175)
    return dict(highway=highway, street=street, building=building, water=water, park=park)


def drop_small(m, n):
    lab, k = ndi.label(m)
    if not k: return m
    sz = ndi.sum(m, lab, range(k + 1)); return sz[lab] >= n


def split_overpasses(G):
    """Two bands crossing straight through each other are not a junction."""
    split = 0
    for n in [n for n in list(G.nodes) if G.degree(n) == 4 and not G.has_edge(n, n)]:
        nbrs = list(G.neighbors(n))
        if len(nbrs) != 4: continue
        o = np.array(G.nodes[n]['o'][::-1], float)
        def out_path(m):
            p = G.edges[n, m]['p']
            return p if np.linalg.norm(p[0] - o) <= np.linalg.norm(p[-1] - o) else p[::-1]
        dirs = {}
        for m in nbrs:
            p = out_path(m); q = p[min(len(p) - 1, 25)]
            d = q - o; dirs[m] = d / (np.linalg.norm(d) + 1e-9)
        best = None
        for a, b, c, d in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)):
            pa, pb = (nbrs[a], nbrs[b]), (nbrs[c], nbrs[d])
            score = np.dot(dirs[pa[0]], dirs[pa[1]]) + np.dot(dirs[pb[0]], dirs[pb[1]])
            if best is None or score < best[0]: best = (score, pa, pb)
        score, pa, pb = best
        if np.dot(dirs[pa[0]], dirs[pa[1]]) > -0.8 or np.dot(dirs[pb[0]], dirs[pb[1]]) > -0.8:
            continue                     # not two straight crossings: a real junction
        paths = [(m1, m2, np.vstack([out_path(m1)[::-1], out_path(m2)[1:]])) for m1, m2 in (pa, pb)]
        if any(m1 == m2 or G.has_edge(m1, m2) for m1, m2, _ in paths): continue
        G.remove_node(n)
        for m1, m2, p in paths: G.add_edge(m1, m2, p=p, len=length(p))
        split += 1
    return split


def rejoin_under(G, cover, max_gap):
    """Rejoin dead ends facing each other across `cover` (a highway on top)."""
    ends = [n for n in G.nodes if G.degree(n) == 1]
    pos = {n: np.array(G.nodes[n]['o'][::-1], float) for n in ends}
    def direction(n):
        (m,) = list(G.neighbors(n)); p = G.edges[n, m]['p']
        if np.linalg.norm(p[-1] - pos[n]) > np.linalg.norm(p[0] - pos[n]): p = p[::-1]
        d = pos[n] - p[max(0, len(p) - 16)]; return d / (np.linalg.norm(d) + 1e-9)
    from scipy.spatial import cKDTree
    if not ends: return 0
    arr = np.array([pos[n] for n in ends]); tree = cKDTree(arr); cands = []
    for i, a in enumerate(ends):
        da = direction(a)
        for j in tree.query_ball_point(arr[i], max_gap):
            if j <= i: continue
            b = ends[j]; vec = arr[j] - arr[i]; dl = np.linalg.norm(vec)
            if dl < 2: continue
            u = vec / dl
            if np.dot(da, u) < math.cos(math.radians(20)) or np.dot(direction(b), -u) < math.cos(math.radians(20)): continue
            t = np.linspace(0, 1, max(3, int(dl / 3)))[1:-1]
            pts = (arr[i] + np.outer(t, vec)).astype(int)
            inside = cover[np.clip(pts[:, 1], 0, cover.shape[0] - 1), np.clip(pts[:, 0], 0, cover.shape[1] - 1)].mean()
            if inside >= 0.5: cands.append((dl, a, b))
    used = set(); n = 0
    for dl, a, b in sorted(cands):
        if a in used or b in used: continue
        used |= {a, b}; G.add_edge(a, b, p=np.vstack([pos[a], pos[b]]), len=dl, under=True); n += 1
    return n


def building_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = (hsv[..., i].astype(np.int16) for i in range(3))
    # The plain ground between buildings is (157, 164, 172), saturation 22,
    # and the palest roofs come down to about the same; below 26 the mask
    # picks up ground and pavement, so the palest roofs are left to the editor.
    return (h >= 98) & (h <= 122) & (s >= 26) & (s <= 90) & (v >= 150) & (v <= 236)


def building_parts(img, mask, mppx):
    """Splits the building colour into one region per building or building part.

    Adjacent buildings touch on the map, but each is a flat tone, so the wall
    between two of them is a brightness edge. The flat insides are the seeds;
    a watershed on the colour image grows them until they meet on those edges,
    so part boundaries follow the drawn lines instead of running diagonally."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.hypot(gx, gy) > 28
    core = mask & ~edge
    core = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    labels, n = ndi.label(core)
    sizes = ndi.sum(core, labels, range(n + 1)); labels[sizes[labels] < 8 / mppx ** 2] = 0
    markers = labels.astype(np.int32)
    bg = n + 1
    markers[~cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)] = bg
    cv2.watershed(img, markers)
    markers[(markers == bg) | (markers < 0) | ~mask] = 0
    return markers


def axis_of(sub):
    """The building's wall direction in degrees, modulo 90."""
    cnts, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts: return None
    c = max(cnts, key=cv2.contourArea)[:, 0, :].astype(float)
    if len(c) < 8: return None
    d = np.roll(c, -3, axis=0) - c; a = np.arctan2(d[:, 1], d[:, 0])
    return math.degrees(math.atan2(np.sin(4 * a).sum(), np.cos(4 * a).sum()) / 4)


def rectilinear(sub, mppx, th=None, min_wall_m=1.5):
    """A right-angled outline for one building's pixel mask, or None.

    Simplifying the traced outline first and squaring it afterwards fails: the
    simplification has already rounded the corners into 3-7 m bevels. So this
    works on the pixels instead: find the building's axis from its outline
    directions, rotate the mask onto that axis so its walls become exact pixel
    rows and columns, take the pixel outline there (every edge horizontal or
    vertical), drop steps shorter than `min_wall_m`, and rotate back. If the
    result covers the building poorly, the building is not rectilinear (round,
    diagonal) and the caller keeps its plain outline."""
    if th is None: th = axis_of(sub)
    if th is None: return None
    h, w = sub.shape; pad = int(max(h, w) * 0.5) + 4
    big = np.pad(sub.astype(np.uint8) * 255, pad)
    ctr = (big.shape[1] / 2, big.shape[0] / 2)
    M = cv2.getRotationMatrix2D(ctr, th, 1.0)
    rot = cv2.warpAffine(big, M, (big.shape[1], big.shape[0]), flags=cv2.INTER_LINEAR) > 127
    k = np.ones((3, 3), np.uint8)
    rot = cv2.morphologyEx(cv2.morphologyEx(rot.astype(np.uint8), cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    rc, _ = cv2.findContours(rot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not rc: return None
    q = max(rc, key=cv2.contourArea)[:, 0, :].astype(float)
    # pixel outline -> walls; a pixel outline traces pixel centres, so push
    # every wall half a pixel outwards to sit on the pixel edges
    n = len(q); walls = []
    sign = 1 if cv2.contourArea(q.astype(np.float32), oriented=True) > 0 else -1
    for i in range(n):
        p0, p1 = q[i], q[(i + 1) % n]; dd = p1 - p0
        if abs(dd[1]) < 1e-6 and abs(dd[0]) > 0: kind, val, ln = 'h', p0[1], abs(dd[0])
        elif abs(dd[0]) < 1e-6 and abs(dd[1]) > 0: kind, val, ln = 'v', p0[0], abs(dd[1])
        else: continue                                   # a diagonal pixel step
        out = (np.sign(dd[0]) * sign * 0.5) if kind == 'h' else (-np.sign(dd[1]) * sign * 0.5)
        walls.append([kind, val + out, ln])
    # drop short walls (pixel steps, small notches) and merge what becomes collinear
    changed = True
    while changed and len(walls) > 4:
        changed = False
        i = min(range(len(walls)), key=lambda j: walls[j][2])
        if walls[i][2] * mppx >= min_wall_m: break
        walls.pop(i); changed = True
        merged = []
        for wl in walls:
            if merged and merged[-1][0] == wl[0]:
                a_ = merged[-1]; tot = a_[2] + wl[2]
                merged[-1] = [wl[0], (a_[1] * a_[2] + wl[1] * wl[2]) / tot, tot]
            else: merged.append(list(wl))
        if len(merged) > 1 and merged[0][0] == merged[-1][0]:
            a_ = merged.pop(); tot = a_[2] + merged[0][2]
            merged[0] = [a_[0], (a_[1] * a_[2] + merged[0][1] * merged[0][2]) / tot, tot]
        walls = merged
    if len(walls) < 4 or len(walls) % 2: return None
    corners = []
    for i in range(len(walls)):
        (k1, v1, _), (k2, v2, _) = walls[i - 1], walls[i]
        if k1 == k2: return None
        corners.append((v2, v1) if k1 == 'h' else (v1, v2))
    corners = np.array(corners)
    Mi = cv2.invertAffineTransform(M)
    back = corners @ Mi[:, :2].T + Mi[:, 2] - pad
    # does it still describe the building?
    test = np.zeros_like(sub, np.uint8)
    cv2.fillPoly(test, [np.round(back).astype(np.int32)], 1)
    inter = np.logical_and(test, sub).sum(); union = np.logical_or(test, sub).sum()
    if union == 0 or inter / union < 0.8: return None
    return back


def clean_polygon(poly, mppx, tol_m=0.5):
    """Drops vertices that are not corners: points within `tol_m` of the line
    through their neighbours (a straight wall with a dent in the pixels) and
    spikes (two short edges folding back on each other)."""
    pts = [np.asarray(p, float) for p in poly]
    changed = True
    while changed and len(pts) > 3:
        changed = False
        for i in range(len(pts)):
            a, b, c_ = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
            ac = c_ - a; L = np.linalg.norm(ac)
            dev = abs(ac[0] * (b - a)[1] - ac[1] * (b - a)[0]) / L if L > 0 else 0
            e1, e2 = np.linalg.norm(b - a), np.linalg.norm(c_ - b)
            cosang = np.dot(b - a, c_ - b) / (e1 * e2 + 1e-9)
            spike = cosang < -0.5 and min(e1, e2) * mppx < 1.5
            if dev * mppx < tol_m or spike or e1 * mppx < 0.3:
                pts.pop(i); changed = True; break
    return np.array(pts)


def corner_polygon(sub, mppx):
    """A building outline from its corners, joined by straight walls.

    1. Corners: walk the pixel outline and measure how sharply it turns over
       about 2 m either side of each point; the local maxima above 35 degrees
       are the building's corners.
    2. Walls: between two corners, fit a straight line through the outline
       pixels (least squares, the pixels next to the corners left out because
       the source draws corners slightly rounded).
    3. The polygon's vertices are where consecutive wall lines cross, so walls
       are straight and corners sharp at whatever angle the building has.
       A wall whose pixels stray from its line is curved (a round building)
       and keeps intermediate points instead of becoming one line.
    Returns pixel coordinates, or None when no sensible polygon comes out."""
    cnts, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts: return None
    c = max(cnts, key=cv2.contourArea)[:, 0, :].astype(float)
    n = len(c)
    if n < 12: return None
    # light smoothing of the pixel staircase, circular
    cs = np.vstack([c[-2:], c, c[:2]]); c = (cs[:-4] + cs[1:-3] + cs[2:-2] + cs[3:-1] + cs[4:]) / 5
    perim = len(c) * mppx
    k = max(3, int(round(min(2.0, perim / 14) / mppx)))
    v1 = c - np.roll(c, k, axis=0); v2 = np.roll(c, -k, axis=0) - c
    cosang = np.sum(v1 * v2, axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9)
    turn = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    corners = []
    for i in np.argsort(-turn):
        if turn[i] < 45: break
        if all(min(abs(i - j), n - abs(i - j)) > k for j in corners): corners.append(int(i))
    corners.sort()
    if len(corners) < 3: return None
    lines = []                     # per wall: (point, direction, pixels, curved?)
    for a, b in zip(corners, corners[1:] + [corners[0] + n]):
        idx = np.arange(a, b + 1) % n
        trim = min(max(1, int(round(0.5 / mppx))), max(0, (len(idx) - 4) // 2))
        seg = c[idx[trim:len(idx) - trim]] if trim else c[idx]
        if len(seg) < 2: seg = c[idx]
        vx, vy, x0, y0 = cv2.fitLine(seg.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        resid = np.abs((seg[:, 0] - x0) * vy - (seg[:, 1] - y0) * vx)
        lines.append((np.array([x0, y0]), np.array([vx, vy]), c[idx], resid.max() * mppx > 0.9 and len(idx) * mppx > 6))
    def cross(l1, l2):
        (p1, d1), (p2, d2) = l1, l2
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < math.sin(math.radians(12)): return None       # nearly parallel walls
        t_ = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
        return p1 + t_ * d1
    verts = []
    for i in range(len(lines)):
        prev, cur = lines[i - 1], lines[i]
        x = cross((prev[0], prev[1]), (cur[0], cur[1]))
        corner_px = c[corners[i] % n]
        if x is None or np.linalg.norm(x - corner_px) > 3 / mppx: x = corner_px
        verts.append(x)
        if cur[3]:                                  # curved wall: keep its shape
            mid = cv2.approxPolyDP(cur[2].astype(np.float32).reshape(-1, 1, 2), 0.5 / mppx, False)[:, 0, :]
            verts.extend(mid[1:-1].astype(float))
    poly = clean_polygon(np.array(verts), mppx, tol_m=0.8)
    if len(poly) < 3: return None
    test = np.zeros(sub.shape, np.uint8); cv2.fillPoly(test, [np.round(poly).astype(np.int32)], 1)
    iou = np.logical_and(test, sub).sum() / max(1, np.logical_or(test, sub).sum())
    return poly if iou >= 0.85 else None


def trace(img, origin, mppx):
    X0, Ytop = origin
    def ll(x, y): return (round((X0 + x * mppx) / M_PER_DEG, 8), round((Ytop - y * mppx) / M_PER_DEG, 8))
    m = masks(img)
    feats = []
    def add(cls, geom, **props):
        feats.append({'type': 'Feature', 'properties': {'class': cls, 'source': 'gtadb', **props}, 'geometry': mapping(geom)})

    k = 0.5 / mppx                                   # tuned at 0.5 m/px
    def emit(G, cls_of):
        for a, b in G.edges:
            if G.edges[a, b]['len'] < 6 * k: continue
            sp = smooth_line(G.edges[a, b]['p'])
            # a street the map draws straight is straight: if the curve never
            # strays more than a metre from the line between its ends, use that line
            d = sp[-1] - sp[0]; L_ = np.linalg.norm(d)
            if L_ > 0:
                off = np.abs((sp[:, 0] - sp[0, 0]) * d[1] - (sp[:, 1] - sp[0, 1]) * d[0]) / L_
                if off.max() * mppx < 1.0: sp = np.vstack([sp[0], sp[-1]])
            line = LineString([ll(*xy) for xy in sp]).simplify(0.3 * mppx / M_PER_DEG, preserve_topology=False)
            if line.length > 0: add(cls_of(a, b), line)

    hw = drop_small(m['highway'], int(400 * k * k))
    H = network(hw, 'highway', spur=int(40 * k), min_total=int(120 * k))
    print(f'highway overpasses split: {split_overpasses(H)}', file=sys.stderr)
    emit(H, lambda a, b: 'motorway')

    st = drop_small(m['street'], int(300 * k * k))
    S = network(st, 'street', spur=int(30 * k), min_total=int(80 * k))
    print(f'streets rejoined under highways: {rejoin_under(S, hw, 160 * k)}', file=sys.stderr)
    dist = cv2.distanceTransform(st.astype(np.uint8), cv2.DIST_L2, 5)
    def street_class(a, b):
        p = S.edges[a, b]['p']; n = len(p); core = p[n // 6: n - n // 6] if n > 12 else p
        w = 2 * float(np.median(dist[np.clip(core[:, 1].astype(int), 0, dist.shape[0] - 1), np.clip(core[:, 0].astype(int), 0, dist.shape[1] - 1)])) * mppx
        return 'primary' if w >= 16 else 'secondary' if w >= 11 else 'street'
    emit(S, street_class)

    bmask = building_mask(img) & ~m['street']
    bmask = cv2.morphologyEx(bmask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    parts = building_parts(img, bmask, mppx)
    nonrect = 0
    # Buildings along a street share its direction; each one's own estimate
    # wobbles by a degree or two, which shows as a ragged row. Every building
    # takes the median axis of its neighbours within 40 m when its own is
    # within 4 degrees of it.
    # Each building is re-masked at 4x on a smoothly enlarged copy of its
    # surroundings: at 0.5 m/px a small building is twenty pixels wide and its
    # edges fade, which rounds corners and swallows 2 m steps; the enlarged
    # copy puts the edge where the colour actually changes, to a fraction of
    # a pixel. Coordinates below are in that 4x frame.
    UP = 4
    cand = []
    for i, sl in enumerate(ndi.find_objects(parts), start=1):
        if sl is None: continue
        own = parts[sl] == i
        if own.sum() < 12 / mppx ** 2: continue
        P = 4
        y0, y1 = max(0, sl[0].start - P), min(img.shape[0], sl[0].stop + P)
        x0, x1 = max(0, sl[1].start - P), min(img.shape[1], sl[1].stop + P)
        big = cv2.resize(img[y0:y1, x0:x1], None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
        region = np.zeros((y1 - y0, x1 - x0), np.uint8); region[sl[0].start - y0:sl[0].stop - y0, sl[1].start - x0:sl[1].stop - x0] = own
        others = (parts[y0:y1, x0:x1] > 0) & (parts[y0:y1, x0:x1] != i)
        region = cv2.dilate(region, np.ones((3, 3), np.uint8)) & ~others
        reg_big = cv2.resize(region, None, fx=UP, fy=UP, interpolation=cv2.INTER_NEAREST).astype(bool)
        sub = building_mask(big) & reg_big
        sub = cv2.morphologyEx(sub.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
        if sub.sum() < 12 / (mppx / UP) ** 2: continue
        # kerbs and road edges share the pale roof colour but are thin strips
        cs_, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        (_, _), (rw, rh), _ = cv2.minAreaRect(max(cs_, key=cv2.contourArea))
        if min(rw, rh) * mppx / UP < 2.5 or sub.sum() / max(1.0, rw * rh) < 0.45: continue
        cand.append(((slice(y0, y1), slice(x0, x1)), sub, axis_of(sub)))
    from scipy.spatial import cKDTree
    cen = np.array([[(sl[1].start + sl[1].stop) / 2, (sl[0].start + sl[0].stop) / 2] for sl, _, _ in cand]) if cand else np.zeros((0, 2))
    tree = cKDTree(cen) if len(cen) else None
    def mod90diff(a, b): d = (a - b) % 90; return min(d, 90 - d)
    for j, (sl, sub, th) in enumerate(cand):
        if th is not None and tree is not None:
            nb = [cand[k][2] for k in tree.query_ball_point(cen[j], 40 / mppx) if k != j and cand[k][2] is not None]  # cen is in source pixels
            if nb:
                ang = np.radians(np.array(nb) * 4)
                med = math.degrees(math.atan2(np.sin(ang).mean(), np.cos(ang).mean())) / 4
                if mod90diff(th, med) < 4: th = med
        a = corner_polygon(sub, mppx / UP)
        if a is not None and len(a) > 10:
            # many points but rectangle-shaped: a rectangle with JPEG noise
            cs_, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            box = cv2.boxPoints(cv2.minAreaRect(max(cs_, key=cv2.contourArea)))
            test = np.zeros_like(sub, np.uint8); cv2.fillPoly(test, [np.round(box).astype(np.int32)], 1)
            if np.logical_and(test, sub).sum() / max(1, np.logical_or(test, sub).sum()) >= 0.88: a = box
        if a is None:
            # small buildings lose too much to pixel steps for the test above;
            # their minimum rectangle is the honest simplification
            cnts, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                box = cv2.boxPoints(cv2.minAreaRect(max(cnts, key=cv2.contourArea)))
                test = np.zeros_like(sub, np.uint8); cv2.fillPoly(test, [np.round(box).astype(np.int32)], 1)
                iou = np.logical_and(test, sub).sum() / max(1, np.logical_or(test, sub).sum())
                if iou >= 0.75: a = box
        if a is None:
            sub = sub.astype(np.uint8)
            cnts, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts: continue
            a = clean_polygon(cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 0.8 / (mppx / UP), True)[:, 0, :].astype(float), mppx / UP)
            nonrect += 1
        a = a / UP + [sl[1].start - 0.5 + 0.5 / UP, sl[0].start - 0.5 + 0.5 / UP]
        if len(a) < 3: continue
        poly = Polygon([ll(*xy) for xy in a]).buffer(0)
        if not poly.is_empty and poly.geom_type == 'Polygon' and poly.area * M_PER_DEG ** 2 >= 12: add('building', poly)

    print(f'buildings kept as plain outlines (not rectilinear): {nonrect}', file=sys.stderr)
    for name, mask, min_m2, eps_m in (('water', m['water'], 200, 1.0), ('park', m['park'], 400, 1.5)):
        mk = drop_small(mask, int(min_m2 / mppx ** 2)).astype(np.uint8)
        # the JPEG edge of a flat colour is a one-pixel sawtooth; a median
        # filter takes it out before the outline is traced
        mk = cv2.medianBlur(mk * 255, 5) > 127
        cnts, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            a = cv2.approxPolyDP(c, eps_m / mppx, True)[:, 0, :]
            if len(a) < 3: continue
            poly = Polygon([ll(*xy) for xy in a]).buffer(0)
            if not poly.is_empty and poly.geom_type == 'Polygon': add(name, poly)
    return feats, m


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', required=True)
    ap.add_argument('--origin', nargs=2, type=float, required=True, help='world X, Y of the top-left pixel (m)')
    ap.add_argument('--mppx', type=float, default=0.5)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    feats, _ = trace(cv2.imread(a.image), a.origin, a.mppx)
    from collections import Counter
    print('features:', dict(Counter(f['properties']['class'] for f in feats)), file=sys.stderr)
    json.dump({'type': 'FeatureCollection', 'features': feats}, open(a.out, 'w'))
