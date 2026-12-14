#!/usr/bin/env python3
"""Training tiles: real OpenStreetMap data drawn in the style of the GTA VI map.

    python3 ml/make_tiles.py build/ml/miami.pkl build/ml/tiles [--count 6000] [--preview 12]

Every tile is 256 x 256 m at 0.5 m per pixel (512 px), the scale of GTADB
level 6. The picture imitates the GTA map: light grey streets on mid-grey
ground with rounded block corners, cream motorways with white edges,
blue-grey buildings, water light along the shore and darker further out, two
greens, sand. Its answer is the road network the picture shows, as OSM has
it: every drivable road as a line in pixel coordinates with its class,
simplified to 1.5 px. A model trained on these pairs learns to read the road
network off the GTA map.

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
# the GTA map's buildings come in a standard and a light shade, some paler still
BUILD_SHADES = ((190, 168, 152), (205, 187, 174), (214, 199, 188))
WATER = (176, 152, 72)
# the GTA map shades its water by depth: light along every shore, darker
# further out (measured on GTADB level 6, BGR). Inland lakes and marsh
# channels are often light all over.
WATER_DEEP = ((162, 133, 43), (176, 145, 50), (180, 151, 63), (185, 159, 78), (176, 152, 72))
WATER_SHALLOW = ((193, 169, 93), (196, 177, 115), (198, 177, 121), (193, 163, 67), (190, 172, 108))
WATER_MUDDY = (149, 147, 90)
SAND = (144, 176, 192)
GREEN = (128, 144, 104)
GREEN_DARK = (106, 134, 92)    # the GTA map's countryside
CREAM = (181, 206, 211)       # measured on the GTA map (BGR)
WHITE = (221, 223, 217)
RAIL = (214, 196, 176)        # elevated railway: a see-through band
RAIL_LINE = (170, 150, 130)
TRACK = (205, 182, 166)       # railway on the ground: two thin light-blue lines
LANE = (207, 221, 219)        # lane lines inside a motorway carriageway, about 1.5 m
RURAL = 0.35                  # share of pictures drawn with green ground
AUDIT = None                  # a dict: render() leaves what it drew as road and as paved ground in it
# surface classes, drawn alongside the picture into LABELS['cls'] when LABELS is
# a dict; LABELS['bld'] gets one id per building (what is visible of it)
C_GROUND, C_WATER, C_PARK, C_NATURAL, C_SAND, C_PAVED, C_BUILDING, C_ROAD, C_RAIL = range(9)
CLASSES = ['ground', 'water', 'park', 'natural', 'sand', 'paved', 'building', 'road', 'rail']
LABELS = None

# road surface width in metres (both directions; a dual carriageway is two ways in OSM)
WIDTH = {'motorway': 11, 'motorway_link': 7.5, 'trunk': 12, 'trunk_link': 7.5, 'primary': 14, 'primary_link': 8,
         'secondary': 13, 'secondary_link': 8, 'tertiary': 12, 'tertiary_link': 8, 'residential': 10.5,
         'unclassified': 10, 'living_street': 9, 'road': 9, 'service': 7, 'pedestrian': 8, 'track': 5}
CLASS = {'motorway': 'motorway', 'motorway_link': 'motorway_link', 'trunk': 'trunk', 'trunk_link': 'trunk_link',
         'primary': 'primary', 'primary_link': 'primary', 'secondary': 'secondary', 'secondary_link': 'secondary',
         'tertiary': 'tertiary', 'tertiary_link': 'tertiary', 'residential': 'residential', 'unclassified': 'unclassified',
         'living_street': 'residential', 'road': 'unclassified', 'service': 'service', 'track': 'track'}
MINOR = {'residential', 'unclassified', 'living_street', 'road', 'service', 'track'}
MAJOR = {'trunk', 'primary', 'secondary', 'tertiary'}


def is_road(f):
    """A road the picture shows and the answer contains: the same test for both,
    so nothing is drawn that is not answered, and nothing answered that is not drawn.
    Parking aisles count: the GTA map draws a car park as ground with light lanes,
    and those lanes are mapped as service roads. Short driveways do not: the map
    leaves them out."""
    if f[2] is None or f[1].get('highway') not in CLASS or f[1].get('tunnel') in ('yes', 'culvert'): return False
    if f[0] == 'road': return True
    if f[0] == 'aisle':
        if f[1].get('service') != 'driveway': return True
        p = np.asarray(f[3], float)
        return float(np.sum(np.hypot(*np.diff(p, axis=0).T))) >= 25
    return False


def road_widths(roads, rng, rural, view=None):
    """Surface width in metres for every road of a picture.

    The GTA map draws its roads from about 3.5 m (lanes in the hills) to 30 m
    (boulevards downtown), so the widths here span that range: every picture
    gets its own width per class, every road a little noise on top. A road
    with two lanes either way is one line on one wide strip. A dual
    carriageway stays two lines on two strips, always with ground between
    them, so a wide strip never means two lines."""
    from shapely.geometry import LineString
    from shapely.strtree import STRtree
    style = {}
    for hw in CLASS:
        base = hw.replace('_link', '')
        if base in MINOR:
            style[hw] = rng.uniform(3.5, 6.5) if (rural or rng.random() < 0.3) else WIDTH.get(hw, 8) * rng.uniform(0.6, 1.2)
        elif hw in MAJOR:
            style[hw] = rng.uniform(16, 28) if rng.random() < 0.35 else WIDTH[hw] * rng.uniform(0.7, 1.3)
        else:
            style[hw] = WIDTH.get(hw, 8) * rng.uniform(0.8, 1.2)
    w = {}
    for k, f in enumerate(roads):
        hw = f[1]['highway']
        v = style[hw] * rng.uniform(0.9, 1.1)
        if f[1].get('oneway') not in ('yes', '-1', 'true') and hw in MAJOR:
            pass                                              # two-way: may be a boulevard
        elif hw in MAJOR or hw.endswith('_link'):
            v = min(v, WIDTH.get(hw, 8) * 1.3)                # one carriageway is never a boulevard
        if hw.startswith('motorway'):
            # the GTA map draws a carriageway about 4 m per lane
            try: lanes = int(str(f[1].get('lanes', '')).split(';')[0])
            except ValueError: lanes = 0
            if not 1 <= lanes <= 6: lanes = int(rng.integers(1, 3)) if hw.endswith('_link') else int(rng.integers(2, 5))
            v = lanes * rng.uniform(3.6, 4.4)
        w[k] = max(3.5, v)
    # roads alongside each other (dual carriageways, frontage roads, a ramp
    # beside its motorway) always keep ground between them. The width is set
    # along the road, every 4 m, from the nearest road running alongside at
    # that point: a road counts as alongside where its nearest point lies
    # square to this road's direction. That leaves out the roads it meets or
    # crosses and its own continuation, but not a carriageway that shares an
    # end node with this one, as most dual carriageways do.
    import shapely
    local = {}
    side = [k for k, f in enumerate(roads) if len(f[3]) >= 2]
    lines = [LineString(roads[k][3]) for k in side]
    tree = STRtree(lines) if lines else None
    for i, k in enumerate(side):
        ln = lines[i]
        if ln.length < 2 or (view is not None and not ln.intersects(view)): continue
        mw = roads[k][1]['highway'].startswith('motorway')
        gap = rng.uniform(2, 8) if mw else rng.uniform(5.5, 9)
        n = max(2, int(ln.length / 4) + 1)
        pts = shapely.line_interpolate_point(ln, np.linspace(0, ln.length, n))
        xy = shapely.get_coordinates(pts)
        tan = np.gradient(xy, axis=0); tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
        best = np.full(n, np.inf)
        for j in tree.query(ln.buffer(w[k] + gap + 1)):
            if j == i or (mw and not roads[side[j]][1]['highway'].startswith('motorway')): continue
            c = shapely.get_coordinates(shapely.shortest_line(pts, lines[j])).reshape(-1, 2, 2)
            v = c[:, 1] - c[:, 0]; L = np.linalg.norm(v, axis=1)
            ok = (L > 0.5) & (np.abs(np.sum(v * tan, axis=1)) < 0.5 * L)
            best = np.where(ok & (L < best), L, best)
        wl = np.minimum(w[k], np.maximum(2.0, best - gap))
        if np.all(wl >= w[k]): continue
        local[k] = (xy, wl)
    return w, local


def draw_road(canvas, P, k, width, local, extra, color, px=None, aa=True):
    """Draws road k with its width (metres) plus `extra`, narrowed where another
    road runs alongside (see road_widths)."""
    if k in local:
        xy, wl = local[k]
        q = np.round(P(xy)).astype(np.int32)
        for a in range(len(q) - 1):
            t = max(1, int(round((min(wl[a], wl[a + 1]) + extra) * PX)))
            cv2.line(canvas, tuple(int(v) for v in q[a]), tuple(int(v) for v in q[a + 1]), color, t, cv2.LINE_AA if aa else cv2.LINE_8)
    else:
        cv2.polylines(canvas, [np.round(P(px)).astype(np.int32)], False, color, max(1, int(round((width[k] + extra) * PX))), cv2.LINE_AA if aa else cv2.LINE_8)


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


def shade_water(img, cls, rng):
    """Recolours the water in the GTA map's depth tones: a light band along the
    shore that fades into deep water. The band is 0 to 120 m wide, so some
    tiles show only deep water and some (a narrow channel, a marsh lake) only
    light water; the light tone is the one the model must not take for ground,
    roofs or sand."""
    w = cls == C_WATER
    if not w.any(): return
    deep = np.array(WATER_DEEP[rng.integers(len(WATER_DEEP))], np.float32)
    shallow = np.array(WATER_MUDDY if rng.random() < 0.08 else WATER_SHALLOW[rng.integers(len(WATER_SHALLOW))], np.float32)
    r = rng.random()
    band = 0.0 if r < 0.15 else 1e6 if r < 0.35 else float(rng.uniform(8, 120))
    soft = max(4.0, 0.6 * band) if band < 1e5 else 1.0
    d = cv2.distanceTransform(w.astype(np.uint8), cv2.DIST_L2, 5) / PX        # metres from the shore
    t = np.clip((d - band) / soft, 0, 1); t = t * t * (3 - 2 * t)
    col = shallow * (1 - t[..., None]) + deep * t[..., None]
    # the GTA map's water is not flat: a slow, faint change in brightness
    n = cv2.resize(rng.normal(0, 1, (8, 8)).astype(np.float32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
    col += (n * 3)[..., None]
    img[w] = np.clip(col[w], 0, 255).astype(np.uint8)


def render(feats, x0, y0, rng):
    """One tile with its upper-left corner at local metres (x0, y0 + M)."""
    def P(pts):
        a = np.asarray(pts, float)
        return np.column_stack([(a[:, 0] - x0) * PX, (y0 + M - a[:, 1]) * PX])
    img = np.zeros((SIZE, SIZE, 3), np.uint8)
    # the countryside of the GTA map: roads on dark green, not on grey
    rural = rng.random() < RURAL
    img[:] = GREEN_DARK if rural else GROUND
    cls = np.full((SIZE, SIZE), C_NATURAL if rural else C_GROUND, np.uint8)   # the countryside is natural ground
    bld = np.zeros((SIZE, SIZE), np.int32)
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
        cls[sea[lab]] = C_WATER; cls[(barrier > 0) & np.isin(lab, np.flatnonzero(sea))] = C_WATER
    # areas
    for kind, col, cid in (('grass', GREEN, C_PARK), ('wood', GREEN_DARK, C_NATURAL), ('sand', SAND, C_SAND), ('water', WATER, C_WATER)):
        c_ = jitter(col, 5)
        for f in feats:
            if f[0] == kind and f[2] is not None and len(f[3]) >= 3 and f[2][0] == f[2][-1]:
                cv2.fillPoly(img, [np.round(P(f[3])).astype(np.int32)], c_, cv2.LINE_AA)
                cv2.fillPoly(cls, [np.round(P(f[3])).astype(np.int32)], cid)
            elif f[0] == kind + '_mp':
                ring, holes = f[3]
                cv2.fillPoly(img, [np.round(P(ring)).astype(np.int32)], c_, cv2.LINE_AA)
                cv2.fillPoly(cls, [np.round(P(ring)).astype(np.int32)], cid)
                for h in holes:
                    cv2.fillPoly(img, [np.round(P(h)).astype(np.int32)], GROUND, cv2.LINE_AA)
                    cv2.fillPoly(cls, [np.round(P(h)).astype(np.int32)], C_GROUND)
    for f in feats:
        if f[0] == 'waterway':
            cv2.polylines(img, [np.round(P(f[3])).astype(np.int32)], False, WATER, int(16 * PX), cv2.LINE_AA)
            cv2.polylines(cls, [np.round(P(f[3])).astype(np.int32)], False, C_WATER, int(16 * PX))
    shade_water(img, cls, rng)
    # paved ground (parking lots, squares, aprons) is drawn in the road colour,
    # and is not road: the model has to learn the difference
    paved_col = jitter(ROAD, 5)
    is_ring = lambda f: f[2] is not None and len(f[3]) >= 4 and f[2][0] == f[2][-1]
    for f in feats:
        if f[0] == 'paved' and is_ring(f):
            cv2.fillPoly(img, [np.round(P(f[3])).astype(np.int32)], paved_col, cv2.LINE_AA)
            cv2.fillPoly(cls, [np.round(P(f[3])).astype(np.int32)], C_PAVED)
        elif f[0] == 'paved_mp':
            cv2.fillPoly(img, [np.round(P(f[3][0])).astype(np.int32)], paved_col, cv2.LINE_AA)
            cv2.fillPoly(cls, [np.round(P(f[3][0])).astype(np.int32)], C_PAVED)
    # car parks: plain ground, a shade lighter or darker; their aisles are roads
    park_col = jitter(GROUND, 8)
    for f in feats:
        if f[0] == 'parking' and is_ring(f):
            cv2.fillPoly(img, [np.round(P(f[3])).astype(np.int32)], park_col, cv2.LINE_AA)
            cv2.fillPoly(cls, [np.round(P(f[3])).astype(np.int32)], C_GROUND)
        elif f[0] == 'parking_mp':
            cv2.fillPoly(img, [np.round(P(f[3][0])).astype(np.int32)], park_col, cv2.LINE_AA)
            cv2.fillPoly(cls, [np.round(P(f[3][0])).astype(np.int32)], C_GROUND)

    # streets: one light surface with rounded block corners. Parking aisles and
    # driveways are not drawn: the GTA map does not show them.
    roads = [f for f in feats if is_road(f)]
    from shapely.geometry import box as _box
    width, local = road_widths(roads, rng, rural, view=_box(x0 - 60, y0 - 60, x0 + M + 60, y0 + M + 60))
    street = np.zeros((SIZE, SIZE), np.uint8)
    if AUDIT is not None:
        AUDIT['paved'] = np.zeros((SIZE, SIZE), np.uint8)
        for f in feats:
            if f[0] == 'paved' and is_ring(f):
                cv2.fillPoly(AUDIT['paved'], [np.round(P(f[3])).astype(np.int32)], 255)
            elif f[0] == 'paved_mp':
                cv2.fillPoly(AUDIT['paved'], [np.round(P(f[3][0])).astype(np.int32)], 255)
    for k, f in enumerate(roads):
        if f[1]['highway'] in ('motorway', 'motorway_link'): continue
        draw_road(street, P, k, width, local, 0, 255, px=f[3])
    # the closing rounds the corners; it may only fill what lies close to a
    # road's edge, so it never closes the ground between two carriageways
    r = int(rng.integers(6, 15))
    edge = cv2.distanceTransform((street < 128).astype(np.uint8), cv2.DIST_L2, 5)
    closed = cv2.morphologyEx(street, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    if AUDIT is not None:
        AUDIT['road'] = street.copy(); AUDIT['mw'] = np.zeros_like(street)
        for k, f in enumerate(roads):
            if f[1]['highway'] in ('motorway', 'motorway_link'):
                draw_road(AUDIT['mw'], P, k, width, local, -0.5, 255, px=f[3])
    street_r = np.where(edge <= 0.3 * r + 1, closed, street)
    # islands (the ground between a turn lane and the road, inside a loop) stay:
    # where the rounding would take more than 40 % of a piece of ground, that
    # piece keeps its drawn shape
    n_, comp = cv2.connectedComponents((street < 128).astype(np.uint8), connectivity=4)
    before = np.bincount(comp.ravel(), minlength=n_)
    after = np.bincount(comp.ravel(), weights=(street_r < 128).ravel(), minlength=n_)
    keep = after < 0.6 * before; keep[0] = False
    street = np.where(keep[comp], street, street_r)
    road_col = np.array(jitter(ROAD, 5), np.float32)
    a = (street.astype(np.float32) / 255)[..., None]
    img = (img * (1 - a) + road_col * a).astype(np.uint8)
    cls[street > 127] = C_ROAD

    # buildings, over the ground and under the motorways
    nb = 0
    for f in feats:
        if f[0] not in ('building', 'building_mp'): continue
        ring = f[3] if f[0] == 'building' else f[3][0]
        if len(ring) < 3: continue
        pts = np.round(P(ring)).astype(np.int32)
        base = BUILD_SHADES[int(rng.choice(3, p=(0.5, 0.35, 0.15)))]
        col = jitter(base, 8)
        line = tuple(max(0, v - 26) for v in col)
        cv2.fillPoly(img, [pts], col, cv2.LINE_AA)
        nb += 1; cv2.fillPoly(cls, [pts], C_BUILDING); cv2.fillPoly(bld, [pts], nb)
        cv2.polylines(img, [pts], True, line, 1, cv2.LINE_AA)
        area = cv2.contourArea(pts)
        if area > 600 and rng.random() < 0.5:
            # roof structure: a step or two inside the outline, lighter or darker,
            # with its own line, but the same building
            x, y, w, h = cv2.boundingRect(pts)
            m = np.zeros((h + 2, w + 2), np.uint8); cv2.fillPoly(m, [pts - (x - 1, y - 1)], 1)
            shade = col
            for _ in range(int(rng.integers(1, 3))):
                k = int(rng.integers(4, max(5, min(w, h) // 4 + 1)))
                m = cv2.erode(m, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
                if m.sum() < 60: break
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                dv = int(rng.choice([-1, 1]) * rng.integers(8, 20))                # lighter or darker, same hue
                shade = tuple(int(np.clip(v + dv, 0, 255)) for v in shade)
                inner = [c + (x - 1, y - 1) for c in cs]
                cv2.fillPoly(img, inner, shade, cv2.LINE_AA)
                cv2.polylines(img, inner, True, line, 1, cv2.LINE_AA)
        elif area > 400 and rng.random() < 0.3:                          # a small roof detail
            x, y, w, h = cv2.boundingRect(pts)
            cx, cy = x + w // 2, y + h // 2; dw, dh = max(2, w // 5), max(2, h // 5)
            cv2.rectangle(img, (cx - dw, cy - dh), (cx + dw, cy + dh), tuple(min(255, v + 18) for v in col), -1)

    # railways, then motorways on top, bridges last. On the ground a railway is
    # two thin light-blue lines with the ground between them; elevated
    # (bridges, monorail, subway) a see-through band, under which the street
    # shows. Neither is a road.
    is_up = lambda f: (f[1].get('bridge') == 'yes' or f[1].get('railway') in ('monorail', 'subway')
                       or str(f[1].get('layer', '0')) not in ('0', '', '-1'))
    rail = img.copy()
    for f in feats:
        if f[0] == 'rail' and is_up(f):
            p = np.round(P(f[3])).astype(np.int32)
            cv2.polylines(rail, [p], False, RAIL_LINE, int(9 * PX), cv2.LINE_AA)
            cv2.polylines(rail, [p], False, RAIL, int(7 * PX), cv2.LINE_AA)
            cv2.polylines(cls, [p], False, C_RAIL, int(9 * PX))
    a = rng.uniform(0.45, 1.0)
    img = cv2.addWeighted(rail, a, img, 1 - a, 0)
    col = jitter(TRACK, 6); off = rng.uniform(1.8, 2.4) * PX; lw = max(2, int(round(rng.uniform(1.8, 2.4) * PX)))
    for f in feats:
        if f[0] == 'rail' and not is_up(f) and len(f[3]) >= 2:
            q = P(f[3])
            d = np.gradient(q, axis=0); n = np.column_stack([-d[:, 1], d[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
            for sgn in (-1, 1):
                cv2.polylines(img, [np.round(q + sgn * off * n).astype(np.int32)], False, col, lw, cv2.LINE_AA)
                cv2.polylines(cls, [np.round(q + sgn * off * n).astype(np.int32)], False, C_RAIL, lw)
    mw = sorted([k for k, f in enumerate(roads) if f[1].get('highway') in ('motorway', 'motorway_link', 'trunk', 'trunk_link') and
                 (f[1].get('highway', '').startswith('motorway') or f[1].get('bridge') == 'yes')],
                key=lambda k: int(roads[k][1].get('layer', '0')) if str(roads[k][1].get('layer', '0')).lstrip('-').isdigit() else 0)
    # elevated roads cast a soft shadow on the ground, as on the GTA map
    shadow = np.zeros((SIZE, SIZE), np.float32)
    off = rng.integers(1, 6, 2)
    for k in mw:
        f = roads[k]
        if f[1].get('bridge') == 'yes' or f[1]['highway'].startswith('motorway'):
            p = np.round(P(f[3])).astype(np.int32) + off
            cv2.polylines(shadow, [p], False, 1.0, int((width[k] + 6) * PX), cv2.LINE_AA)
    if shadow.any():
        shadow = cv2.GaussianBlur(shadow, (0, 0), rng.uniform(4, 9))
        img = (img * (1 - rng.uniform(0.08, 0.2) * shadow[..., None])).astype(np.uint8)
    for k in mw:
        f = roads[k]; hw = f[1]['highway']; w = width[k]
        p = np.round(P(f[3])).astype(np.int32)
        if hw.startswith('motorway'):
            # a carriageway: white edges, cream, and faint light lane lines
            draw_road(img, P, k, width, local, 2.5, WHITE, px=f[3])
            draw_road(img, P, k, width, local, 0, jitter(CREAM, 4), px=f[3])
            draw_road(cls, P, k, width, local, 2.5, C_ROAD, px=f[3], aa=False)
            bld[cls == C_ROAD] = 0
            lanes = max(1, int(round(w / 4.0)))
            xy, wl = local[k] if k in local else (np.asarray(f[3], float), np.full(len(f[3]), w))
            q = P(xy)
            if lanes > 1 and len(q) >= 2:
                d = np.gradient(q, axis=0); n = np.column_stack([-d[:, 1], d[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
                lane_col = jitter(LANE, 4)
                for L in range(1, lanes):
                    o = ((L / lanes - 0.5) * wl * PX)[:, None]
                    line = np.round(q + o * n).astype(np.int32)
                    for a_ in range(len(line) - 1):            # only where the carriageway has its full width
                        if wl[a_] >= 0.8 * w and wl[a_ + 1] >= 0.8 * w:
                            cv2.line(img, tuple(int(v) for v in line[a_]), tuple(int(v) for v in line[a_ + 1]), lane_col, 3, cv2.LINE_AA)
        else:                                                              # a trunk bridge: like a street on a deck
            draw_road(img, P, k, width, local, 2, WHITE, px=f[3])
            draw_road(img, P, k, width, local, 0, ROAD, px=f[3])
            draw_road(cls, P, k, width, local, 2, C_ROAD, px=f[3], aa=False)
            bld[cls == C_ROAD] = 0
    # an icon now and then, as the GTA map has (helipads, shops)
    for _ in range(rng.integers(0, 3)):
        c = (int(rng.integers(30, SIZE - 30)), int(rng.integers(30, SIZE - 30)))
        cv2.circle(img, c, 14, (240, 240, 240), 2, cv2.LINE_AA)
        cv2.putText(img, 'H', (c[0] - 7, c[1] + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 2, cv2.LINE_AA)
    # hill shading: light and dark relief, strong in the countryside
    if rural or rng.random() < 0.5:
        n = cv2.resize(rng.normal(0, 1, (6, 6)).astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
        if rural:
            c = int(rng.integers(10, 24))
            n = n + 0.6 * cv2.resize(rng.normal(0, 1, (c, c)).astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
        shade = 1 + rng.uniform(0.04, 0.16 if rural else 0.08) * n / max(1e-6, np.abs(n).max())
        img = np.clip(img.astype(np.float32) * shade[..., None], 0, 255).astype(np.uint8)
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
    if LABELS is not None:
        LABELS['cls'] = cls; LABELS['bld'] = bld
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
