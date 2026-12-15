#!/usr/bin/env python3
"""Fits the coastline, the land cover and the water the models drew to the
surface model, so the map matches the GTA map outline for outline.

    python3 ml/surface_fit.py DB MAP_DIR OUT.osc.gz [--cls areas3] [--margin 50] [--road-reach 6] [--tolerance 0.75] [--box X0 Y0 X1 Y1] [--report OUT.json] [--cache STAGE.pkl]

DB, MAP_DIR and --cls as for ml/water_update.py.

Every 0.5 m pixel the surface model has seen (the cores of its windows) gets
one surface:
- sea: water connected to the open sea through channels of 6 m or more,
  and water that was mostly sea before (a bay behind a bridge stays sea);
  a road in the old sea over 8 m from the old shore is a bridge, and the
  sea goes on under it; the coastline runs around the sea;
- water: other water (lakes, ponds, narrow channels), as natural=water;
- land cover: park (grass, meadow, grassland), natural (scrub, wood,
  wetland) or sand (beach, sand), as the model sees it. Land cover also
  goes under buildings and over road surface within --road-reach m of a
  road line, up to that line;
- nothing: ground, paved areas and the rest of the road surface.

A pixel goes to the nearest existing area of its kind that the models drew
(nearest along pixels of that kind), so areas keep their ids and tags (a
wetland stays a wetland); where no area of that kind reaches, a new one is
drawn (natural=water, landuse=grass, natural=scrub or natural=beach);
pieces under 20 m² go to the area next to them (a small island with no
area next to it gets one of its own). The pixel outlines are
simplified together (GEOS coverage simplification, --tolerance m) and each
edge between two areas is then rounded once (Chaikin), so neighbouring
areas and the coastline keep exactly shared edges and share their nodes. An island stays one way that is both the
island's land and an inner ring of the water; a lake the water way that is
an inner ring of the land around it.

Nothing changes within --margin m of a mapper's work or where the model has
not looked: there the old coastline and outlines stay. Areas a mapper has
edited, squares and other land use (residential, farmland, ...) stay as
they are and are not covered.

The result is an osmChange for osm/admin.py apply. --cache keeps the
per-window stage (the slow part) for a second run with other assembly.
"""
import argparse, gzip, json, os, re, sys, time
from collections import Counter, defaultdict

import cv2
import numpy as np
import rasterio.features
from rasterio.transform import Affine
import shapely
import shapely.prepared
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from map_import import Old, Writer, land_xy, zones, REVIEW, MAX_NODES  # noqa: E402
from water_update import geometry, kind_of, CORE0, PX  # noqa: E402

CORE1 = CORE0 + 1792                 # windows are 896 m apart: cores tile the map without overlap
WATER, GRASS, NATURAL, SAND = 1, 2, 3, 4
BUILD, ROAD, BARE, SEA = 6, 7, 0, 10
MIN_NEW = 20                         # m²: smaller pieces no area reaches go to the area next to them
FAMILY = {('natural', 'water'): WATER,
          ('landuse', 'grass'): GRASS, ('landuse', 'meadow'): GRASS, ('natural', 'grassland'): GRASS,
          ('natural', 'scrub'): NATURAL, ('natural', 'wood'): NATURAL, ('natural', 'wetland'): NATURAL,
          ('natural', 'beach'): SAND, ('natural', 'sand'): SAND}
DEFAULT = {WATER: {'natural': 'water'}, GRASS: {'landuse': 'grass'}, NATURAL: {'natural': 'scrub'}, SAND: {'natural': 'beach'}}
NAME = {WATER: 'water', GRASS: 'grass', NATURAL: 'natural', SAND: 'sand'}
NEW = 1 << 22                        # labels from here on: new areas, per window
NEW_CODE = {WATER: 1 << 24, GRASS: 2 << 24, NATURAL: 3 << 24, SAND: 4 << 24}


def family(t):
    return next((f for (k, v), f in FAMILY.items() if t.get(k) == v), None)


def polys(g):
    return [p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon' and not p.is_empty]


def chaikin(coords, n):
    """Chaikin corner cutting; an open line keeps its ends, a ring has none."""
    p = np.asarray(coords, float)
    closed = len(p) > 3 and np.allclose(p[0], p[-1])
    for _ in range(n):
        if len(p) < 3: break
        if closed:
            q = p[:-1]; r = np.roll(q, -1, axis=0)
            new = np.empty((2 * len(q), 2)); new[0::2] = 0.75 * q + 0.25 * r; new[1::2] = 0.25 * q + 0.75 * r
            p = np.vstack([new, new[:1]])
        else:
            q, r = p[:-1], p[1:]
            new = np.empty((2 * len(q), 2)); new[0::2] = 0.75 * q + 0.25 * r; new[1::2] = 0.25 * q + 0.75 * r
            p = np.vstack([p[:1], new[1:-1], p[-1:]])
    return p


def overlap(g, fc):
    """Area of g inside fc, clipped to fc's box first (clip_by_rect may leave an invalid piece)."""
    c = shapely.clip_by_rect(g, *fc.bounds)
    try:
        return c.intersection(fc).area
    except shapely.errors.GEOSException:
        return shapely.make_valid(c).intersection(fc).area


def smooth_coverage(geoms, n=3, tol=0.15, keep=None, seg=4.0):
    """Rounds the edges of a polygon coverage: each edge between two polygons
    (or a polygon and nothing) is smoothed once, then the faces are formed
    again from the smoothed edges, so neighbours keep sharing them."""
    geoms = [g if g is not None else Polygon() for g in geoms]
    edges = shapely.line_merge(unary_union([shapely.boundary(g) for g in geoms if not g.is_empty]))
    # edges are cut to seg metres first, so a corner is rounded by a metre at most;
    # edges inside keep (the border of the fitted area) stay as they are
    if keep is not None: shapely.prepare(keep)
    lines = [l if keep is not None and keep.contains(l) else
             shapely.LineString(chaikin(shapely.segmentize(l, seg).coords, n)).simplify(tol)
             for l in getattr(edges, 'geoms', [edges]) if not l.is_empty]
    faces = list(shapely.polygonize(list(unary_union(lines).geoms)).geoms)
    pts = shapely.point_on_surface(np.array(faces, dtype=object))
    owner = np.full(len(faces), -1)
    gi, fi = shapely.STRtree(pts).query(np.array(geoms, dtype=object), predicate='contains_properly')
    owner[fi] = gi
    tree = shapely.STRtree(geoms)
    out = [[] for _ in geoms]
    for k, fc in enumerate(faces):
        if owner[k] < 0:                          # a face that smoothing moved out: the polygon it overlaps most
            cand = list(tree.query(fc))
            if not cand: continue
            area = {i: overlap(geoms[i], fc) for i in cand}
            i = max(area, key=area.get)
            if area[i] < 0.5 * fc.area: continue
            owner[k] = i
        out[owner[k]].append(fc)
    return [unary_union(o) if o else Polygon() for o in out]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('map'); ap.add_argument('out')
    ap.add_argument('--cls', default='areas3')
    ap.add_argument('--margin', type=float, default=50)
    ap.add_argument('--road-reach', type=float, default=6)
    ap.add_argument('--tolerance', type=float, default=0.75)
    ap.add_argument('--box', type=float, nargs=4, metavar=('X0', 'Y0', 'X1', 'Y1'), help='only the windows that touch this box (to try it out)')
    ap.add_argument('--report')
    ap.add_argument('--cache', help='pickle of the window stage: written after it, read instead of it when it exists')
    a = ap.parse_args()
    T0 = time.time()
    stage = lambda msg: print(f'[{(time.time() - T0) / 60:5.1f} min] {msg}', flush=True)

    old = Old(a.db)
    zone = zones(old, a.margin)
    land = land_xy(a.db)
    member_of = defaultdict(set)
    for r, mem in old.members.items():
        for kind, ref, _ in mem: member_of[(kind, ref)].add(r)

    def model_owned(kind, i):
        v, c, t = (old.way if kind == 'way' else old.rel)[i]
        if 'ogm:review' not in t or c in old.user_cs: return False
        if kind == 'relation':
            return all(m[0] != 'way' or (m[1] in old.way and old.way[m[1]][1] not in old.user_cs) for m in old.members[i])
        return True

    wins = [w for w in json.load(open(f'{a.map}/win/windows.json')) if os.path.exists(f'{a.map}/{a.cls}/{w["name"]}_cls.png')]
    if a.box: wins = [w for w in wins if box(w['X0'], w['Y1'] - 2048 / PX, w['X0'] + 2048 / PX, w['Y1']).intersects(box(*a.box))]
    core_of = lambda w: box(w['X0'] + CORE0 / PX, w['Y1'] - CORE1 / PX, w['X0'] + CORE1 / PX, w['Y1'] - CORE0 / PX)
    cores = unary_union([core_of(w) for w in wins])
    FIT = cores.difference(zone).buffer(0)
    fit_p = shapely.prepared.prep(FIT)
    FT = [t for t in (FIT.intersection(core_of(w)) for w in wins) if not t.is_empty]
    ft_tree = shapely.STRtree(FT)

    def fit_near(g):
        return unary_union([shapely.make_valid(shapely.clip_by_rect(FT[i], *g.bounds)) for i in ft_tree.query(box(*g.bounds))])

    def in_fit(g):
        if g.is_empty: return g
        return g if fit_p.contains(g) else g.intersection(fit_near(g))

    def out_fit(g):
        if g.is_empty: return g
        return Polygon() if fit_p.contains(g) else g.difference(fit_near(g))

    # the surfaces; which of them are fitted
    E = []                                     # kind, id, what, geometry, family if fitted else None, tags
    for kind, table in (('way', old.way), ('relation', old.rel)):
        for i, (v, c, t) in table.items():
            k = kind_of(t)
            if k is None: continue
            g = geometry(old, kind, i)
            if g is None or g.is_empty: continue
            f = family(t) if k in ('cover', 'water') else None
            if f is not None and not model_owned(kind, i): f = None
            if f is not None and kind == 'way' and any(r for r in member_of[('way', i)] if not model_owned('relation', r)): f = None
            if f is not None and not fit_p.intersects(g): f = None
            E.append((kind, i, k, g, f, t))
    tree = shapely.STRtree([e[3] for e in E])
    lines = [shapely.LineString(old.xy(x)) for x, (v, c, t) in old.way.items()
             if ('highway' in t or 'railway' in t) and t.get('area') != 'yes' and len(old.nodes[x]) >= 2]
    ltree = shapely.STRtree(lines)
    print(f'{len(E)} surfaces, {sum(e[4] is not None for e in E)} to fit; {len(wins)} windows, '
          f'{FIT.area / 1e6:.1f} km² to fit', flush=True)

    # --- the sea: water connected to the open sea, on a 2 m grid --------------
    C = 4                                      # 0.5 m pixels per 2 m cell
    gx0 = min(w['X0'] for w in wins) + CORE0 / PX - 200; gy1 = max(w['Y1'] for w in wins) - CORE0 / PX + 200
    gx1 = max(w['X0'] for w in wins) + CORE1 / PX + 200; gy0 = min(w['Y1'] for w in wins) - CORE1 / PX - 200
    GW, GH = int((gx1 - gx0) / 2), int((gy1 - gy0) / 2)

    def gpx(coords):
        return np.array([[(x - gx0) / 2, (gy1 - y) / 2] for x, y in coords], np.int32)
    land_g = np.zeros((GH, GW), np.uint8)
    for p in polys(land.intersection(box(gx0, gy0, gx1, gy1))):
        cv2.fillPoly(land_g, [gpx(p.exterior.coords)], 1)
        for h in p.interiors: cv2.fillPoly(land_g, [gpx(h.coords)], 0)
    water_g = 1 - land_g
    seen_g = np.zeros((GH, GW), bool)
    # a road in the old sea, away from the old shore, is a bridge: the sea goes on under it
    off_shore = cv2.distanceTransform(water_g, cv2.DIST_L2, 5) * 2 > 8
    for w in wins:
        cl = cv2.imread(f'{a.map}/{a.cls}/{w["name"]}_cls.png', cv2.IMREAD_GRAYSCALE)[CORE0:CORE1, CORE0:CORE1]
        wf = cv2.resize((cl == 1).astype(np.float32), (1792 // C, 1792 // C), interpolation=cv2.INTER_AREA)
        rf = cv2.resize(np.isin(cl, (7, 8)).astype(np.float32), (1792 // C, 1792 // C), interpolation=cv2.INTER_AREA)
        c0 = int(round((w['X0'] + CORE0 / PX - gx0) / 2)); r0 = int(round((gy1 - (w['Y1'] - CORE0 / PX)) / 2))
        sl = np.s_[r0:r0 + 448, c0:c0 + 448]
        water_g[sl] = (wf > 0.5) | ((wf + rf > 0.5) & off_shore[sl])
        seen_g[sl] = True
    zone_g = np.zeros((GH, GW), np.uint8)
    for p in polys(zone.intersection(box(gx0, gy0, gx1, gy1))):
        cv2.fillPoly(zone_g, [gpx(p.exterior.coords)], 1)
    water_g[(zone_g > 0) & (land_g > 0)] = 0           # near mappers the old coastline holds
    water_g[(zone_g > 0) & (land_g == 0)] = 1
    open_g = cv2.morphologyEx(water_g, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # channels under 6 m do not connect
    n, comp = cv2.connectedComponents(open_g, connectivity=8)
    edge = np.zeros(n, bool)
    edge[np.unique(np.concatenate([comp[0], comp[-1], comp[:, 0], comp[:, -1]]))] = True
    edge[np.unique(comp[~seen_g & (land_g == 0) & (open_g > 0)])] = True             # sea where the model has not looked
    # water that was mostly sea stays sea (a bay behind a bridge or a narrow mouth is no lake)
    in_old_sea = np.bincount(comp[land_g == 0], minlength=n)
    edge |= in_old_sea * 2 >= np.bincount(comp.ravel(), minlength=n)
    edge[0] = False
    sea_g = edge[comp]
    sea_g = (cv2.dilate(sea_g.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (water_g > 0)
    print(f'sea on the 2 m grid: {sea_g.sum() * 4 / 1e6:.1f} km² ({n - 1} water bodies)', flush=True)

    # --- every window: which surface each pixel gets ---------------------------
    fam_of = np.zeros(len(E) + 1, np.int8)
    for j, e in enumerate(E):
        if e[4] is not None: fam_of[j + 1] = e[4]
    pieces_of = defaultdict(list)              # j -> polygons
    new_pieces = defaultdict(list)             # family -> polygons
    sea_pieces = []
    k3 = np.ones((3, 3), np.uint8)
    road_px = a.road_reach * PX

    def px(w, coords):
        return np.array([[(x - w['X0']) * PX, (w['Y1'] - y) * PX] for x, y in coords], np.int32)

    def fill(m, g, w, val):
        for p in polys(g):
            cv2.fillPoly(m, [px(w, p.exterior.coords)], val)
            for h in p.interiors: cv2.fillPoly(m, [px(w, h.coords)], 0)

    cached = a.cache and os.path.exists(a.cache)
    if cached:
        import pickle
        with open(a.cache, 'rb') as fh: pieces_of, new_pieces, sea_pieces = pickle.load(fh)
        print(f'window stage from {a.cache}', flush=True)
    for n_, w in enumerate([] if cached else wins):
        full = box(w['X0'], w['Y1'] - 2048 / PX, w['X0'] + 2048 / PX, w['Y1'])
        cl = cv2.imread(f'{a.map}/{a.cls}/{w["name"]}_cls.png', cv2.IMREAD_GRAYSCALE)
        # the model's classes, smoothed by a 5x5 majority
        votes = np.stack([cv2.boxFilter((cl == c).astype(np.float32), -1, (5, 5), normalize=False) for c in range(9)])
        cm = votes.argmax(0).astype(np.uint8)
        fam = np.full(cl.shape, BARE, np.uint8)
        fam[cm == 1] = WATER; fam[cm == 2] = GRASS; fam[cm == 3] = NATURAL; fam[cm == 4] = SAND
        fam[cm == 6] = BUILD; fam[np.isin(cm, (7, 8))] = ROAD
        # the sea, from the 2 m grid
        c0 = int(round((w['X0'] - gx0) / 2)); r0 = int(round((gy1 - w['Y1']) / 2))
        sg = np.zeros((512, 512), np.uint8)
        rs, cs_ = max(0, -r0), max(0, -c0)
        re_, ce = min(512, GH - r0), min(512, GW - c0)
        if re_ > rs and ce > cs_: sg[rs:re_, cs_:ce] = sea_g[r0 + rs:r0 + re_, c0 + cs_:c0 + ce]
        sea = cv2.resize(sg, (2048, 2048), interpolation=cv2.INTER_NEAREST) > 0
        fam[(fam == WATER) & sea] = SEA
        # bridges, to the pixel: road in the old sea, over 8 m from the old shore, in the sea's reach
        lm = np.zeros(cl.shape, np.uint8)
        fill(lm, shapely.clip_by_rect(land, *full.bounds), w, 1)
        off = cv2.distanceTransform(1 - lm, cv2.DIST_L2, 5) > 8 * PX
        reach = cv2.resize(cv2.dilate(sg, np.ones((5, 5), np.uint8)), (2048, 2048), interpolation=cv2.INTER_NEAREST) > 0
        fam[(fam == ROAD) & off & reach] = SEA
        # water along the sea's edge that the 2 m grid left out is sea too (up to 4 m)
        sm = (fam == SEA).astype(np.uint8); wat = fam == WATER
        for _ in range(int(4 * PX)):
            new = (cv2.dilate(sm, np.ones((3, 3), np.uint8)) > 0) & wat & (sm == 0)
            if not new.any(): break
            sm[new] = 1
        fam[sm > 0] = SEA
        near = list(tree.query(full))
        bm = np.zeros(cl.shape, np.uint8)
        for j in near:
            if E[j][2] == 'building': fill(bm, E[j][3], w, 1)
        fam[(bm > 0) & (fam != SEA)] = BUILD
        ln = np.zeros(cl.shape, np.uint8)
        for j in ltree.query(full): cv2.polylines(ln, [px(w, lines[j].coords)], False, 1, 3)
        far = cv2.distanceTransform(1 - ln, cv2.DIST_L2, 5) > road_px
        fam[(fam == ROAD) & far] = BARE
        # fixed: what is not fitted, and the zones
        blocked = np.zeros(cl.shape, np.uint8)
        for j in near:
            if E[j][2] != 'building' and E[j][4] is None: fill(blocked, E[j][3], w, 1)
        blocked = blocked > 0
        # seeds: the fitted areas where the model sees their kind
        lab = {f: np.zeros(cl.shape, np.float32) for f in (WATER, GRASS, NATURAL, SAND)}
        for j in sorted((j for j in near if E[j][4] is not None), key=lambda j: -E[j][3].area):
            fill(lab[E[j][4]], E[j][3], w, float(j + 1))
        road_line = (fam == ROAD) & (ln > 0)
        accept = {}
        for f in lab:
            acc = fam == f
            if f != WATER: acc = acc | (fam == BUILD) | ((fam == ROAD) & ~road_line)
            accept[f] = acc & ~blocked
            lab[f][~accept[f]] = 0
        taken = np.zeros(cl.shape, bool)
        for f in lab: taken |= lab[f] > 0
        free = ~taken & ~blocked & np.isin(fam, (WATER, GRASS, NATURAL, SAND, BUILD, ROAD)) & ~road_line

        def grow(limit):
            nonlocal free
            for _ in range(limit):
                anynew = False
                for f in lab:
                    d = cv2.dilate(lab[f], k3)
                    new = free & accept[f] & (d > 0)
                    if new.any():
                        lab[f][new] = d[new]; free &= ~new; anynew = True
                if not anynew: break
        grow(600)
        # what no area reaches: new areas
        nid = NEW
        specks = np.zeros(cl.shape, bool)
        for f in lab:
            un = (free & (fam == f)).astype(np.uint8)
            k, comp, stats, _ = cv2.connectedComponentsWithStats(un, connectivity=8)
            if k > 1:
                big = stats[:, cv2.CC_STAT_AREA] >= MIN_NEW * PX * PX
                big[0] = False
                keep = big[comp] & (un > 0)
                lab[f][keep] = comp[keep] + nid; nid += k
                specks |= (un > 0) & ~keep
                free &= ~keep
        grow(600)
        # specks too small for an area of their own go to the area next to them
        free = specks & free
        for f in lab: accept[f] = specks
        grow(20)
        # land specks with no area next to them (small islands) are areas of their own
        for f in (GRASS, NATURAL, SAND):
            un = (free & specks & (fam == f)).astype(np.uint8)
            k, comp = cv2.connectedComponents(un, connectivity=8)
            if k > 1:
                lab[f][un > 0] = comp[un > 0] + nid; nid += k
                free &= un == 0
        # road line pixels go to the area next to them
        free = road_line & ~blocked
        for f in lab: accept[f] = road_line & ~blocked
        grow(4)
        code = np.zeros(cl.shape, np.int32)                # 1 sea, 2 + j an area, from NEW_CODE new areas
        code[(fam == SEA) & ~blocked] = 1
        for f in lab:
            L = lab[f]
            old_m = (L > 0) & (L < NEW)
            code[old_m] = L[old_m].astype(np.int32) + 1
            new_m = L >= NEW
            code[new_m] = (L[new_m].astype(np.int64) - NEW + NEW_CODE[f]).astype(np.int32)
        cc = code[CORE0:CORE1, CORE0:CORE1]
        tr = Affine(1 / PX, 0, w['X0'] + CORE0 / PX, 0, -1 / PX, w['Y1'] - CORE0 / PX)
        for gj, v in rasterio.features.shapes(cc, mask=cc > 0, transform=tr, connectivity=4):
            v = int(v); P = shapely.geometry.shape(gj)
            if v == 1: sea_pieces.append(P)
            elif v < NEW_CODE[WATER]: pieces_of[v - 2].append(P)
            else:
                f = max(ff for ff in NEW_CODE if NEW_CODE[ff] <= v)
                new_pieces[f].append(P)
        if n_ % 20 == 0: print(f'window {n_}/{len(wins)}', flush=True)
    if a.cache and not cached:
        import pickle
        with open(a.cache, 'wb') as fh: pickle.dump((pieces_of, new_pieces, sea_pieces), fh, protocol=5)

    # --- outlines: union, simplified together ------------------------------------
    keys, geoms = [], []
    for j, ps in pieces_of.items():
        keys.append(('e', j)); geoms.append(unary_union(ps))
    for f, ps in new_pieces.items():
        for p in polys(unary_union(ps)):
            keys.append(('new', f)); geoms.append(p)
    keys.append(('sea', 0)); geoms.append(unary_union(sea_pieces))
    # all vertices on the 0.5 m grid, so shared edges have the same vertices on both sides
    # pixel corners lie on the 0.5 m grid; snapping removes float noise (15.4999… vs 15.5) between windows
    geoms = shapely.set_precision(np.array(geoms, dtype=object), 1 / PX)
    geoms = list(shapely.segmentize(geoms, 1 / PX))
    print(f'{len(geoms)} outlines to simplify; coverage valid: {shapely.coverage_is_valid(np.array(geoms, dtype=object))}', flush=True)
    simp = smooth_coverage(shapely.coverage_simplify(np.array(geoms, dtype=object), a.tolerance), keep=cores.boundary.buffer(0.01))
    stage('outlines simplified and smoothed')
    fitted = {}
    new_areas = []
    S = None
    for (kind, x), g in zip(keys, simp):
        g = unary_union(polys(shapely.make_valid(g)))
        g = g.intersection(FIT) if kind == 'sea' else in_fit(g)
        if kind == 'e': fitted[x] = g
        elif kind == 'new': new_areas.append((x, g))
        else: S = g

    stage('outlines clipped to the fit area')
    # the pixel staircase along surfaces that stay leaves gaps under 0.5 m: close them
    fixed = unary_union([e[3] for e in E if e[4] is None and e[2] != 'building' and fit_p.intersects(e[3])])
    band = fixed.buffer(0.75).difference(fixed).intersection(FIT)
    claimed = unary_union([g for g in list(fitted.values()) + [g for _, g in new_areas] + [S] if not g.is_empty])
    bp = polys(band.difference(claimed))
    bp_tree = shapely.STRtree(bp)
    for j in sorted(fitted, key=lambda j: -fitted[j].area):
        if fitted[j].is_empty: continue
        grown = fitted[j].buffer(0.75, join_style='mitre')
        adds = []
        for i in bp_tree.query(grown):
            if bp[i].is_empty: continue
            add = grown.intersection(bp[i])
            if add.is_empty: continue
            adds.append(add); bp[i] = bp[i].difference(add)
        if adds: fitted[j] = unary_union([fitted[j]] + adds)

    stage('gaps along fixed surfaces closed')
    # --- new coastline: the land outside FIT as it was, inside FIT all but the sea
    new_land = unary_union([land.difference(FIT), FIT.difference(S)]).buffer(0)

    w = Writer()
    count = Counter()
    report = []

    def node(x, y):
        return w.node(x, y, share=True)

    ring_way = {}                              # ring key -> way id
    def key(ids):
        r = ids[:-1]
        k = r.index(min(r)); a1 = r[k:] + r[:k]
        b = list(reversed(r)); k = b.index(min(b)); b1 = b[k:] + b[:k]
        return tuple(min(a1, b1))

    def ring_ids(coords):
        ids = [node(x, y) for x, y in list(coords)[:-1]]
        out = [ids[0]]
        for i in ids[1:]:
            if i != out[-1]: out.append(i)
        if len(out) > 1 and out[-1] == out[0]: out.pop()
        return out + out[:1] if len(out) >= 3 else None

    def ring_members(coords, tags=None):
        """Ways for a ring: a way already written with this ring, else new ones."""
        ids = ring_ids(coords)
        if ids is None: return []
        kk = key(ids)
        if kk in ring_way: count['rings shared'] += 1; return [ring_way[kk]]
        if len(ids) <= MAX_NODES:
            x = w.way(ids, tags or {}); ring_way[kk] = x; return [x]
        out = []
        for s in range(0, len(ids) - 1, MAX_NODES - 1):
            out.append(w.way(ids[s:s + MAX_NODES], {}))
        return out

    modify_way, modify_rel, del_way, del_rel = {}, {}, set(), set()

    def write(P, tags, was=None):
        """One area: modify the way or relation it was, or create it."""
        ps = [p for p in polys(P) if p.area >= 2]
        ps = [Polygon(p.exterior, [h for h in p.interiors if Polygon(h).area >= 2]) for p in ps]
        if not ps:
            if was: (del_way if was[0] == 'way' else del_rel).add(was[1])
            return 'gone'
        simple = len(ps) == 1 and not ps[0].interiors
        if simple:
            ids = ring_ids(ps[0].exterior.coords)
            if ids is not None and len(ids) <= MAX_NODES:
                kk = key(ids)
                if was and was[0] == 'way':
                    modify_way[was[1]] = (ids, tags); ring_way.setdefault(kk, was[1]); return 'way'
                if not was:
                    x = w.way(ids, tags); ring_way.setdefault(kk, x); return 'way'
        mem = []
        for p in ps:
            mem += [(x, 'outer') for x in ring_members(p.exterior.coords)]
            for h in p.interiors: mem += [(x, 'inner') for x in ring_members(h.coords)]
        if not any(r == 'outer' for _, r in mem):
            if was: (del_way if was[0] == 'way' else del_rel).add(was[1])
            return 'gone'
        rt = {'type': 'multipolygon', **{k: v for k, v in tags.items() if k != 'type'}}
        if was and was[0] == 'relation':
            modify_rel[was[1]] = ([('way', x, r) for x, r in mem], rt)
        else:
            if was: del_way.add(was[1])
            w.relation(mem, rt)
        return 'relation'

    # simple areas first, so holes and islands find their ways
    order = sorted(fitted.items(), key=lambda kv: (len(polys(kv[1])) != 1 or bool(polys(kv[1]) and polys(kv[1])[0].interiors), -kv[1].area))
    for j, F in order:
        kind, i, k, g, f, t = E[j]
        final = unary_union([F, out_fit(g)]) if not fit_p.contains(g) else F
        r = write(final, t, (kind, i))
        count[f'{NAME[f]} areas fitted' if r != 'gone' else f'{NAME[f]} areas gone'] += 1
    fitted_ids = set(fitted)
    for j, e in enumerate(E):
        if e[4] is not None and j not in fitted_ids:
            rest = out_fit(e[3])
            r = write(rest, e[5], (e[0], e[1]))
            count[f'{NAME[e[4]]} areas gone' if r == 'gone' else f'{NAME[e[4]]} areas cut to the zones'] += 1
    for f, g in sorted(new_areas, key=lambda x: (len(polys(x[1])[0].interiors) if polys(x[1]) else 0, -x[1].area)):
        if g.area < 1: continue
        if write(g, {**DEFAULT[f], **REVIEW}) != 'gone':
            count[f'new {NAME[f]} areas'] += 1; count[f'm2 new {NAME[f]}'] += round(g.area)
            report.append({'new': NAME[f], 'x': round(g.centroid.x), 'y': round(g.centroid.y), 'area_m2': round(g.area)})

    stage('areas written')
    # coastline: all of it again, land on the left
    old_coast = [x for x, (v, c, t) in old.way.items() if t.get('natural') == 'coastline']
    del_way.update(old_coast)
    for p in polys(new_land):
        if p.area < 4: continue
        p = orient(p, 1.0)
        for ring in [p.exterior] + [h for h in p.interiors if Polygon(h).area >= 4]:
            ids = ring_ids(ring.coords)
            if ids is None: continue
            for s in range(0, len(ids) - 1, MAX_NODES - 1):
                w.way(ids[s:s + MAX_NODES], {'natural': 'coastline'}); count['coastline ways'] += 1

    # member ways of changed relations go, unless tagged or still used
    reused = {ref for mem, _ in modify_rel.values() for _, ref, _ in mem if ref > 0}
    reused |= {int(x) for line in w.creates['relation'] for x in re.findall(r'ref="(\d+)"', line)}
    changed = del_rel | set(modify_rel)
    for r in changed:
        for mk, ref, _ in old.members[r]:
            if mk != 'way' or ref not in old.way: continue
            xt = old.way[ref][2]
            if (not xt or set(xt) <= {'source', 'ogm:review'}) and member_of[('way', ref)] <= changed: del_way.add(ref)
    del_way = {x for x in del_way if x not in reused and member_of[('way', x)] <= changed}
    for x in list(modify_way):
        if x in del_way: del_way.discard(x)
    used = Counter()
    for x in old.way:
        if x in del_way or x in modify_way: continue
        for nd in set(old.nodes[x]): used[nd] += 1
    gone = del_way | set(modify_way)
    del_node = {nd for x in gone for nd in old.nodes[x] if not used[nd] and not old.node[nd][4]}

    with gzip.open(a.out, 'wt', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/surface_fit.py">\n<create>\n')
        for kind in ('node', 'way', 'relation'):
            for line in w.creates[kind]: f.write(line + '\n')
        f.write('</create>\n<modify>\n')
        for i, (nds, t) in sorted(modify_way.items()):
            f.write(f'<way id="{i}" version="{old.way[i][0]}">' + ''.join(f'<nd ref="{x}"/>' for x in nds) + Writer.tags(t) + '</way>\n')
        for r, (mem, t) in sorted(modify_rel.items()):
            f.write(f'<relation id="{r}" version="{old.rel[r][0]}">' + ''.join(
                f'<member type="{mk}" ref="{ref}" role="{role}"/>' for mk, ref, role in mem) + Writer.tags(t) + '</relation>\n')
        f.write('</modify>\n<delete>\n')
        for r in sorted(del_rel): f.write(f'<relation id="{r}" version="{old.rel[r][0]}"/>\n')
        for x in sorted(del_way): f.write(f'<way id="{x}" version="{old.way[x][0]}"/>\n')
        f.write('</delete>\n<delete if-unused="true">\n')
        for nd in sorted(del_node): f.write(f'<node id="{nd}" version="{old.node[nd][2]}"/>\n')
        f.write('</delete>\n</osmChange>\n')
    print(dict(count))
    print(f'{a.out}: create {len(w.creates["node"])} nodes, {len(w.creates["way"])} ways, {len(w.creates["relation"])} relations; '
          f'modify {len(modify_way)} ways, {len(modify_rel)} relations; delete {len(del_rel)} relations, {len(del_way)} ways, {len(del_node)} nodes')
    if a.report: json.dump(report, open(a.report, 'w'), indent=1)


if __name__ == '__main__':
    main()
