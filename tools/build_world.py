#!/usr/bin/env python3
"""Vectorises the whole map, square by square, and derives its features.

    python3 tools/build_world.py [--workers 6] [--only i,j ...]

Run with the Python 3.13 environment that has vtracer (see vectorize_gtadb.py),
plus scikit-image, sknw, shapely and networkx.

The map is cut into squares of 512 m. Each is vectorised with 32 m to spare on
every side, so its shapes and roads near the edge are traced with their
surroundings in view, and then clipped back to the square; neighbouring
squares meet edge to edge, and merge_world.py joins what crosses an edge.
Every square ends up as build/world/cells/<i>_<j>.json, in in-game metres:

    {"sea": true}                          nothing but open sea
    {"areas": [[tag, geometry], ...],      buildings, water, wood, grass, sand
     "lines": [[tag, geometry], ...],      motorway, street, rail centre lines
     "todo":  [[x, y], ...]}               open highway ends to finish by hand

A square already done is skipped, so an interrupted run carries on where it
stopped. Delete a square's file to build it again.
"""
import argparse, json, os, re, sys, time, traceback
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'build', 'world')
CELLS = os.path.join(OUT, 'cells')

CELL = 512                    # m
MARGIN = 32                   # m traced beyond each side
GX0, GY1 = -12288, 12288      # top-left corner of the grid, in metres
NX, NY = 34, 44               # covers X -12288..5120, Y -10240..12288
SVG_MPPX = 0.25               # the SVG is the z6 image (0.5 m/px) enlarged 2x


def cell_box(i, j):
    x0 = GX0 + i * CELL; y1 = GY1 - j * CELL
    return x0, y1 - CELL, x0 + CELL, y1          # minx, miny, maxx, maxy


def svg_polygons(svg, X0, Ytop):
    """Every filled path of a vtracer SVG as (fill, shapely geometry in metres).

    vtracer writes cubic Béziers relative to a translate(); a path's further
    subpaths are its holes (and islands in them), so rings combine even-odd."""
    import numpy as np
    from shapely.geometry import Polygon
    t = np.linspace(0, 1, 5)[1:, None]
    out = []
    for m in re.finditer(r'<path d="([^"]+)" fill="(#[0-9A-Fa-f]{6})"(?: transform="translate\(([-\d.]+),([-\d.]+)\)")?', svg):
        d, fill = m.group(1), m.group(2).upper()
        tx, ty = float(m.group(3) or 0), float(m.group(4) or 0)
        geom = None
        for sub in re.split(r'(?=M)', d):
            nums = [float(v) for v in re.findall(r'-?\d+(?:\.\d+)?(?:e-?\d+)?', sub)]
            if len(nums) < 2: continue
            cmds = re.findall(r'[MLCZ]', sub)
            pts = [(nums[0], nums[1])]; k = 2
            for c in cmds[1:]:
                if c == 'C':
                    p0 = np.array(pts[-1]); p1, p2, p3 = (np.array(nums[k + 2 * i:k + 2 * i + 2]) for i in range(3)); k += 6
                    seg = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3
                    pts += [tuple(q) for q in seg]
                elif c == 'L':
                    pts.append((nums[k], nums[k + 1])); k += 2
            if len(pts) < 4: continue
            ring = Polygon([(X0 + (x + tx) * SVG_MPPX, Ytop - (y + ty) * SVG_MPPX) for x, y in pts]).buffer(0)
            if ring.is_empty: continue
            geom = ring if geom is None else geom.symmetric_difference(ring)
        if geom is not None and not geom.is_empty: out.append((fill, geom))
    return out


def build_cell(ij):
    i, j = ij
    path = f'{CELLS}/{i}_{j}.json'
    if os.path.exists(path): return ij, 'done'
    import numpy as np, cv2
    from shapely.geometry import box, mapping, shape, LineString, MultiPolygon, Polygon
    from shapely.ops import unary_union
    import vectorize_gtadb as V
    from derive_features import classes_of, derive
    t0 = time.time()
    minx, miny, maxx, maxy = cell_box(i, j)
    X0, Ytop = minx - MARGIN, maxy + MARGIN
    px = int((CELL + 2 * MARGIN) / V.MPPX)                       # 1152 source px
    img = V.stitch(X0, Ytop, px, px)
    # open sea: every pixel within a few shades of the sea colours
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    sea = cv2.cvtColor(np.uint8([[[176, 144, 47], [196, 168, 82]]]), cv2.COLOR_BGR2LAB)[0].astype(np.float32)
    near_sea = (((lab[:, None, :] - sea[None]) ** 2).sum(-1).min(1) < 15 ** 2)
    if near_sea.mean() > 0.999:
        json.dump({'sea': True}, open(path, 'w')); return ij, 'sea'
    work = f'{OUT}/tmp/{i}_{j}'; os.makedirs(work, exist_ok=True)
    svg_path = f'{work}/cell.svg'
    V.vectorize_native(img, svg_path)
    size = px * V.UP                                            # 2304 SVG px
    core = box(minx, miny, maxx, maxy)

    # lines: roads and rail derived from the shapes
    feats = derive(f'{i}_{j}', work, svg_path=svg_path, X0=X0, Ytop=Ytop, size=size, buildings=False, review=False)
    M = 111320.0
    lines, todo = [], []
    for f in feats:
        g = f['geometry']; c = f['properties']['class']
        if g['type'] == 'Point':
            x, y = g['coordinates'][0] * M, g['coordinates'][1] * M
            if core.contains(shape({'type': 'Point', 'coordinates': [x, y]})): todo.append([round(x, 2), round(y, 2)])
            continue
        if g['type'] != 'LineString' or c not in ('motorway', 'street', 'rail'): continue
        ln = LineString([(a * M, b * M) for a, b in g['coordinates']]).intersection(core)
        for part in getattr(ln, 'geoms', [ln]):
            if part.geom_type == 'LineString' and part.length > 0.5:
                lines.append([c, [[round(x, 2), round(y, 2)] for x, y in part.coords]])

    # the elevated railway is roof-coloured: what lies along it is no building
    from shapely.geometry import MultiLineString
    rails = [LineString([(a * M, b * M) for a, b in f['geometry']['coordinates']]) for f in feats
             if f['properties']['class'] == 'rail' and f['geometry']['type'] == 'LineString']
    rail_zone = unary_union([r.buffer(10) for r in rails]) if rails else None

    # areas: the shapes themselves, by colour class
    greens = json.load(open(os.path.join(V.BUILD, 'vector-greens.json')))['green_rgb']
    def green_kind(fill):
        r, g, b = int(fill[1:3], 16), int(fill[3:5], 16), int(fill[5:7], 16)
        d = [(r - c[0]) ** 2 + (g - c[1]) ** 2 + (b - c[2]) ** 2 for c in greens]
        # the darker, more saturated green is the forest; the other open green
        dark = min(range(2), key=lambda k: sum(greens[k]))
        return 'wood' if d.index(min(d)) == dark else 'grass'
    svg = open(svg_path).read()
    shapes = svg_polygons(svg, X0, Ytop)
    cls = classes_of(sorted({f for f, _ in shapes}))
    by_kind = {}
    for fill, geom in shapes:
        k = cls[fill]
        if k == 'green': k = green_kind(fill)
        if k not in ('building', 'water', 'wood', 'grass', 'sand'): continue
        by_kind.setdefault(k, []).append(geom)
    areas = []
    for k, geoms in by_kind.items():
        if k == 'building':
            out = simplify_buildings(geoms, rail_zone)
        else:
            # one colour class is one area: neighbouring shapes of the same
            # kind (shades the vectoriser kept apart) become one
            u = unary_union([g.buffer(0.05) for g in geoms]).buffer(-0.05)
            # strips under 3 m (2 m for water) are edge fringes: highway
            # cream reads as sand, verges as grass
            th = 1.0 if k == 'water' else 1.5
            out = [g.simplify(0.5) for g in getattr(u, 'geoms', [u]) if not g.buffer(-th).is_empty]
        for g in out:
            g = g.intersection(core)
            for part in getattr(g, 'geoms', [g]):
                if part.geom_type != 'Polygon' or part.area < (12 if k == 'building' else 25): continue
                areas.append([k, mapping(round_geom(part))])
    json.dump({'areas': areas, 'lines': lines, 'todo': todo}, open(path, 'w'))
    for f in os.listdir(work): os.remove(f'{work}/{f}')
    os.rmdir(work)
    return ij, f'{len(areas)} areas, {len(lines)} lines, {time.time() - t0:.0f}s'


def safe(ij):
    try: return build_cell(ij)
    except Exception: return ij, 'FAILED\n' + traceback.format_exc()


def round_geom(g):
    from shapely.geometry import Polygon
    return Polygon([(round(x, 2), round(y, 2)) for x, y in g.exterior.coords],
                   [[(round(x, 2), round(y, 2)) for x, y in r.coords] for r in g.interiors])


def simplify_buildings(geoms, rail_zone=None):
    """Roof faces to buildings with square walls.

    Roofs are drawn in several tones (towers in steps, hip roofs as
    triangles, equipment on top), so one building arrives as several faces.
    A face of 150 m² or more is a building of its own; a smaller one joins
    the neighbour it shares the longest edge with (equipment its roof, the
    triangles of a hip roof each other), and a small one with no neighbour is
    a small house. Courtyards under 50 m² are filled. Strips narrower than 3 m
    are outline slivers and go, and so does whatever lies along the elevated
    railway (rail_zone), which is a line of its own. Each building is then
    squared (trace_gtadb.rectilinear: walls on the building's own axis, steps
    under 1.5 m dropped); one that is not right-angled (round, diagonal) keeps
    its outline simplified to 0.5 m."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from shapely.strtree import STRtree
    polys = []
    for g in geoms:
        polys += [p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon' and p.area >= 2]
    if rail_zone is not None and not rail_zone.is_empty:
        polys = [p for p in polys if p.intersection(rail_zone).area < 0.7 * p.area]
    tree = STRtree(polys); parent = list(range(len(polys))); size = [p.area for p in polys]
    def root(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a in sorted(range(len(polys)), key=lambda a: polys[a].area):
        if size[root(a)] >= 150: continue
        p = polys[a]; pb = p.buffer(0.3); best, best_len = None, 0.0
        for b in tree.query(pb):
            if root(b) == root(a): continue
            shared = pb.intersection(polys[b].boundary).length
            if shared > best_len: best, best_len = b, shared
        if best is not None and best_len > 0.5:
            ra, rb = root(a), root(best); parent[ra] = rb; size[rb] += size[ra]
    groups = {}
    for a in range(len(polys)): groups.setdefault(root(a), []).append(a)
    out = []
    for members in groups.values():
        u = polys[members[0]] if len(members) == 1 else unary_union([polys[a].buffer(0.3) for a in members]).buffer(-0.3)
        for g in getattr(u, 'geoms', [u]):
            if g.geom_type != 'Polygon' or g.is_empty: continue
            g = Polygon(g.exterior, [r for r in g.interiors if Polygon(r).area >= 50])
            if g.area < 12 or g.buffer(-1.5).is_empty: continue          # sliver
            r = g.minimum_rotated_rectangle
            e = sorted(np.hypot(*np.diff(np.array(r.exterior.coords)[:3], axis=0).T))
            if e[1] > 100 and e[1] > 6 * e[0] and e[0] < 25: continue     # a viaduct band
            out.append(square(g) or g.simplify(0.5))
    return out


def square(g, mppx=0.25):
    """The building squared on its own axis, or None if it is not right-angled."""
    import cv2
    from shapely.geometry import Polygon
    from trace_gtadb import rectilinear
    minx, miny, maxx, maxy = g.bounds
    W = int((maxx - minx) / mppx) + 9; H = int((maxy - miny) / mppx) + 9
    if W * H > 4_000_000: return None
    to_px = lambda c: np.round([[(x - minx) / mppx + 4, (maxy - y) / mppx + 4] for x, y in c]).astype(np.int32)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [to_px(g.exterior.coords)], 1)
    for r in g.interiors: cv2.fillPoly(m, [to_px(r.coords)], 0)
    c = rectilinear(m.astype(bool), mppx)
    if c is None: return None
    p = Polygon([(minx + (x - 4) * mppx, maxy - (y - 4) * mppx) for x, y in c]).buffer(0)
    if p.geom_type != 'Polygon' or p.is_empty: return None
    if p.intersection(g).area / max(p.union(g).area, 1e-9) < 0.85: return None
    return p


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--only', nargs='*', default=[])
    a = ap.parse_args()
    os.makedirs(CELLS, exist_ok=True)
    jobs = [tuple(map(int, s.split(','))) for s in a.only] or [(i, j) for j in range(NY) for i in range(NX)]
    t0 = time.time(); n = 0
    with Pool(a.workers, maxtasksperchild=8) as pool:
        for ij, msg in pool.imap_unordered(safe, jobs):
            n += 1
            print(f'[{n}/{len(jobs)} {time.time() - t0:6.0f}s] {ij[0]},{ij[1]}: {msg}', flush=True)
