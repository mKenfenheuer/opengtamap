#!/usr/bin/env python3
"""Training regions for SAM-Road: 1 x 1 km of Miami drawn in the GTA map's style.

    python3 ml/make_regions.py build/ml/miami.pkl build/ml/regions --count 300

Each region is 2048 x 2048 px at 0.5 m per pixel (GTADB level 6), written in
the layout of SAM-Road's CityScale data:

    region_{i}_sat.png            the picture (make_tiles.render)
    region_{i}_refine_gt_graph.p  the road graph: {(row, col): [(row, col), ...]}

The graph is built from the OSM node ids, so roads that share a node meet in
exactly one point. It holds exactly the roads the picture draws
(make_tiles.is_road): no tunnels, parking aisles or driveways, which the GTA
map does not show. Edges are cut at the region's edge and split so no edge is
longer than 15 px.

With --areas each region also gets region_{i}_cls.png (the surface class of
every pixel, make_tiles.CLASSES) and region_{i}_bld.png (16 bit, one id per
building, 0 elsewhere), for the surface and building model.

Several extracts go into one set with --start, so their numbers follow on:

    python3 ml/make_regions.py build/ml/socal.pkl build/ml/regions --count 250 --start 300 --min-roads 15

--water picks regions by water instead of roads (a 1 km cell with a
coastline or at least --min-water of its area under water polygons, roads not
needed): islands in shallow bays and marsh channels, for the surface model.

    python3 ml/make_regions.py build/ml/glades.pkl build/ml/areas3 --count 150 --start 900 --water --areas
"""
import argparse, math, os, pickle, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_tiles as T

SIZE, M = 2048, 1024.0
T.SIZE, T.M = SIZE, M


def graph_of(feats, x0, y0):
    """Adjacency of the drawn roads, in (row, col) pixels."""
    loc = {}
    edges = set()
    for f in feats:
        if not T.is_road(f): continue
        refs, pts = f[2], f[3]
        for r, (x, y) in zip(refs, pts):
            loc[r] = ((x - x0) * T.PX, (y0 + M - y) * T.PX)
        for a, b in zip(refs[:-1], refs[1:]):
            if a != b: edges.add((min(a, b), max(a, b)))
    adj = {}
    def add(p, q):
        if p == q: return
        adj.setdefault(p, set()).add(q); adj.setdefault(q, set()).add(p)
    inside = lambda p: 0 <= p[0] < SIZE and 0 <= p[1] < SIZE
    for a, b in edges:
        pa, pb = np.array(loc[a]), np.array(loc[b])
        ia, ib = inside(pa), inside(pb)
        if not ia and not ib:
            # both ends outside: keep only if the segment crosses the region
            from shapely.geometry import LineString, box
            g = LineString([pa, pb]).intersection(box(0, 0, SIZE - 1, SIZE - 1))
            if g.is_empty or g.geom_type != 'LineString': continue
            pa, pb = np.array(g.coords[0]), np.array(g.coords[-1])
        elif not (ia and ib):
            from shapely.geometry import LineString, box
            g = LineString([pa, pb]).intersection(box(0, 0, SIZE - 1, SIZE - 1))
            if g.is_empty or g.geom_type != 'LineString': continue
            pa, pb = np.array(g.coords[0]), np.array(g.coords[-1])
        n = max(1, int(math.ceil(np.linalg.norm(pb - pa) / 15)))
        prev = None
        for k in range(n + 1):
            p = pa + (pb - pa) * k / n
            node = (int(round(p[1])), int(round(p[0])))               # (row, col)
            node = (min(max(node[0], 0), SIZE - 1), min(max(node[1], 0), SIZE - 1))
            if prev is not None: add(prev, node)
            prev = node
    return {k: sorted(v) for k, v in adj.items()}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('pkl'); ap.add_argument('out')
    ap.add_argument('--count', type=int, default=300)
    ap.add_argument('--seed', type=int, default=21)
    ap.add_argument('--start', type=int, default=0, help='number of the first region')
    ap.add_argument('--min-roads', type=int, default=40, help='roads a 1 km cell needs to be drawn')
    ap.add_argument('--areas', action='store_true', help='also write the surface classes and building ids')
    ap.add_argument('--water', action='store_true', help='pick cells by water instead of roads (with --areas)')
    ap.add_argument('--min-water', type=float, default=0.15, help='share of a cell under water polygons (--water)')
    a = ap.parse_args()
    d = pickle.load(open(a.pkl, 'rb'))
    feats = d['features']; grid = T.index(feats, cell=1024.0)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    # regions with enough road in them; interchanges weighted three times
    if a.water:
        from shapely.geometry import Polygon, box as sbox
        def wet(c, v):
            if any(feats[i][0] == 'coastline' for i in v): return True
            cell = sbox(c[0] * 1024.0, c[1] * 1024.0, (c[0] + 1) * 1024.0, (c[1] + 1) * 1024.0)
            area = 0.0
            for i in v:
                f = feats[i]
                ring = f[3] if f[0] == 'water' and f[2] is not None and f[2][0] == f[2][-1] else f[3][0] if f[0] == 'water_mp' else None
                if ring is None or len(ring) < 3: continue
                g = Polygon(ring).buffer(0)
                area += g.intersection(cell).area
            return area >= a.min_water * cell.area
        cells = [c for c, v in grid.items() if sum(1 for i in v if feats[i][0] == 'road') >= a.min_roads and wet(c, v)]
        big = []
    else:
        cells = [c for c, v in grid.items() if sum(1 for i in v if feats[i][0] == 'road') >= a.min_roads]
        big = [c for c in cells if sum(1 for i in grid[c] if feats[i][0] == 'road' and feats[i][1].get('highway', '').startswith('motorway')) >= 4]
    order = list(rng.permutation(len(big + big + cells)))
    pool = big + big + cells
    done, used = 0, set()
    for k in order:
        if done >= a.count: break
        c = pool[k]
        if c in used: continue
        used.add(c)
        x0, y0 = c[0] * 1024.0, c[1] * 1024.0
        near = set()
        for cx in range(c[0] - 1, c[0] + 2):
            for cy in range(c[1] - 1, c[1] + 2):
                near.update(grid.get((cx, cy), []))
        tf = [feats[i] for i in sorted(near)]
        T.LABELS = {} if a.areas else None
        img, _ = T.render(tf, x0, y0, rng)
        g = graph_of(tf, x0, y0)
        if len(g) < 50 and not a.water: continue
        n = a.start + done
        cv2.imwrite(f'{a.out}/region_{n}_sat.png', img)
        pickle.dump(g, open(f'{a.out}/region_{n}_refine_gt_graph.p', 'wb'))
        if a.areas:
            cv2.imwrite(f'{a.out}/region_{n}_cls.png', T.LABELS['cls'])
            cv2.imwrite(f'{a.out}/region_{n}_bld.png', np.clip(T.LABELS['bld'], 0, 65535).astype(np.uint16))
        done += 1
        if done % 25 == 0: print(done, 'regions', flush=True)
    print(f'{done} regions -> {a.out}')
