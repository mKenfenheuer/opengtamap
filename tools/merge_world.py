#!/usr/bin/env python3
"""Joins the squares built by build_world.py into one OpenStreetMap database.

    python3 tools/merge_world.py [--db osm/leonida.db] [--force]

What crosses a square's edge arrives in pieces, one per square:
- areas of one kind that meet across an edge become one (buildings always;
  water, wood, grass and sand unless the joined area would exceed 6,000
  points, which would make it slow to edit; those keep a seam);
- a road or railway cut by the edge has an end on each side; ends of the same
  class within 4 m of each other across the edge become one node.
Then every chain of road pieces meeting end to end without a junction
becomes one way, junctions are nodes shared by all their roads, and an area
with holes is a multipolygon relation.

Tags: highway=motorway, highway=residential (every street; reclassify in the
editor), railway=rail, building=yes, natural=water, natural=wood,
landuse=grass, natural=sand. An open highway end gets fixme=*.

The database is what the editor (osm/server.py) edits. An existing one is
never overwritten without --force, which first copies it to <db>.bak.
"""
import argparse, glob, json, math, os, shutil, sys, time
import numpy as np
from shapely.geometry import shape, Polygon, LineString, Point
from shapely.ops import unary_union
from shapely.strtree import STRtree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'osm'))
from build_world import CELLS, CELL, GX0, GY1
import osmdb

M = 111320.0
AREA_TAGS = {'building': {'building': 'yes'}, 'water': {'natural': 'water'}, 'wood': {'natural': 'wood'},
             'grass': {'landuse': 'grass'}, 'sand': {'natural': 'sand'}}
LINE_TAGS = {'motorway': {'highway': 'motorway'}, 'street': {'highway': 'residential'}, 'rail': {'railway': 'rail'}}


def on_grid(v, origin):
    """Distance of coordinate v to the nearest grid line."""
    r = (v - origin) % CELL
    return min(r, CELL - r)


def touches_edge(g, eps=0.05):
    minx, miny, maxx, maxy = g.bounds
    return any(on_grid(v, GX0) < eps for v in (minx, maxx)) or any(on_grid(v, GY1) < eps for v in (miny, maxy))


def merge_areas(cells):
    by_kind = {}
    for d in cells:
        for k, g in d.get('areas', []):
            by_kind.setdefault(k, []).append(shape(g))
    out = []
    for k, geoms in by_kind.items():
        inner = [g for g in geoms if not touches_edge(g)]
        edge = [g for g in geoms if touches_edge(g)]
        out += [(k, g) for g in inner]
        if not edge: continue
        tree = STRtree(edge); parent = list(range(len(edge)))
        def root(a):
            while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
            return a
        for a, g in enumerate(edge):
            for b in tree.query(g.buffer(0.05)):
                if b != a and edge[b].distance(g) < 0.05: parent[root(b)] = root(a)
        groups = {}
        for a in range(len(edge)): groups.setdefault(root(a), []).append(a)
        for members in groups.values():
            parts = [edge[a] for a in members]
            if len(parts) == 1: out.append((k, parts[0])); continue
            u = unary_union([p.buffer(0.03) for p in parts]).buffer(-0.03)
            pieces = [p for p in getattr(u, 'geoms', [u]) if p.geom_type == 'Polygon']
            npts = sum(len(p.exterior.coords) + sum(len(r.coords) for r in p.interiors) for p in pieces)
            if k != 'building' and npts > 6000:
                out += [(k, p) for p in parts]                        # too big to edit: keep the seam
            else:
                out += [(k, p.simplify(0.2)) for p in pieces]
    return out


def merge_lines(cells):
    """Road pieces -> ways: ends joined across square edges, chains merged."""
    segs = []
    for d in cells:
        for c, coords in d.get('lines', []):
            segs.append([c, [tuple(p) for p in coords]])
    # ends on a square edge, paired with the nearest end of the same class
    # across it
    ends = [(si, e) for si, s in enumerate(segs) for e in (0, -1)
            if on_grid(s[1][e][0], GX0) < 0.05 or on_grid(s[1][e][1], GY1) < 0.05]
    if ends:
        P = np.array([segs[si][1][e] for si, e in ends]); tree = STRtree([Point(p) for p in P])
        used = set(); pairs = []
        for a, (si, e) in enumerate(ends):
            for b in tree.query(Point(P[a]).buffer(4.0)):
                if b <= a: continue
                sj, f = ends[b]
                if sj == si or segs[sj][0] != segs[si][0]: continue
                pairs.append((float(np.linalg.norm(P[a] - P[b])), a, b))
        for dist, a, b in sorted(pairs):
            if a in used or b in used: continue
            used |= {a, b}
            mid = tuple(((P[a] + P[b]) / 2).round(2))
            for idx in (a, b):
                si, e = ends[idx]; segs[si][1][e] = mid
    # chains: merge pieces meeting at a point that only they share
    key = lambda p: (round(p[0], 2), round(p[1], 2))
    at = {}
    for si, (c, pts) in enumerate(segs):
        for e in (0, -1): at.setdefault(key(pts[e]), []).append(si)
    alive = [True] * len(segs)
    changed = True
    while changed:
        changed = False
        for k_, members in list(at.items()):
            members = [m for m in members if alive[m]]
            at[k_] = members
            if len(members) != 2 or members[0] == members[1]: continue
            a, b = members
            if segs[a][0] != segs[b][0] or len(segs[a][1]) + len(segs[b][1]) > 1500: continue
            pa, pb = segs[a][1], segs[b][1]
            if key(pa[0]) == k_: pa = pa[::-1]
            if key(pb[-1]) == k_: pb = pb[::-1]
            if key(pa[-1]) != k_ or key(pb[0]) != k_: continue
            segs[a][1] = pa + pb[1:]; alive[b] = False
            far = key(pb[-1]); at[far] = [a if m == b else m for m in at.get(far, [])]
            at[k_] = []; changed = True
    return [s for s, ok in zip(segs, alive) if ok and len(s[1]) >= 2]


def write_db(path, areas, lines, todo):
    db = osmdb.connect_sqlite(path)
    ts = osmdb.now()
    db.execute('BEGIN')
    db.execute("INSERT INTO changesets (id, tags, created, closed) VALUES (1, ?, ?, ?)",
               (json.dumps({'comment': 'Vectorised from the GTADB map tiles (CC BY 4.0)', 'source': 'GTADB map tiles'}), ts, ts))
    nid = [0]; wid = [0]; rid = [0]
    node_at = {}
    def node(x, y, tags=None, shared=True):
        k = (round(x / M, 7), round(y / M, 7))
        if shared and k in node_at: return node_at[k]
        nid[0] += 1; i = nid[0]
        db.execute('INSERT INTO nodes (id, lat, lon, tags, timestamp) VALUES (?,?,?,?,?)',
                   (i, k[1], k[0], json.dumps(tags) if tags else None, ts))
        db.execute('INSERT INTO node_box VALUES (?,?,?,?,?)', (i, k[1], k[1], k[0], k[0]))
        if shared: node_at[k] = i
        return i
    def way(node_ids, tags):
        wid[0] += 1; i = wid[0]
        db.execute('INSERT INTO ways (id, tags, timestamp) VALUES (?,?,?)', (i, json.dumps(tags) if tags else None, ts))
        db.executemany('INSERT INTO way_nodes VALUES (?,?,?)', [(i, s, n) for s, n in enumerate(node_ids)])
        return i
    def ring(coords):
        c = list(coords)[:-1]
        ids = [node(x, y) for x, y in c]
        # consecutive duplicates after rounding
        ids = [n for j, n in enumerate(ids) if j == 0 or n != ids[j - 1]]
        if len(ids) >= 2 and ids[0] == ids[-1]: ids.pop()
        return ids + ids[:1] if len(ids) >= 3 else None
    # roads first, so junction nodes are shared between them
    for c, pts in lines:
        ids = [node(x, y) for x, y in pts]
        ids = [n for j, n in enumerate(ids) if j == 0 or n != ids[j - 1]]
        if len(ids) >= 2: way(ids, LINE_TAGS[c])
    n_rel = 0
    for k, g in areas:
        for p in getattr(g, 'geoms', [g]):
            if p.geom_type != 'Polygon' or p.is_empty: continue
            outer = ring(p.exterior.coords)
            if not outer: continue
            holes = [r for r in (ring(h.coords) for h in p.interiors) if r]
            if not holes:
                way(outer, AREA_TAGS[k]); continue
            members = [('way', way(outer, None), 'outer')] + [('way', way(h, None), 'inner') for h in holes]
            rid[0] += 1; n_rel += 1
            db.execute('INSERT INTO relations (id, tags, timestamp) VALUES (?,?,?)',
                       (rid[0], json.dumps({'type': 'multipolygon', **AREA_TAGS[k]}), ts))
            db.executemany('INSERT INTO relation_members VALUES (?,?,?,?,?)',
                           [(rid[0], s, t, r, role) for s, (t, r, role) in enumerate(members)])
    # open highway ends: the nearest road node gets the fixme
    for x, y in todo:
        k = (round(x / M, 7), round(y / M, 7))
        r = 3 / M
        row = db.execute('SELECT id FROM node_box WHERE minlat > ? AND maxlat < ? AND minlon > ? AND maxlon < ? LIMIT 1',
                         (k[1] - r, k[1] + r, k[0] - r, k[0] + r)).fetchone()
        tag = {'fixme': 'open highway end: connect or finish by hand'}
        if row: db.execute('UPDATE nodes SET tags = ? WHERE id = ?', (json.dumps(tag), row[0]))
        else: node(x, y, tag, shared=False)
    db.execute('COMMIT')
    print(f'{nid[0]} nodes, {wid[0]} ways, {n_rel} relations -> {path}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default=os.path.join(ROOT, 'osm', 'leonida.db'))
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    if os.path.exists(a.db):
        if not a.force: sys.exit(f'{a.db} exists and may hold edits; pass --force to replace it (it is copied to .bak first)')
        shutil.copy(a.db, a.db + '.bak')
        for suffix in ('', '-wal', '-shm'):
            if os.path.exists(a.db + suffix): os.remove(a.db + suffix)
    t0 = time.time()
    cells = [json.load(open(f)) for f in sorted(glob.glob(f'{CELLS}/*.json'))]
    print(f'{len(cells)} squares, {sum(1 for c in cells if c.get("sea"))} open sea')
    areas = merge_areas(cells); print(f'{len(areas)} areas ({time.time() - t0:.0f}s)')
    lines = merge_lines(cells); print(f'{len(lines)} road and rail ways ({time.time() - t0:.0f}s)')
    todo = [p for c in cells for p in c.get('todo', [])]
    write_db(a.db, areas, lines, todo)
    print(f'done in {time.time() - t0:.0f}s')
