#!/usr/bin/env python3
"""Beaches, scrub and grass along the sea share the coastline.

    python3 ml/coast_share.py DB OUT.osc

The models drew land cover along the shore with outlines of its own: some
run out into the sea, some stop a few metres short of the coastline. As
with the islands (ml/water_islands.py), the shore should be one line.

Each land cover area (scrub, sand, beach, grass, wetland, wood, park,
farmland) within 20 m of the coastline is clipped to the land inside the
coastline, and where it stops short of the coast, grown up to it (only
within 10 m of the coast and where no other land cover or water lies).
Along the coast its outline then runs over the coastline's own nodes, so
the two share them. Elsewhere it keeps its nodes. Areas with more than a
quarter in the sea (often a small island whose old coastline is too small),
or that would fall apart, are left alone, as are areas in multipolygons
and everything a mapper has edited (only ogm:review). Nodes no longer used
go.
"""
import argparse, json, sqlite3
from collections import defaultdict
from xml.sax.saxutils import quoteattr

import numpy as np
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'osm'))
import map_import as MI

M = 111320.0
LAND = (('natural', 'scrub'), ('natural', 'sand'), ('natural', 'beach'), ('natural', 'wetland'), ('natural', 'wood'),
        ('landuse', 'grass'), ('landuse', 'farmland'), ('leisure', 'park'), ('natural', 'grassland'))
NEAR, GROW, ON, MAX_LOSS = 20.0, 10.0, 0.3, 0.25


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('out')
    a = ap.parse_args()
    db = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
    loc = {i: (lon * M, lat * M) for i, lon, lat in db.execute('SELECT id, lon, lat FROM nodes WHERE visible = 1')}
    nv = dict(db.execute('SELECT id, version FROM nodes WHERE visible = 1'))
    tagged = {i for (i,) in db.execute("SELECT id FROM nodes WHERE visible = 1 AND tags IS NOT NULL AND tags NOT IN ('', '{}')")}
    ways = {i: {'v': v, 't': json.loads(t) if t else {}} for i, v, t in db.execute('SELECT id, version, tags FROM ways WHERE visible = 1')}
    nodes = defaultdict(list)
    for w, n in db.execute('SELECT way_id, node_id FROM way_nodes ORDER BY way_id, seq'):
        if w in ways: nodes[w].append(n)
    in_rel = {ref for (ref,) in db.execute("SELECT m.ref FROM relation_members m JOIN relations r ON r.id = m.relation_id WHERE r.visible = 1 AND m.type = 'way'")}

    coast = [w for w, d in ways.items() if d['t'].get('natural') == 'coastline' and len(nodes[w]) >= 2]
    clines = [LineString([loc[n] for n in nodes[w]]) for w in coast]
    ctree = STRtree(clines)
    cn_ids = [n for w in coast for n in nodes[w]]
    cn_tree = cKDTree(np.array([loc[n] for n in cn_ids]))
    land = MI.land_xy(a.db)

    def poly(w):
        ids = nodes[w]
        if len(ids) < 4 or ids[0] != ids[-1]: return None
        p = Polygon([loc[n] for n in ids]).buffer(0)
        return p if p.geom_type == 'Polygon' and not p.is_empty else None

    is_land = lambda t: any(t.get(k) == v for k, v in LAND)
    covers = {w: p for w, d in ways.items() if (is_land(d['t']) or d['t'].get('natural') == 'water') and (p := poly(w)) is not None}
    ctree_cov = STRtree(list(covers.values())); cov_ids = list(covers)

    def coast_path(p0, p1):
        """Coastline node ids from the point nearest p0 to the one nearest p1, along one coastline way."""
        k = min(ctree.query(Point(p0).buffer(ON)), key=lambda k: clines[k].distance(Point(p0)), default=None)
        if k is None or clines[k].distance(Point(p1)) > ON: return None
        ln = clines[k]; s0, s1 = ln.project(Point(p0)), ln.project(Point(p1))
        ids = nodes[coast[k]]
        cum = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.array([loc[n] for n in ids]), axis=0).T))])
        lo, hi = min(s0, s1), max(s0, s1)
        inner = [ids[j] for j in range(len(ids)) if lo - 0.5 <= cum[j] <= hi + 0.5]
        return inner if s0 <= s1 else inner[::-1]

    new_nodes, mods, nid = [], [], -1
    stats = defaultdict(int)
    dead_candidates = set()
    for w, d in ways.items():
        if 'ogm:review' not in d['t'] or not is_land(d['t']) or w in in_rel: continue
        P = covers.get(w)
        if P is None or not ctree.query(P.buffer(NEAR)).size: continue
        if min(clines[k].distance(P) for k in ctree.query(P.buffer(NEAR))) > NEAR: continue
        band = unary_union([clines[k].buffer(GROW) for k in ctree.query(P.buffer(NEAR + GROW))])
        others = unary_union([covers[cov_ids[k]] for k in ctree_cov.query(P.buffer(GROW)) if cov_ids[k] != w])
        clip = P.intersection(land)
        if clip.area < (1 - MAX_LOSS) * P.area: stats['mostly in the sea'] += 1; continue
        # grown towards the coast: only pieces that touch both the area and the coastline, where nothing else lies
        coastl = unary_union([clines[k] for k in ctree.query(P.buffer(NEAR + GROW))])
        grow = P.buffer(GROW).intersection(band).intersection(land).difference(others).difference(P).buffer(0)
        grow = [g.simplify(1.0) for g in getattr(grow, 'geoms', [grow]) if not g.is_empty and g.distance(P) < 0.01 and g.distance(coastl) < ON]
        G = unary_union([clip] + grow).buffer(0)
        if G.geom_type == 'MultiPolygon':
            parts = sorted(G.geoms, key=lambda q: -q.area)
            if parts[1].area > 0.1 * parts[0].area: stats['falls apart'] += 1; continue
            G = parts[0]
        if G.is_empty or G.geom_type != 'Polygon': stats['falls apart'] += 1; continue
        if abs(G.area - P.area) < 1 and G.symmetric_difference(P).area < 2: stats['already right'] += 1; continue
        ring = list(G.exterior.coords)[:-1]
        on = [min((clines[k].distance(Point(c)) for k in ctree.query(Point(c).buffer(ON))), default=9) <= ON for c in ring]
        if all(on) or not any(on): stats['not along the coast'] += 1; continue
        # start the walk off the coast, so runs along it are whole
        s = on.index(False); ring = ring[s:] + ring[:s]; on = on[s:] + on[:s]
        orig = {loc[n]: n for n in nodes[w][:-1]}
        out = []
        k = 0
        while k < len(ring):
            if not on[k]:
                c = ring[k]
                n = orig.get(c)
                if n is None:
                    new_nodes.append(f'<node id="{nid}" version="0" lat="{c[1] / M:.9f}" lon="{c[0] / M:.9f}"/>'); n = nid; nid -= 1
                out.append(n); k += 1; continue
            j = k
            while j + 1 < len(ring) and on[j + 1]: j += 1
            path = coast_path(ring[k], ring[j])
            if path is None:                                  # over two coastline ways: the nearest coastline node for each point
                path = []
                for c in ring[k:j + 1]:
                    dd, q = cn_tree.query(c)
                    if dd <= 3: path.append(cn_ids[q])
            out += path; k = j + 1
        out = [n for i, n in enumerate(out) if i == 0 or n != out[i - 1]]
        if len(out) < 3: stats['too few nodes'] += 1; continue
        out.append(out[0])
        tag = ''.join(f'<tag k={quoteattr(k_)} v={quoteattr(str(v))}/>' for k_, v in d['t'].items())
        mods.append(f'<way id="{w}" version="{d["v"]}">' + ''.join(f'<nd ref="{n}"/>' for n in out) + tag + '</way>')
        dead_candidates |= set(nodes[w]) - set(out)
        nodes[w] = out
        stats['shares the coast'] += 1
    used = defaultdict(int)
    for w_, ids in nodes.items():
        for n in set(ids): used[n] += 1
    dead = sorted(n for n in dead_candidates if not used[n] and n not in tagged)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/coast_share.py">\n<create>\n')
        f.write('\n'.join(new_nodes)); f.write('\n</create>\n<modify>\n'); f.write('\n'.join(mods))
        f.write('\n</modify>\n<delete if-unused="true">\n'); f.write('\n'.join(f'<node id="{n}" version="{nv[n]}"/>' for n in dead))
        f.write('\n</delete>\n</osmChange>\n')
    print(dict(stats), f'{len(new_nodes)} new nodes, {len(dead)} nodes go')


if __name__ == '__main__':
    main()
