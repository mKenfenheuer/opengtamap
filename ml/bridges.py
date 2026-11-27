#!/usr/bin/env python3
"""Bridges: roads and railways over water, motorways over what they cross.

    python3 ml/bridges.py DB OUT.osc

Over water: where a road or railway runs over a lake, river, canal or the
sea (outside the land the coastline encloses) for 6 m or more, that stretch,
3 m longer at each end for the abutments, becomes a bridge.

Overpasses: where a motorway (or motorway link) crosses another road or a
railway without a shared node, the motorway runs over it (as it does on the
GTA map): 15 m on either side of the crossing become a bridge. Two
motorways crossing are left alone; which one is on top is not known.

Stretches closer than 20 m merge. Each way is split at the ends of its
bridges (new nodes there; ends within 2 m of an existing node use that
node); the bridge pieces get bridge=yes and layer=1, the rest keep their
tags. Only ways still as the models drew them (ogm:review) are split.
"""
import argparse, json, os, sqlite3, sys
from collections import defaultdict
from xml.sax.saxutils import quoteattr

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, Point, box
from shapely.prepared import prep

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'osm'))
import map_import as MI

M = 111320.0
MIN_OVER, ABUT, PASS, MERGE, SNAP = 6.0, 3.0, 15.0, 20.0, 2.0
CARRIED = {'motorway', 'motorway_link', 'trunk', 'trunk_link', 'primary', 'primary_link', 'secondary', 'secondary_link',
           'tertiary', 'tertiary_link', 'residential', 'unclassified', 'service', 'living_street', 'road', 'track', 'busway'}


def merge(iv):
    iv = sorted(iv); out = []
    for a, b in iv:
        if out and a - out[-1][1] < MERGE: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return out


def split(ways, spans, on_tags, nid=-1, wid=-1):
    """Cut each way at the ends of its spans ([from, to] metres along it, merged
    already) and give the pieces on a span on_tags (a dict, or a function of
    the span and the way's tags). ways: id -> {'v', 't', 'ids', 'xy'}.
    Returns the osmChange lines: new nodes, new ways, modified ways, and the
    number of pieces on a span."""
    tag = lambda t: ''.join(f'<tag k={quoteattr(k)} v={quoteattr(str(v))}/>' for k, v in t.items())
    new_nodes, new_ways, mods = [], [], []
    n_bridges = 0
    for w, iv in spans.items():
        d = ways[w]; ln = LineString(d['xy'])
        iv = [x for x in iv if x[1] - x[0] >= MIN_OVER]
        if not iv: continue
        cum = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.array(d['xy']), axis=0).T))])
        cuts = sorted({round(x, 3) for ab in iv for x in ab[:2] if 0 < x < ln.length})
        pts = [(s, n, xy) for s, n, xy in zip(cum, d['ids'], d['xy'])]
        cut_nodes = {}
        for c in cuts:
            j = int(np.argmin(np.abs(cum - c)))
            if abs(cum[j] - c) <= SNAP: cut_nodes[c] = (cum[j], d['ids'][j], None)
            else:
                p = ln.interpolate(c)
                new_nodes.append(f'<node id="{nid}" version="0" lat="{p.y / M:.9f}" lon="{p.x / M:.9f}"/>')
                cut_nodes[c] = (c, nid, (p.x, p.y)); nid -= 1
        seq = sorted(pts + [v for v in cut_nodes.values() if v[2] is not None], key=lambda x: x[0])
        bounds = [0.0] + [cut_nodes[c][0] for c in cuts] + [ln.length]
        pieces = []
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            ids = [n for s, n, _ in seq if b0 - 1e-6 <= s <= b1 + 1e-6]
            ids = [n for i, n in enumerate(ids) if i == 0 or n != ids[i - 1]]
            if len(ids) < 2: continue
            mid = (b0 + b1) / 2
            on = next((x for x in iv if x[0] <= mid <= x[1]), None)
            pieces.append((ids, on))
        if not any(on for _, on in pieces): continue
        for k, (ids, on) in enumerate(pieces):
            t = dict(d['t'])
            if on: t.update(on_tags(on, d['t']) if callable(on_tags) else on_tags); n_bridges += 1
            body = ''.join(f'<nd ref="{n}"/>' for n in ids) + tag(t)
            if k == 0: mods.append(f'<way id="{w}" version="{d["v"]}">' + body + '</way>')
            else: new_ways.append(f'<way id="{wid}" version="0">' + body + '</way>'); wid -= 1
    return new_nodes, new_ways, mods, n_bridges


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('out')
    a = ap.parse_args()
    db = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
    import tiles, tempfile
    T = tiles.Tiles(a.db, tempfile.mkdtemp())

    ways = {}
    for i, v, t in db.execute("SELECT id, version, tags FROM ways WHERE visible = 1 AND (tags LIKE '%\"highway\"%' OR tags LIKE '%\"railway\"%')"):
        t = json.loads(t)
        if t.get('highway') in CARRIED and t.get('area') != 'yes' or t.get('railway') in ('rail', 'light_rail', 'monorail', 'subway', 'tram'):
            ways[i] = {'v': v, 't': t, 'ids': [], 'xy': []}
    for w, n, lon, lat in db.execute('''SELECT wn.way_id, wn.node_id, n.lon, n.lat FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id
                                        JOIN ways w ON w.id = wn.way_id WHERE w.visible = 1 ORDER BY wn.way_id, wn.seq'''):
        if w in ways: ways[w]['ids'].append(n); ways[w]['xy'].append((lon * M, lat * M))
    ways = {i: w for i, w in ways.items() if len(w['ids']) >= 2}
    free = lambda w: 'ogm:review' in ways[w]['t'] and not ways[w]['t'].get('bridge') and not ways[w]['t'].get('tunnel')

    # water: lakes, rivers, canals (ways and multipolygons) and the sea
    water = []
    for w, t in db.execute("SELECT id, tags FROM ways WHERE visible = 1 AND tags LIKE '%\"natural\": \"water\"%'"):
        c = db.execute('SELECT n.lon, n.lat FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id WHERE wn.way_id = ? ORDER BY wn.seq', (w,)).fetchall()
        if len(c) >= 4 and c[0] == c[-1]:
            p = shapely.geometry.Polygon([(x * M, y * M) for x, y in c]).buffer(0)
            if not p.is_empty: water.append(p)
    for (r,) in db.execute("SELECT id FROM relations WHERE visible = 1 AND tags LIKE '%\"natural\": \"water\"%' AND tags LIKE '%multipolygon%'"):
        p = T.multipolygon(db, r)
        if p is not None and not p.is_empty:
            water.append(shapely.transform(p, lambda c: np.column_stack([np.degrees(c[:, 0] / tiles.R) * M,
                                                                       np.degrees(2 * np.arctan(np.exp(c[:, 1] / tiles.R)) - np.pi / 2) * M])))
    land = MI.land_xy(a.db)
    land_p = prep(land)
    wtree = STRtree(water)

    spans = defaultdict(list)                       # way -> [[from, to]] metres along it
    n_water = n_pass = 0
    for w, d in ways.items():
        if not free(w): continue
        ln = LineString(d['xy'])
        parts = [ln.intersection(water[k]) for k in wtree.query(ln)]
        if not land_p.contains(ln): parts.append(ln.difference(land))
        for g in parts:
            for seg in getattr(g, 'geoms', [g]):
                if seg.geom_type != 'LineString' or seg.length < MIN_OVER: continue
                s0, s1 = ln.project(Point(seg.coords[0])), ln.project(Point(seg.coords[-1]))
                spans[w].append([max(min(s0, s1) - ABUT, 0), min(max(s0, s1) + ABUT, ln.length)]); n_water += 1

    # overpasses: motorways over what they cross
    segs, owner = [], []
    for w, d in ways.items():
        if d['t'].get('highway', '').startswith('motorway'): continue
        for k in range(len(d['xy']) - 1):
            segs.append(LineString(d['xy'][k:k + 2])); owner.append((w, k))
    stree = STRtree(segs)
    for w, d in ways.items():
        if not d['t'].get('highway', '').startswith('motorway') or not free(w): continue
        ln = LineString(d['xy'])
        for k in stree.query(ln):
            o, ok = owner[k]
            if set(d['ids']) & set(ways[o]['ids'][ok:ok + 2]): continue        # joined there: a junction, not a crossing
            p = ln.intersection(segs[k])
            if p.is_empty or p.geom_type != 'Point': continue
            s = ln.project(p)
            spans[w].append([max(s - PASS, 0), min(s + PASS, ln.length)]); n_pass += 1

    new_nodes, new_ways, mods, n_bridges = split(ways, {w: merge(iv) for w, iv in spans.items()}, {'bridge': 'yes', 'layer': '1'})
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/bridges.py">\n<create>\n')
        f.write('\n'.join(new_nodes + new_ways)); f.write('\n</create>\n<modify>\n'); f.write('\n'.join(mods))
        f.write('\n</modify>\n</osmChange>\n')
    print(f'{n_water} stretches over water, {n_pass} overpasses -> {n_bridges} bridges on {len(mods)} ways ({len(new_ways)} new pieces)')


if __name__ == '__main__':
    main()
