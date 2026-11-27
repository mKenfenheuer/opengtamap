#!/usr/bin/env python3
"""Level crossings where the new railways cross roads, and the elevated
transit lines lifted onto their own layer.

    python3 ml/rail_crossings.py DB OUT.osc

Where a railway=rail way and a road (not a motorway: those cross over or
under the tracks) cross without sharing a node, a node tagged
railway=level_crossing goes into both at the crossing. Metrorail and
Metromover run elevated: their ways get layer=1, so roads below them do not
count as crossings. Only ways still as the models drew them (ogm:review)
are changed; a crossing with a road a mapper has edited is left out.
"""
import argparse, json, sqlite3
from collections import defaultdict
from xml.sax.saxutils import quoteattr

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString

M = 111320.0
SKIP_ROADS = {'motorway', 'motorway_link', 'trunk', 'trunk_link', 'footway', 'path', 'cycleway', 'steps', 'pedestrian'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('out')
    a = ap.parse_args()
    db = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
    ways = {}
    for i, v, t in db.execute("SELECT id, version, tags FROM ways WHERE visible = 1 AND (tags LIKE '%\"railway\"%' OR tags LIKE '%\"highway\"%')"):
        ways[i] = {'v': v, 't': json.loads(t), 'ids': [], 'xy': []}
    for w, n, lon, lat in db.execute('''SELECT wn.way_id, wn.node_id, n.lon, n.lat FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id
                                        JOIN ways w ON w.id = wn.way_id WHERE w.visible = 1 AND (w.tags LIKE '%"railway"%' OR w.tags LIKE '%"highway"%')
                                        ORDER BY wn.way_id, wn.seq'''):
        ways[w]['ids'].append(n); ways[w]['xy'].append((lon * M, lat * M))
    free = lambda w: 'ogm:review' in ways[w]['t']
    rails = [w for w, d in ways.items() if d['t'].get('railway') == 'rail' and len(d['ids']) >= 2]
    roads = [w for w, d in ways.items() if d['t'].get('highway') and d['t'].get('highway') not in SKIP_ROADS
             and d['t'].get('area') != 'yes' and len(d['ids']) >= 2 and not d['t'].get('bridge') and not d['t'].get('tunnel')]
    segs, owner = [], []
    for w in rails:
        xy = ways[w]['xy']
        for k in range(len(xy) - 1):
            segs.append(LineString([xy[k], xy[k + 1]])); owner.append((w, k))
    tree = STRtree(segs)
    inserts = defaultdict(list)                       # way -> [(segment index, fraction, node key)]
    crossings, skipped = [], 0
    for r in roads:
        xy = ways[r]['xy']; ids = ways[r]['ids']
        for k in range(len(xy) - 1):
            s = LineString([xy[k], xy[k + 1]])
            for j in tree.query(s):
                rw, rk = owner[j]
                if set(ids[k:k + 2]) & set(ways[rw]['ids'][rk:rk + 2]): continue      # they share a node already
                p = s.intersection(segs[j])
                if p.is_empty or p.geom_type != 'Point': continue
                if not (free(r) and free(rw)): skipped += 1; continue
                key = len(crossings); crossings.append((p.x, p.y))
                inserts[r].append((k, s.project(p) / max(s.length, 1e-9), key))
                inserts[rw].append((rk, segs[j].project(p) / max(segs[j].length, 1e-9), key))
    elevated = [w for w, d in ways.items() if d['t'].get('railway') in ('light_rail', 'monorail') and free(w) and d['t'].get('layer') != '1']

    tag = lambda t: ''.join(f'<tag k={quoteattr(k)} v={quoteattr(str(v))}/>' for k, v in t.items())
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/rail_crossings.py">\n<create>\n')
        for key, (x, y) in enumerate(crossings):
            f.write(f'<node id="{-1 - key}" version="0" lat="{y / M:.9f}" lon="{x / M:.9f}">' + tag({'railway': 'level_crossing'}) + '</node>\n')
        f.write('</create>\n<modify>\n')
        for w in set(inserts) | set(elevated):
            d = ways[w]; ids = list(d['ids'])
            for k, frac, key in sorted(inserts.get(w, []), key=lambda x: (x[0], x[1]), reverse=True):
                ids.insert(k + 1, -1 - key)
            t = dict(d['t'])
            if w in elevated: t['layer'] = '1'
            f.write(f'<way id="{w}" version="{d["v"]}">' + ''.join(f'<nd ref="{n}"/>' for n in ids) + tag(t) + '</way>\n')
        f.write('</modify>\n</osmChange>\n')
    print(f'{len(crossings)} level crossings ({skipped} left out: roads or tracks a mapper edited), {len(elevated)} elevated transit ways on layer 1')


if __name__ == '__main__':
    main()
