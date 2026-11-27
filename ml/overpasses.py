#!/usr/bin/env python3
"""Which of two crossing motorways runs on top.

    python3 ml/overpasses.py DB OUT.osc

ml/bridges.py lifts motorways over the streets and railways they cross, but
leaves two motorways (or motorway links) crossing alone. The game's map
shows which is on top: the upper road runs through the crossing unbroken,
while along the lower one its surface is cut by the upper road's edges. So
along each of the two lines, 14 m either side of the crossing, the map
(level 5, 1 m per pixel) is sampled every half metre and the changes in
brightness summed; the line with clearly less change (by a factor of 1.3)
is on top. Lines that cross at less than 30 degrees are not an overpass but
two lines drawn over one another, and are left out, as are crossings the
map does not decide.

The upper way gets a bridge 15 m either side of the crossing (split as in
ml/bridges.py) on the layer above the lower one: layer=1, or 2 where the
lower motorway is itself a bridge on layer 1. A bridge piece already there
only gets its layer raised. Only ways still as the models drew them
(ogm:review) change.
"""
import argparse, json, os, sqlite3, sys
from collections import Counter, defaultdict
from xml.sax.saxutils import quoteattr

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, Point

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'osm'))
import bridges as BR
import height_data as HD

M = 111320.0
PASS, HALF, RATIO, MIN_ANGLE = 15.0, 14.0, 1.3, 30.0


def layer(t):
    try: return int(t.get('layer', 0))
    except ValueError: return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('out')
    a = ap.parse_args()
    db = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
    ways = {}
    for i, v, t in db.execute("SELECT id, version, tags FROM ways WHERE visible = 1 AND tags LIKE '%\"highway\": \"motorway%'"):
        ways[i] = {'v': v, 't': json.loads(t), 'ids': [], 'xy': []}
    for w, n, lon, lat in db.execute('''SELECT wn.way_id, wn.node_id, n.lon, n.lat FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id
                                        JOIN ways w ON w.id = wn.way_id WHERE w.visible = 1 AND w.tags LIKE '%"highway": "motorway%'
                                        ORDER BY wn.way_id, wn.seq'''):
        ways[w]['ids'].append(n); ways[w]['xy'].append((lon * M, lat * M))
    ways = {i: w for i, w in ways.items() if len(w['ids']) >= 2}

    segs, own = [], []
    for w, d in ways.items():
        for k in range(len(d['xy']) - 1): segs.append(LineString(d['xy'][k:k + 2])); own.append((w, k))
    tree = STRtree(segs)
    unit = lambda w, k: (lambda v: v / np.hypot(*v))(np.array(ways[w]['xy'][k + 1]) - np.array(ways[w]['xy'][k]))

    def variation(img, x0, y1, p, d):
        q = np.array(p) + np.arange(-HALF, HALF + 0.01, 0.5)[:, None] * d
        c = np.clip((q[:, 0] - x0).astype(int), 0, img.shape[1] - 1); r = np.clip((y1 - q[:, 1]).astype(int), 0, img.shape[0] - 1)
        return float(np.abs(np.diff(img[r, c].astype(int).mean(1))).sum())

    stats = Counter()
    spans = defaultdict(list)                              # way -> [[from, to, layer]]
    raise_to = {}                                          # bridge piece -> layer
    for i, s in enumerate(segs):
        w, k = own[i]
        for j in tree.query(s):
            if j <= i: continue
            w2, k2 = own[j]
            if w2 == w or set(ways[w]['ids'][k:k + 2]) & set(ways[w2]['ids'][k2:k2 + 2]): continue
            p = s.intersection(segs[j])
            if p.is_empty or p.geom_type != 'Point': continue
            d1, d2 = unit(w, k), unit(w2, k2)
            if abs(d1 @ d2) > np.cos(np.radians(MIN_ANGLE)): stats['drawn over one another'] += 1; continue
            x0, y1 = p.x - 30, p.y + 30
            img = HD.level5('day', x0, y1, 60, 60)
            v1, v2 = variation(img, x0, y1, (p.x, p.y), d1), variation(img, x0, y1, (p.x, p.y), d2)
            if max(v1, v2) < RATIO * min(v1, v2): stats['map does not tell'] += 1; continue
            top, low = (w, w2) if v1 < v2 else (w2, w)
            want = layer(ways[low]['t']) + 1
            t = ways[top]['t']
            if 'ogm:review' not in t: stats['upper way edited by a mapper'] += 1; continue
            if t.get('bridge') and t['bridge'] != 'no':
                if layer(t) < want: raise_to[top] = max(raise_to.get(top, 0), want); stats['bridge raised'] += 1
                else: stats['already above'] += 1
                continue
            ln = LineString(ways[top]['xy']); sp = ln.project(p)
            spans[top].append([max(sp - PASS, 0), min(sp + PASS, ln.length), want]); stats['new bridge'] += 1

    merged = {}
    for w, iv in spans.items():
        iv.sort(); out = []
        for a_, b_, L in iv:
            if out and a_ - out[-1][1] < BR.MERGE: out[-1][1] = max(out[-1][1], b_); out[-1][2] = max(out[-1][2], L)
            else: out.append([a_, b_, L])
        merged[w] = out
    new_nodes, new_ways, mods, n = BR.split(ways, merged, lambda span, t: {'bridge': 'yes', 'layer': str(span[2])})
    tag = lambda t: ''.join(f'<tag k={quoteattr(k)} v={quoteattr(str(v))}/>' for k, v in t.items())
    for w, L in raise_to.items():
        if w in merged: continue
        d = ways[w]; t = dict(d['t']); t['layer'] = str(L)
        mods.append(f'<way id="{w}" version="{d["v"]}">' + ''.join(f'<nd ref="{x}"/>' for x in d['ids']) + tag(t) + '</way>')
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/overpasses.py">\n<create>\n')
        f.write('\n'.join(new_nodes + new_ways)); f.write('\n</create>\n<modify>\n'); f.write('\n'.join(mods))
        f.write('\n</modify>\n</osmChange>\n')
    print(dict(stats), f'-> {n} new bridge pieces, {len(raise_to)} raised, {len(mods)} ways modified')


if __name__ == '__main__':
    main()
