#!/usr/bin/env python3
"""Railways, Metrorail and Metromover from the Yanis community map, as an
osmChange that replaces the railways of the first vectorised import.

    python3 ml/rail_detect.py DB DATA_DIR OUT.osc [--draw DIR]

DATA_DIR is ml/height_data.py's output (grid.json); the Yanis V18 map is
read at full resolution (level 5, 1 m per pixel). Its legend draws

    railways      purple   (132, 36, 132) RGB    -> railway=rail
    Metrorail     magenta  (204, 52, 164) RGB, as a pair of lines
    Metromover    pink     (220, 124, 172) RGB, a single line

Metrorail and Metromover are found together, as one transit mask, and told
apart per line by how much magenta lies along it (railway=light_rail or
railway=monorail).

Each mask is closed over small gaps, cut into its connected pieces, and
each piece is thinned to its centre line (skimage) and turned into a graph
(sknw): junctions become shared nodes (switches), spurs under 20 m are cut
off, pieces under 60 m dropped (the dashes of county borders, stray
pixels). Lines are smoothed (Gaussian of 4 m, junctions kept in place) and
simplified to 0.4 m.

The old railways (changeset 1, the vectorised import) are deleted with
their nodes, unless a mapper has edited them. Everything new carries
ogm:review=model and source=OpenGTAMap model (Yanis GTA VI Community Map).
"""
import argparse, json, os, sqlite3, sys
from collections import Counter, defaultdict
from xml.sax.saxutils import quoteattr

import cv2, numpy as np
import sknw
from scipy import ndimage
from skimage.morphology import skeletonize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import height_data as HD
import smooth_areas as SM

M = 111320.0
PX = 1.0                                   # level 5: 1 m per pixel
SPUR, MIN_LEN = 20.0, 60.0
REVIEW = {'source': 'OpenGTAMap model (Yanis GTA VI Community Map)', 'ogm:review': 'model'}


def masks(y):
    y = y.astype(np.int16)
    near = lambda bgr, tol: np.abs(y - np.array(bgr)).max(2) <= tol
    rail = near((132, 36, 132), 30)
    magenta = near((164, 52, 204), 30)
    pink = near((172, 124, 220), 20)
    return rail, magenta | pink, magenta


def graph_lines(mask, close):
    """Centre lines of a mask as [(polyline in pixel (row, col), start node key, end node key)]."""
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    lab, n = ndimage.label(m, structure=np.ones((3, 3)))
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None: continue
        r0, c0 = sl[0].start, sl[1].start
        piece = lab[sl] == i
        if max(piece.shape) * PX < MIN_LEN: continue
        sk = skeletonize(np.pad(piece, 1))
        g = sknw.build_sknw(sk, multi=False)
        # cut spurs: an edge that ends in a node of degree 1 and is short
        changed = True
        while changed:
            changed = False
            for a, b in list(g.edges()):
                e = g[a][b]
                if (g.degree(a) == 1 or g.degree(b) == 1) and g.number_of_edges() > 1 and e['weight'] * PX < SPUR:
                    g.remove_edge(a, b); changed = True
            for v in [v for v in g.nodes() if g.degree(v) == 0]: g.remove_node(v)
        if g.number_of_edges() == 0: continue
        total = sum(g[a][b]['weight'] for a, b in g.edges()) * PX
        if total < MIN_LEN: continue
        key = lambda v: (i, v)
        for a, b in g.edges():
            pts = g[a][b]['pts'].astype(float)
            pa, pb = g.nodes[a]['o'], g.nodes[b]['o']
            if np.hypot(*(pts[0] - pa)) > np.hypot(*(pts[0] - pb)): pts = pts[::-1]
            line = np.vstack([pa, pts, pb]) - 1 + [r0, c0]
            out.append((line, key(a), key(b)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('data'); ap.add_argument('out'); ap.add_argument('--draw')
    a = ap.parse_args()
    g = json.load(open(f'{a.data}/grid.json'))
    X0, Y1 = g['X0'], g['Y1']
    W, H = int(g['width'] * g['px']), int(g['height'] * g['px'])
    y = HD.level5('yanis,18', X0, Y1, W, H)
    rail, transit, magenta = masks(y)
    del y
    print('mask pixels: rail', int(rail.sum()), 'transit', int(transit.sum()), flush=True)

    lines = []                                              # (kind, xy metres, start key, end key)
    for kind, mk, close in (('rail', rail, 3), ('transit', transit, 9)):
        for ln, ka, kb in graph_lines(mk, close):
            xy = np.column_stack([X0 + (ln[:, 1] + 0.5) * PX, Y1 - (ln[:, 0] + 0.5) * PX])
            t = kind
            if kind == 'transit':
                rr = np.clip(ln[:, 0].astype(int), 0, H - 1); cc = np.clip(ln[:, 1].astype(int), 0, W - 1)
                near_m = cv2.dilate(magenta[min(rr):max(rr) + 9, min(cc):max(cc) + 9].astype(np.uint8), np.ones((9, 9), np.uint8))
                hits = near_m[rr - min(rr), cc - min(cc)].mean() if near_m.size else 0
                t = 'light_rail' if hits > 0.3 else 'monorail'
            lines.append((t, xy, (kind,) + ka, (kind,) + kb))
    print('lines:', dict(Counter(t for t, *_ in lines)), flush=True)

    # smooth, junctions pinned; shared end nodes by key
    new_nodes, new_ways, nid, wid = [], [], -1, -1
    end_id = {}
    def node(x, yy):
        nonlocal nid
        new_nodes.append(f'<node id="{nid}" version="0" lat="{yy / M:.9f}" lon="{x / M:.9f}"/>'); nid -= 1
        return nid + 1
    tag = lambda t: ''.join(f'<tag k={quoteattr(k)} v={quoteattr(str(v))}/>' for k, v in t.items())
    km = Counter()
    for t, xy, ka, kb in lines:
        if len(xy) < 2: continue
        sm = SM.smooth(xy, False, 4.0, step=1.0, tol=0.4) if np.hypot(*np.diff(xy, axis=0).T).sum() > 20 else None
        sm = sm if sm is not None and len(sm) >= 2 else np.array(LineStringCoords(xy))
        ids = []
        for k, (x, yy) in enumerate(sm):
            if k == 0 or k == len(sm) - 1:
                key = ka if k == 0 else kb
                if key not in end_id: end_id[key] = node(*xy[0] if k == 0 else xy[-1])
                ids.append(end_id[key])
            else:
                ids.append(node(x, yy))
        ids = [n for i, n in enumerate(ids) if i == 0 or n != ids[i - 1]]
        if len(ids) < 2: continue
        tags = {'railway': t, **REVIEW}
        if t == 'light_rail': tags['name'] = 'Metrorail'
        if t == 'monorail': tags['name'] = 'Metromover'
        for s in range(0, len(ids) - 1, 1899):
            new_ways.append(f'<way id="{wid}" version="0">' + ''.join(f'<nd ref="{n}"/>' for n in ids[s:s + 1900]) + tag(tags) + '</way>'); wid -= 1
        km[t] += np.hypot(*np.diff(sm, axis=0).T).sum() / 1000

    # the old railways go
    db = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
    old = [(i, v) for i, v, t in db.execute("SELECT id, version, tags FROM ways WHERE visible = 1 AND changeset = 1 AND tags LIKE '%\"railway\"%'")]
    old_ids = {i for i, _ in old}
    used = Counter()
    for (w, n) in db.execute('SELECT wn.way_id, wn.node_id FROM way_nodes wn JOIN ways w ON w.id = wn.way_id WHERE w.visible = 1'):
        if w not in old_ids: used[n] += 1
    dead = {}
    for w, _ in old:
        for (n, v, cs, t) in db.execute('SELECT n.id, n.version, n.changeset, n.tags FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id WHERE wn.way_id = ?', (w,)):
            if not used[n] and cs == 1 and not t: dead[n] = v
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/rail_detect.py">\n<delete>\n')
        for i, v in old: f.write(f'<way id="{i}" version="{v}"/>\n')
        f.write('</delete>\n<delete if-unused="true">\n')
        for n, v in sorted(dead.items()): f.write(f'<node id="{n}" version="{v}"/>\n')
        f.write('</delete>\n<create>\n')
        f.write('\n'.join(new_nodes)); f.write('\n'); f.write('\n'.join(new_ways))
        f.write('\n</create>\n</osmChange>\n')
    print(f'{a.out}: delete {len(old)} old railways and {len(dead)} nodes; create {len(new_ways)} ways '
          f'({", ".join(f"{k} {v:.1f} km" for k, v in km.items())})')


def LineStringCoords(xy):
    return [tuple(p) for p in xy]


if __name__ == '__main__':
    main()
