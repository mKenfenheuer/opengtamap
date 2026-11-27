#!/usr/bin/env python3
"""Smooths the stair-stepped outlines of the coastline and of the surfaces
the models drew.

    python3 ml/smooth_areas.py DB OUT.osc [--sigma 3.0]

The coastline was traced pixel by pixel on a 2 m grid, so nearly every bend
is a 45 degree step; the surface model's water, beach, sand, scrub and grass
outlines zigzag at its 0.5 m pixels. Each outline is resampled every 0.5 m,
smoothed with a Gaussian of SIGMA metres (small shapes, where that would
change the area too much, 2 m or 1.2 m) and simplified to 0.25 m.

What is smoothed: ways and multipolygons still tagged ogm:review with
natural=water/beach/sand/scrub or landuse=grass (and the rings of those
multipolygons), and coastline ways nobody has edited since the import.
Buildings and squares keep their corners. Rings are closed and smoothed all
round; pieces of a longer line (coastline ways, rings split into several
ways) keep their end nodes, which they share with the next piece. A ring
that would become invalid or change its area by more than 15 % stays as it
is.

Writes an osmChange: new nodes, the ways with their new node lists, and the
old nodes deleted where nothing else uses them.
"""
import argparse, json, sqlite3
from collections import defaultdict
from xml.sax.saxutils import quoteattr

import numpy as np
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import LineString, Polygon

M = 111320.0
STEP, TOL = 0.5, 0.25
SURFACE = (('natural', 'water'), ('natural', 'beach'), ('natural', 'sand'), ('natural', 'scrub'), ('landuse', 'grass'))


def smooth(xy, closed, sigma, step=STEP, tol=TOL):
    """Resample every STEP m, Gaussian of sigma m, simplify to TOL m. Open lines keep both ends."""
    pts = np.vstack([xy, xy[:1]]) if closed and not np.allclose(xy[0], xy[-1]) else xy
    d = np.hypot(*np.diff(pts, axis=0).T); cum = np.concatenate([[0], np.cumsum(d)])
    if cum[-1] < 4 * sigma: return None
    s = np.linspace(0, cum[-1], max(int(cum[-1] / step), 8) + 1)
    r = np.column_stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])])
    k = sigma / step
    if closed:
        body = r[:-1]
        sm = np.column_stack([gaussian_filter1d(body[:, i], k, mode='wrap') for i in (0, 1)])
        ring = Polygon(sm).simplify(tol, preserve_topology=True)
        if ring.is_empty or ring.geom_type != 'Polygon': return None
        return np.array(ring.exterior.coords)
    sm = np.column_stack([gaussian_filter1d(r[:, i], k, mode='nearest') for i in (0, 1)])
    # pull towards the original near the ends, so the shared end nodes stay put
    w = np.clip(np.minimum(s, cum[-1] - s) / (3 * sigma), 0, 1)[:, None]
    sm = w * sm + (1 - w) * r
    sm[0], sm[-1] = pts[0], pts[-1]
    return np.array(LineString(sm).simplify(tol).coords)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('out'); ap.add_argument('--sigma', type=float, default=3.0)
    a = ap.parse_args()
    db = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
    ways = {i: (v, c, json.loads(t) if t else {}) for i, v, c, t in db.execute('SELECT id, version, changeset, tags FROM ways WHERE visible = 1')}
    surface = lambda t: any(t.get(k) == v for k, v in SURFACE)
    target = {}                                            # way -> why
    for i, (v, c, t) in ways.items():
        if 'ogm:review' in t and surface(t): target[i] = 'surface'
        elif t.get('natural') == 'coastline' and v == 1: target[i] = 'coastline'
    for r, t in db.execute('SELECT id, tags FROM relations WHERE visible = 1'):
        t = json.loads(t) if t else {}
        if t.get('type') == 'multipolygon' and 'ogm:review' in t and surface(t):
            for (w,) in db.execute("SELECT ref FROM relation_members WHERE relation_id = ? AND type = 'way'", (r,)):
                if w in ways and not ways[w][2] and ways[w][0] == 1: target[w] = 'ring'
    nodes = defaultdict(list)
    for w, n in db.execute('SELECT way_id, node_id FROM way_nodes ORDER BY way_id, seq'):
        if w in ways: nodes[w].append(n)
    used_by = defaultdict(int)
    for w in ways:
        for n in set(nodes[w]): used_by[n] += 1
    loc = {i: (lon * M, lat * M, v, t) for i, lon, lat, v, t in db.execute('SELECT id, lon, lat, version, tags FROM nodes WHERE visible = 1')}

    new_nodes, mods, dead, kept, nid = [], [], set(), 0, -1
    for w, why in sorted(target.items()):
        ids = nodes[w]
        if len(ids) < 4: kept += 1; continue
        xy = np.array([loc[n][:2] for n in ids])
        closed = ids[0] == ids[-1]
        sm = None
        for sigma in (a.sigma, 2.0, 1.2):                        # small shapes take a gentler smoothing
            cand = smooth(xy[:-1] if closed else xy, closed, sigma)
            if cand is None or len(cand) >= len(ids) * 3: continue   # too short, or a blow-up of the node count
            if closed:
                before, after = Polygon(xy), Polygon(cand)
                if not after.is_valid or before.area <= 0 or abs(after.area / before.area - 1) > 0.15: continue
            sm = cand; break
        if sm is None: kept += 1; continue
        inner = sm[:-1] if closed else sm[1:-1]
        fresh = []
        for x, y in inner:
            new_nodes.append(f'<node id="{nid}" version="0" lat="{y / M:.9f}" lon="{x / M:.9f}"/>'); fresh.append(nid); nid -= 1
        nl = fresh + [fresh[0]] if closed else [ids[0]] + fresh + [ids[-1]]
        v, c, t = ways[w]
        mods.append(f'<way id="{w}" version="{v}">' + ''.join(f'<nd ref="{n}"/>' for n in nl)
                    + ''.join(f'<tag k={quoteattr(k)} v={quoteattr(str(val))}/>' for k, val in t.items()) + '</way>')
        keep_ends = set() if closed else {ids[0], ids[-1]}
        for n in set(ids) - keep_ends:
            if used_by[n] == 1 and not loc[n][3]: dead.add(n)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/smooth_areas.py">\n<create>\n')
        f.write('\n'.join(new_nodes)); f.write('\n</create>\n<modify>\n'); f.write('\n'.join(mods))
        f.write('\n</modify>\n<delete if-unused="true">\n')
        f.write('\n'.join(f'<node id="{n}" version="{loc[n][2]}"/>' for n in sorted(dead)))
        f.write('\n</delete>\n</osmChange>\n')
    from collections import Counter
    print(f'{len(target)} ways to smooth ({dict(Counter(target.values()))}): {len(mods)} smoothed, {kept} kept as they were; '
          f'{len(new_nodes)} new nodes, {len(dead)} old nodes go')


if __name__ == '__main__':
    main()
