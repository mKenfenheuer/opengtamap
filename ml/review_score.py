#!/usr/bin/env python3
"""How sure each unchecked element is: its agreement with the game's own map.

    python3 ml/review_score.py DB DATA_DIR OUT.json

DATA_DIR is ml/height_data.py's output: day.png is the official GTA map at
2 m per pixel, and grid.json places it. The map's colours tell road (light
grey, or the motorways' cream), building (grey-blue), water (cyan), green
and sand apart. For every way and relation that still carries ogm:review:

- roads: the share of points along the line (every 2 m) on road colour,
  within a pixel;
- buildings: the share of the footprint on building colour, and how
  rectangular the footprint is (area against its smallest enclosing
  rectangle), 60:40;
- water: the share of the area on water colour;
- grass, scrub, wood, park, wetland, farmland: the share on green; beach and
  sand: the share on sand;
- railways (read from the Yanis map directly) 0.8, other land cover 0.5:
  the game's map does not show them apart.

OUT.json maps "w123" / "r45" to [score 0..1, kind]. The server reads it
(OGM_REVIEW_SCORES, default review_score.json next to the database): the
editor's "Least sure" goes to the least sure element nearby, and "Confirm
sure ones" confirms the elements in view that score 0.9 or more, in one
step the mapper still saves.
"""
import argparse, json, sqlite3, sys, os
from collections import defaultdict

import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'osm'))

M = 111320.0
GREEN = {('landuse', 'grass'), ('natural', 'scrub'), ('natural', 'wood'), ('leisure', 'park'), ('natural', 'wetland'),
         ('landuse', 'farmland'), ('natural', 'grassland'), ('landuse', 'forest'), ('leisure', 'golf_course')}
SAND = {('natural', 'beach'), ('natural', 'sand')}


def classes(day):
    im = day.astype(np.int16)
    B, G, R = im[..., 0], im[..., 1], im[..., 2]
    mean = im.mean(2); spread = im.max(2) - im.min(2)
    road = ((mean >= 205) & (spread <= 30)) | ((R > 215) & (G > 205) & (R - B > 25))
    water = (B > R + 40) & (G > R + 20)
    building = (B - R >= 22) & (mean > 120) & (mean < 215) & ~road & ~water
    green = (G > R + 12) & (G >= B) & ~water
    sand = (R > 195) & (G > 185) & (B < 175) & (R - B > 25)
    return {'road': cv2.dilate(road.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool),
            'building': building, 'water': water, 'green': green, 'sand': sand}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('data'); ap.add_argument('out')
    a = ap.parse_args()
    import api                                            # osm/api.py: review_kind, the same kinds as the progress card
    g = json.load(open(f'{a.data}/grid.json'))
    X0, Y1, PX = g['X0'], g['Y1'], g['px']
    day = cv2.imread(f'{a.data}/day.png')
    C = classes(day); H, W = day.shape[:2]
    del day
    db = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
    like = '%"ogm:review": %'
    ways = {i: json.loads(t) for i, t in db.execute('SELECT id, tags FROM ways WHERE visible = 1 AND tags LIKE ?', (like,))}
    rels = {i: json.loads(t) for i, t in db.execute('SELECT id, tags FROM relations WHERE visible = 1 AND tags LIKE ?', (like,))}
    outer = defaultdict(list)
    for r, ref in db.execute("SELECT relation_id, ref FROM relation_members WHERE type = 'way' AND role = 'outer'"):
        if r in rels: outer[r].append(ref)
    need = set(ways) | {w for r in outer.values() for w in r}
    pts = defaultdict(list)
    for w, lon, lat in db.execute('SELECT wn.way_id, n.lon, n.lat FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id ORDER BY wn.way_id, wn.seq'):
        if w in need: pts[w].append(((lon * M - X0) / PX, (Y1 - lat * M) / PX))   # pixel (col, row)

    def along(p):
        p = np.array(p); seg = np.hypot(*np.diff(p, axis=0).T); cum = np.concatenate([[0], np.cumsum(seg)])
        if cum[-1] == 0: return p
        s = np.arange(0, cum[-1] + 1e-9, 1.0)              # every pixel = 2 m
        return np.column_stack([np.interp(s, cum, p[:, 0]), np.interp(s, cum, p[:, 1])])

    def share(mask, rings):
        allp = np.vstack([np.array(r) for r in rings])
        c0, r0 = np.floor(allp.min(0)).astype(int) - 1; c1, r1 = np.ceil(allp.max(0)).astype(int) + 2
        c0, r0 = max(c0, 0), max(r0, 0); c1, r1 = min(c1, W), min(r1, H)
        if c1 <= c0 or r1 <= r0: return None
        m = np.zeros((r1 - r0, c1 - c0), np.uint8)
        cv2.fillPoly(m, [np.round(np.array(r) - [c0, r0]).astype(np.int32) for r in rings], 1)
        if m.sum() == 0:                                    # smaller than a pixel: its middle
            c, r = np.round(allp.mean(0)).astype(int)
            return float(mask[min(max(r, 0), H - 1), min(max(c, 0), W - 1)])
        return float(mask[r0:r1, c0:c1][m.astype(bool)].mean())

    def area_score(t, rings):
        k = api.review_kind(t)
        if k == 'water': return share(C['water'], rings)
        if k == 'building':
            f = share(C['building'], rings)
            p = np.array(rings[0], np.float32)
            rect = cv2.minAreaRect(p); ra = rect[1][0] * rect[1][1]
            a_ = abs(cv2.contourArea(p))
            return None if f is None else 0.6 * f + 0.4 * (min(a_ / ra, 1.0) if ra > 0 else 0)
        if any(t.get(x) == y for x, y in GREEN): return share(C['green'], rings)
        if any(t.get(x) == y for x, y in SAND): return share(C['sand'], rings)
        return 0.5

    out = {}
    for w, t in ways.items():
        p = pts.get(w)
        if not p or len(p) < 2: continue
        k = api.review_kind(t)
        closed = p[0] == p[-1] and len(p) >= 4
        if k == 'road':
            q = np.round(along(p)).astype(int)
            ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
            sc = float(C['road'][q[ok, 1], q[ok, 0]].mean()) if ok.any() else None
        elif k == 'rail': sc = 0.8
        elif closed: sc = area_score(t, [p])
        else: sc = 0.5
        if sc is not None: out[f'w{w}'] = [round(sc, 3), k]
    for r, t in rels.items():
        rings = [pts[w] for w in outer.get(r, []) if len(pts.get(w, [])) >= 4 and pts[w][0] == pts[w][-1]]
        sc = area_score(t, rings) if rings else 0.5
        if sc is not None: out[f'r{r}'] = [round(sc, 3), api.review_kind(t)]
    json.dump(out, open(a.out, 'w'), separators=(',', ':'))
    by = defaultdict(list)
    for sc, k in out.values(): by[k].append(sc)
    for k, v in by.items():
        v = np.array(v)
        print(f'{k:9s} {len(v):6d}  median {np.median(v):.2f}  sure (>= 0.9) {int((v >= 0.9).sum()):6d}  doubtful (< 0.5) {int((v < 0.5).sum()):6d}')


if __name__ == '__main__':
    main()
