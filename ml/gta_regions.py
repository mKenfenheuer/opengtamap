#!/usr/bin/env python3
"""Training regions for the surface model cut from the GTA map itself.

    python3 ml/gta_regions.py MAP_DIR DB OUT_DIR [--count 60] [--hold X0,Y0,X1,Y1 ...]

MAP_DIR is the whole-map run (ml/map_windows.py, area_infer.py): win/ with
the 2048 px windows and windows.json, areas/ with the model's classes per
window. DB is a SQLite copy of the map (osm/snapshot.py).

The synthetic regions (ml/make_regions.py) teach the model what OSM knows;
they cannot show it the GTA map's own look. These regions can, but nobody
has labelled every pixel of them, so the label is put together from what is
certain and the rest is left open (class 255, which ml/area_train.py skips):

- water: the GTA map draws all water, deep or shallow, in one band of
  turquoise hues (HSV hue 86-106, saturation 70 and up; ml/map_windows.py and
  tools/coastline.py use the same test). Those pixels are water, whatever the
  model said. A 2 px seam along every shore stays open.
- where the model said water and the colour does not, the pixel stays open;
- everything else keeps the model's class: the model's faults in the GTA
  map lie on the water (the light band of shallow water read as railway,
  lake interiors as roofs, marsh water as scrub or grass), so its answer
  elsewhere is the best label there is;
- surfaces a mapper drew or corrected since changeset --since (natural=water,
  natural=scrub, landuse=grass, beach and sand) are drawn in on top, as the
  mapper left them.

No building edges are known, so no _bld.png is written: the building-edge
loss leaves these regions out.

Windows are ranked by how much water the model missed in them; the --count
most are written, without the windows that overlap a --hold box (game
metres), which ml/area_eval.py measures on instead. Writes region_{i}_sat.png
and region_{i}_cls.png, i from --start, and regions.json with each region's
window.
"""
import argparse, json, os, sqlite3, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_tiles import C_GROUND, C_WATER, C_PARK, C_NATURAL, C_SAND, C_PAVED, C_BUILDING, C_ROAD, C_RAIL

M = 111320.0
PX = 2.0
SIZE = 2048
OPEN = 255
CLASS_OF = [(('natural', 'water'), C_WATER), (('natural', 'scrub'), C_NATURAL), (('natural', 'wood'), C_NATURAL),
            (('landuse', 'grass'), C_PARK), (('natural', 'beach'), C_SAND), (('natural', 'sand'), C_SAND)]


def water_colour(img):
    hsv = cv2.cvtColor(cv2.medianBlur(img, 3), cv2.COLOR_BGR2HSV)
    w = ((hsv[..., 0] >= 86) & (hsv[..., 0] <= 106) & (hsv[..., 1] >= 70)).astype(np.uint8)
    # specks under 20 px are anti-aliasing or a blue roof light, not water
    n, lab, st, _ = cv2.connectedComponentsWithStats(w, connectivity=8)
    small = np.flatnonzero(st[:, cv2.CC_STAT_AREA] < 20); small = small[small > 0]
    w[np.isin(lab, small)] = 0
    return w.astype(bool)


def label(img, model):
    w = water_colour(img)
    out = model.copy()
    out[w] = C_WATER
    out[(model == C_WATER) & ~w] = OPEN
    k = np.ones((5, 5), np.uint8)
    seam = cv2.dilate(w.astype(np.uint8), k).astype(bool) & ~cv2.erode(w.astype(np.uint8), k).astype(bool)
    out[seam] = OPEN
    return out, w


def mapper_surfaces(db, since):
    """Closed ways with a surface class that a mapper made or changed since `since`, in game metres."""
    out = []
    for wid, tags in db.execute('SELECT id, tags FROM ways WHERE visible = 1 AND changeset >= ?', (since,)):
        t = json.loads(tags or '{}')
        c = next((c for (k, v), c in CLASS_OF if t.get(k) == v), None)
        if c is None: continue
        pts = db.execute('SELECT n.lon, n.lat FROM way_nodes w JOIN nodes n ON n.id = w.node_id WHERE w.way_id = ? ORDER BY w.seq', (wid,)).fetchall()
        if len(pts) >= 4 and pts[0] == pts[-1]:
            out.append((c, np.array([(lon * M, lat * M) for lon, lat in pts])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('map'); ap.add_argument('db'); ap.add_argument('out')
    ap.add_argument('--count', type=int, default=60); ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--since', type=int, default=28, help='first changeset whose surfaces count as mapper work')
    ap.add_argument('--hold', nargs='*', default=[], help='X0,Y0,X1,Y1 boxes (game metres) kept out for measuring')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    wins = json.load(open(f'{a.map}/win/windows.json'))
    hold = [tuple(map(float, h.split(','))) for h in a.hold]
    db = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
    drawn = mapper_surfaces(db, a.since)
    print(len(drawn), 'mapper surfaces since changeset', a.since)
    ranked = []
    for w in wins:
        X0, Y1 = w['X0'], w['Y1']; X1, Y0 = X0 + SIZE / PX, Y1 - SIZE / PX
        if any(X0 < h[2] and X1 > h[0] and Y0 < h[3] and Y1 > h[1] for h in hold): continue
        mf = f'{a.map}/areas/{w["name"]}_cls.png'
        if not os.path.exists(mf): continue
        img = cv2.imread(f'{a.map}/win/{w["name"]}.png'); model = cv2.imread(mf, cv2.IMREAD_GRAYSCALE)
        lab, wc = label(img, model)
        missed = int((wc & (model != C_WATER)).sum())
        ranked.append((missed, w, wc.mean()))
    ranked.sort(key=lambda r: -r[0])
    meta = []
    for k, (missed, w, share) in enumerate(ranked[:a.count]):
        X0, Y1 = w['X0'], w['Y1']
        img = cv2.imread(f'{a.map}/win/{w["name"]}.png'); model = cv2.imread(f'{a.map}/areas/{w["name"]}_cls.png', cv2.IMREAD_GRAYSCALE)
        lab, _ = label(img, model)
        n_drawn = 0
        for c, pts in drawn:
            px = np.column_stack([(pts[:, 0] - X0) * PX, (Y1 - pts[:, 1]) * PX])
            if px[:, 0].max() < 0 or px[:, 0].min() >= SIZE or px[:, 1].max() < 0 or px[:, 1].min() >= SIZE: continue
            cv2.fillPoly(lab, [np.round(px).astype(np.int32)], c); n_drawn += 1
        i = a.start + k
        cv2.imwrite(f'{a.out}/region_{i}_sat.png', img)
        cv2.imwrite(f'{a.out}/region_{i}_cls.png', lab)
        meta.append({'region': i, 'window': w['name'], 'X0': X0, 'Y1': Y1, 'missed_water_px': missed,
                     'water_share': round(float(share), 3), 'open_share': round(float((lab == OPEN).mean()), 3), 'mapper_surfaces': n_drawn})
        print(meta[-1], flush=True)
    json.dump(meta, open(f'{a.out}/regions.json', 'w'), indent=1)
    print(len(meta), 'regions ->', a.out)


if __name__ == '__main__':
    main()
