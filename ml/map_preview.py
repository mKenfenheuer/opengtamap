#!/usr/bin/env python3
"""Draws the merged roads and surfaces over the GTA map, for a look.

    python3 ml/map_preview.py MAP_DIR OUT_DIR [--size 1400]

For every sample place of tools/vectorize_gtadb.py (downtown, port, airport,
swamp, islands, ...) writes OUT_DIR/NAME.jpg: on the left the GTA map, on the
right the same with the surfaces filled in (water blue, park and natural green,
sand yellow, squares grey, buildings with a coloured outline each) and the
roads as lines coloured by class (motorway orange, primary red, secondary
yellow, residential white, service grey).
"""
import argparse, json, os, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'tools'))
import vectorize_gtadb as V

M, PX = 111320.0, 2.0
ROAD = {'motorway': (0, 140, 255), 'primary': (40, 40, 220), 'secondary': (0, 210, 240), 'residential': (255, 255, 255), 'service': (170, 170, 170)}
FILL = {'water': (200, 120, 30), 'park': (90, 200, 90), 'scrub': (40, 120, 40), 'beach': (120, 210, 240), 'sand': (120, 210, 240), 'pedestrian': (215, 215, 215)}


def kind(p):
    return p.get('natural') or ('park' if p.get('leisure') == 'park' or p.get('landuse') == 'grass' else 'pedestrian' if p.get('highway') == 'pedestrian' else None)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('map'); ap.add_argument('out'); ap.add_argument('--size', type=int, default=1400)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    roads = json.load(open(f'{a.map}/roads.geojson'))['features']
    areas = json.load(open(f'{a.map}/areas.geojson'))['features']
    S = a.size
    for name, title, cx, cy in V.SAMPLES:
        X0, Y1 = cx - S / PX / 2, cy + S / PX / 2
        img = V.stitch(X0, Y1, S, S)
        P = lambda c: np.round(np.array([[(lon * M - X0) * PX, (Y1 - lat * M) * PX] for lon, lat in c])).astype(np.int32)
        inside = lambda c: any(-50 <= (lon * M - X0) * PX <= S + 50 and -50 <= (Y1 - lat * M) * PX <= S + 50 for lon, lat in c[::max(1, len(c) // 8)])
        fill = img.copy(); lines = np.zeros_like(img); rng = np.random.default_rng(3)
        for f in areas:
            ring = f['geometry']['coordinates'][0]
            if not inside(ring): continue
            p = f['properties']
            if p.get('building'):
                cv2.polylines(lines, [P(ring)], True, tuple(int(v) for v in rng.integers(80, 255, 3)), 2, cv2.LINE_AA)
            elif kind(p) in FILL:
                cv2.fillPoly(fill, [P(ring)] + [P(h) for h in f['geometry']['coordinates'][1:]], FILL[kind(p)], cv2.LINE_AA)
        view = cv2.addWeighted(img, 0.55, fill, 0.45, 0)
        m = lines.any(2); view[m] = lines[m]
        for f in roads:
            c = f['geometry']['coordinates']
            if not inside(c): continue
            cv2.polylines(view, [P(c)], False, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.polylines(view, [P(c)], False, ROAD[f['properties']['highway']], 3, cv2.LINE_AA)
        out = np.hstack([img, np.full((S, 10, 3), 255, np.uint8), view])
        cv2.rectangle(out, (0, 0), (len(title) * 14 + 20, 40), (255, 255, 255), -1)
        cv2.putText(out, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.imwrite(f'{a.out}/{name}.jpg', cv2.resize(out, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 82])
        print(name, flush=True)
