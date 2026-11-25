#!/usr/bin/env python3
"""Re-cuts the official GTA VI map (GTADB "day" tiles) into web-map tiles for the editor.

    python3 tools/gtadb_tiles.py [--src source/gtadb/maps/tiles/6/day] [--out build/gtadb-tiles]

Needs opencv-python-headless and numpy.

GTADB tiles its map in its own scheme: centred on in-game (0, 0), 32,768 m
across, level z has 2^(z+2) tiles of 256 px per side, so level 5 is 1 m/px and
level 6 is 0.5 m/px; files are named "z,row,col.jpg". The editor is a normal
Web Mercator map in which one in-game metre is 1/111,320 of a degree on the
equator (see data/crs.json). This script resamples one into the other:
every output tile is cut from the finest GTADB level that is at least as sharp.

The tiles are © GTADB.ORG and contributors, CC BY 4.0 ("GTA VI Map Tiles
(CC BY 4.0) — https://map.gtadb.org"); the editor shows that credit.
"""
import argparse, json, math, os
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument('--src', default=os.path.join(ROOT, 'source', 'gtadb', 'maps', 'tiles', '6', 'day'))
ap.add_argument('--out', default=os.path.join(ROOT, 'build', 'gtadb-tiles'))
ap.add_argument('--minzoom', type=int, default=11)
ap.add_argument('--maxzoom', type=int, default=18)
args = ap.parse_args()

M_PER_DEG = json.load(open(os.path.join(ROOT, 'data', 'crs.json')))['metres_per_degree']
SEA = (176, 144, 47)                       # BGR of the open sea on the map

def gt_mppx(z): return 32768 / (2 ** (z + 2) * 256)
cache = {}
def gt_tile(z, r, c):
    k = (z, r, c)
    if k not in cache:
        if len(cache) > 4000: cache.clear()
        f = f'{args.src}/{z}/{z},{r},{c}.jpg'
        cache[k] = cv2.imread(f) if os.path.exists(f) else None
    return cache[k]

def gt_region(z, X0, Y0, X1, Y1):
    """World rectangle (m, Y up) as an image at GTADB level z."""
    mp = gt_mppx(z)
    ax, ay = (X0 + 16384) / mp, (16384 - Y1) / mp
    bx, by = (X1 + 16384) / mp, (16384 - Y0) / mp
    c0, c1, r0, r1 = int(ax // 256), int(math.ceil(bx / 256)) - 1, int(ay // 256), int(math.ceil(by / 256)) - 1
    canvas = np.empty(((r1 - r0 + 1) * 256, (c1 - c0 + 1) * 256, 3), np.uint8); canvas[:] = SEA
    hit = False
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            t = gt_tile(z, r, c)
            if t is not None:
                canvas[(r - r0) * 256:(r - r0 + 1) * 256, (c - c0) * 256:(c - c0 + 1) * 256] = t; hit = True
    if not hit: return None
    return canvas, ax - c0 * 256, ay - r0 * 256, bx - c0 * 256, by - r0 * 256

def lon2x(lon, z): return (lon + 180) / 360 * (1 << z)
def lat2y(lat, z):
    r = math.radians(lat); return (1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * (1 << z)
def x2lon(x, z): return x / (1 << z) * 360 - 180
def y2lat(y, z): return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / (1 << z)))))

levels = sorted(int(d) for d in os.listdir(args.src) if d.isdigit())
# extent of the map, from the finest level present
zt = levels[-1]; rc = [tuple(map(int, f[:-4].split(',')[1:])) for f in os.listdir(f'{args.src}/{zt}')]
mp = gt_mppx(zt)
X0 = min(c for r, c in rc) * 256 * mp - 16384; X1 = (max(c for r, c in rc) + 1) * 256 * mp - 16384
Y1 = 16384 - min(r for r, c in rc) * 256 * mp; Y0 = 16384 - (max(r for r, c in rc) + 1) * 256 * mp
lon0, lon1, lat0, lat1 = X0 / M_PER_DEG, X1 / M_PER_DEG, Y0 / M_PER_DEG, Y1 / M_PER_DEG
total = 0
for z in range(args.minzoom, args.maxzoom + 1):
    out_mppx = (x2lon(1, z) - x2lon(0, z)) / 256 * M_PER_DEG
    src_z = next((l for l in reversed(levels) if gt_mppx(l) <= out_mppx * 1.01), levels[-1])
    tx0, tx1 = int(lon2x(lon0, z)), int(lon2x(lon1, z)); ty0, ty1 = int(lat2y(lat1, z)), int(lat2y(lat0, z))
    n = 0
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            wx0, wx1 = x2lon(tx, z) * M_PER_DEG, x2lon(tx + 1, z) * M_PER_DEG
            wy1, wy0 = y2lat(ty, z) * M_PER_DEG, y2lat(ty + 1, z) * M_PER_DEG
            reg = gt_region(src_z, wx0, wy0, wx1, wy1)
            if reg is None: continue
            img, ax, ay, bx, by = reg
            sub = img[max(0, int(ay)):int(math.ceil(by)), max(0, int(ax)):int(math.ceil(bx))]
            tile = cv2.resize(sub, (256, 256), interpolation=cv2.INTER_AREA if sub.shape[0] > 256 else cv2.INTER_CUBIC)
            os.makedirs(f'{args.out}/{z}/{tx}', exist_ok=True)
            cv2.imwrite(f'{args.out}/{z}/{tx}/{ty}.jpg', tile, [cv2.IMWRITE_JPEG_QUALITY, 88])
            n += 1
    total += n
    print(f'z{z}: {n} tiles from GTADB level {src_z} ({out_mppx:.2f} m/px)', flush=True)
json.dump({'minzoom': args.minzoom, 'maxzoom': args.maxzoom, 'bounds': [lon0, lat0, lon1, lat1],
           'attribution': 'GTA VI Map Tiles (CC BY 4.0) — https://map.gtadb.org'}, open(f'{args.out}/tiles.json', 'w'))
print(f'{total} tiles in {args.out}')
