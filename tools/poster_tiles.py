#!/usr/bin/env python3
"""Cuts the Leonida poster into web-map tiles for the editor's tracing background.

    python3 tools/poster_tiles.py [poster.jpg] [outdir]

Defaults: source/Leonida_Map_Poster_Printable.jpg -> build/poster-tiles.
Needs Pillow (pip install pillow).

The poster is Rockstar's artwork and is only ever a tracing reference. It is
gitignored, and so are the tiles cut from it: nothing derived from its pixels
ships in the app. What ships is the geometry drawn by hand in the editor.

Coordinate system. The game world has no latitude or longitude, so the map
places Leonida on the equator around 0°/0°, where Web Mercator is as close to
undistorted as it gets: across the ±0.1° the state covers, the scale error is
below one part in a million. One poster pixel is 2.68224 m, from the poster's
own scale bar ("1 inch = 0.5 miles" at 300 dpi), so distances measured on the
map are real metres in game terms, as far as the poster is to scale. The
transform is the single source of truth in data/crs.json; the editor and
every build step read it from there, and changing it moves every drawn feature.
"""
import json, math, os, sys
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'source', 'Leonida_Map_Poster_Printable.jpg')
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'build', 'poster-tiles')
crs = json.load(open(os.path.join(ROOT, 'data', 'crs.json')))['poster']
D = crs['degrees_per_poster_px']
CX, CY = crs['poster_origin_px']
MINZ, MAXZ, TS = 10, 16, 256

Image.MAX_IMAGE_PIXELS = None
poster = Image.open(src).convert('RGB')
W, H = poster.size
if [W, H] != crs['poster_size_px']:
    sys.exit(f'{src} is {W}x{H}, crs.json expects {crs["poster_size_px"]}: a different poster file '
             'would silently misplace every traced feature.')
# What lies beyond the poster edge: the sea colour just inside the map frame.
sea = poster.getpixel((300, 300))

def lon2x(lon, z): return (lon + 180) / 360 * (1 << z)
def lat2y(lat, z):
    r = math.radians(lat); return (1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * (1 << z)
def x2lon(x, z): return x / (1 << z) * 360 - 180
def y2lat(y, z): return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / (1 << z)))))
def to_px(lon, lat): return lon / D + CX, CY - lat / D

lon_min, lat_max = (0 - CX) * D, CY * D
lon_max, lat_min = (W - CX) * D, (CY - H) * D
count = 0
for z in range(MINZ, MAXZ + 1):
    # Poster pixels per tile pixel at this zoom. Below 1 the tiles enlarge the
    # poster; above 1 they shrink it, and shrinking a 45-megapixel image tile by
    # tile without a low-pass first aliases badly, so each zoom resamples the
    # whole poster once with Lanczos and then only crops.
    s = (x2lon(1, z) - x2lon(0, z)) / TS / D
    level = poster if s <= 1 else poster.resize((round(W / s), round(H / s)), Image.LANCZOS)
    k = level.size[0] / W
    x0, x1 = int(lon2x(lon_min, z)), int(lon2x(lon_max, z))
    y0, y1 = int(lat2y(lat_max, z)), int(lat2y(lat_min, z))
    for tx in range(x0, x1 + 1):
        os.makedirs(f'{out}/{z}/{tx}', exist_ok=True)
        for ty in range(y0, y1 + 1):
            ax, ay = to_px(x2lon(tx, z), y2lat(ty, z))
            bx, by = to_px(x2lon(tx + 1, z), y2lat(ty + 1, z))
            box = (ax * k, ay * k, bx * k, by * k)
            tile = Image.new('RGB', (TS, TS), sea)
            # crop() pads outside the image with black, so crop the overlap only
            # and paste it where it belongs inside the tile.
            cx0, cy0 = max(box[0], 0), max(box[1], 0)
            cx1, cy1 = min(box[2], level.size[0]), min(box[3], level.size[1])
            if cx1 > cx0 and cy1 > cy0:
                part = level.resize((max(1, round((cx1 - cx0) * TS / (box[2] - box[0]))),
                                     max(1, round((cy1 - cy0) * TS / (box[3] - box[1])))),
                                    Image.BICUBIC, box=(cx0, cy0, cx1, cy1))
                tile.paste(part, (round((cx0 - box[0]) * TS / (box[2] - box[0])),
                                  round((cy0 - box[1]) * TS / (box[3] - box[1]))))
            tile.save(f'{out}/{z}/{tx}/{ty}.jpg', quality=85)
            count += 1
    print(f'z{z}: {(x1 - x0 + 1) * (y1 - y0 + 1)} tiles')
json.dump({'minzoom': MINZ, 'maxzoom': MAXZ, 'bounds': [lon_min, lat_min, lon_max, lat_max]},
          open(f'{out}/tiles.json', 'w'))
print(f'{count} tiles in {out}')
