#!/usr/bin/env python3
"""Turns the 2 m height map into what the website's map draws.

    python3 ml/height_publish.py HEIGHT2M.npy GRID.json OUT_DIR

Writes, in lon/lat (lon = X / 111320, lat = Y / 111320):

    contours.geojson    contour lines every 10 m on land ({"ele": 30}),
                        every 50 m marked {"index": 1}
    depth.geojson       the sea floor in depth bands, as polygons
                        ({"depth": 5} = 5 m deep or more): 0, 2, 5, 10, 20, 50, 100;
                        no value (the open sea far out) and everything beyond
                        the grid count as 300 m deep
    dem/{z}/{x}/{y}.png Terrain-RGB tiles (zoom 10-15, 256 px), for
                        MapLibre's hillshade (sea floor cut off at -20 m): height = -10000 + (R*65536 +
                        G*256 + B) * 0.1

osm/tiles.py puts contours and depth bands into the vector tiles, and
server.py serves dem/ at /dem/; they are read from OGM_TERRAIN (default:
terrain/ next to the database).
"""
import argparse, json, math, os
import cv2, numpy as np
from shapely.geometry import LineString, Polygon, mapping
from shapely.ops import unary_union
from skimage import measure
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smooth_areas as SM

M = 111320.0
DEPTHS = (0, 2, 5, 10, 20, 50, 100)
R = 6378137.0


def contours(h, X0, Y1, px, levels):
    """Lines of equal height, in metres (x, y), from a smoothed copy at 4 m."""
    z = cv2.GaussianBlur(np.nan_to_num(h, nan=-300.0), (0, 0), 2.0)
    z4 = cv2.resize(z, (z.shape[1] // 2, z.shape[0] // 2), interpolation=cv2.INTER_AREA)
    q = px * 2
    out = []
    for lv in levels:
        for c in measure.find_contours(z4, lv):
            if len(c) < 4: continue
            xy = np.array([(X0 + (cc + 0.5) * q, Y1 - (rr + 0.5) * q) for rr, cc in c])
            closed = np.allclose(xy[0], xy[-1])
            sm = SM.smooth(xy[:-1] if closed else xy, closed, 8.0, step=2.0, tol=0.5)   # no corners at close zoom
            ln = LineString(sm if sm is not None and len(sm) >= 2 else xy)
            if ln.length >= 40: out.append((lv, ln))
    return out


def bands(h, X0, Y1, px):
    """Polygons of the sea floor at least d metres deep, for each band."""
    z = cv2.GaussianBlur(np.nan_to_num(h, nan=-300.0), (0, 0), 3.0)
    z8 = cv2.resize(z, (z.shape[1] // 4, z.shape[0] // 4), interpolation=cv2.INTER_AREA)
    q = px * 4
    out = []
    for d in DEPTHS:
        m = (z8 < -d if d == 0 else z8 <= -d).astype(np.uint8)
        cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None: continue
        hier = hier[0]
        for i, c in enumerate(cs):
            if hier[i][3] != -1 or cv2.contourArea(c) < 4: continue
            w = lambda c: [(X0 + (x + 0.5) * q, Y1 - (y + 0.5) * q) for x, y in c[:, 0]]
            holes, j = [], hier[i][2]
            while j != -1:
                if cv2.contourArea(cs[j]) >= 4 and len(cs[j]) >= 3: holes.append(w(cs[j]))
                j = hier[j][0]
            if len(c) < 3: continue
            # the outlines follow 8 m pixels: smooth them (Gaussian of 12 m) so the bands show no steps
            ring = lambda pts: (lambda r: r if r is not None and len(r) >= 4 else None)(
                SM.smooth(np.array(pts, float), True, 12.0, step=2.0, tol=1.0) if len(pts) >= 4 else None)
            outer = ring(w(c))
            if outer is None: continue
            p = Polygon(outer, [r for r in (ring(hh) for hh in holes) if r is not None]).buffer(0)
            if not p.is_empty: out.append((d, p))
    return out


def ll(geom):
    from shapely import transform
    return transform(geom, lambda a: a / M)


def terrain_rgb(v):
    v = np.clip(np.round((v + 10000) * 10), 0, 2 ** 24 - 1).astype(np.uint32)
    return np.dstack([(v >> 16) & 255, (v >> 8) & 255, v & 255]).astype(np.uint8)


def dem_tiles(h, X0, Y1, px, out, zooms=range(10, 16)):
    H, W = h.shape
    # the sea floor below 20 m is flattened: hillshade is for the land and the
    # shallows, and the drop to -300 m at the edge of the map would cast a wall
    z0 = np.maximum(np.nan_to_num(h, nan=-300.0), -20.0).astype(np.float32)
    lon0, lon1 = X0 / M, (X0 + W * px) / M
    lat1, lat0 = Y1 / M, (Y1 - H * px) / M
    n = 0
    for z in zooms:
        k = 1 << z
        # the grid at about the tile's own resolution, so far views are not aliased
        f = max(1.0, 2 * math.pi * R / k / 256 / px)
        zs = cv2.resize(z0, (max(1, int(W / f)), max(1, int(H / f))), interpolation=cv2.INTER_AREA) if f > 1 else z0
        tx = lambda lon: int((lon + 180) / 360 * k)
        ty = lambda lat: int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * k)
        for x in range(tx(lon0), tx(lon1) + 1):
            for y in range(ty(lat1), ty(lat0) + 1):
                # pixel centres of the tile -> lon/lat -> grid pixels
                i = (np.arange(256) + 0.5) / 256
                lons = (x + i) / k * 360 - 180
                lats = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (y + i) / k))))
                cx = (lons * M - X0) / px / f - 0.5; cy = (Y1 - lats * M) / px / f - 0.5
                MX, MY = np.meshgrid(cx.astype(np.float32), cy.astype(np.float32))
                v = cv2.remap(zs, MX, MY, cv2.INTER_LINEAR, borderValue=-20.0)
                os.makedirs(f'{out}/{z}/{x}', exist_ok=True)
                cv2.imwrite(f'{out}/{z}/{x}/{y}.png', cv2.cvtColor(terrain_rgb(v), cv2.COLOR_RGB2BGR))
                n += 1
    return n


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('height'); ap.add_argument('grid'); ap.add_argument('out')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    h = np.load(a.height); g = json.load(open(a.grid))
    X0, Y1, px = g['X0'], g['Y1'], g['px']
    top = int(np.nanmax(h)) // 10 * 10
    cl = contours(h, X0, Y1, px, range(10, top + 1, 10))
    json.dump({'type': 'FeatureCollection', 'features': [
        {'type': 'Feature', 'properties': {'ele': lv, **({'index': 1} if lv % 50 == 0 else {})}, 'geometry': mapping(ll(ln))} for lv, ln in cl]},
        open(f'{a.out}/contours.geojson', 'w'))
    print('contours', len(cl), 'lines', round(sum(l.length for _, l in cl) / 1000), 'km', flush=True)
    bd = bands(h, X0, Y1, px)
    # beyond the grid lies the open sea: one deep band around it, so the map
    # shows no edge where the grid ends
    from shapely.geometry import box
    W_, H_ = h.shape[1] * px, h.shape[0] * px
    bd.append((300, box(X0 - 50000, Y1 - H_ - 50000, X0 + W_ + 50000, Y1 + 50000).difference(box(X0 + 20, Y1 - H_ + 20, X0 + W_ - 20, Y1 - 20))))   # overlaps by 20 m: no seam
    json.dump({'type': 'FeatureCollection', 'features': [
        {'type': 'Feature', 'properties': {'depth': d}, 'geometry': mapping(ll(p))} for d, p in bd]},
        open(f'{a.out}/depth.geojson', 'w'))
    print('depth bands', len(bd), 'polygons', flush=True)
    print('dem tiles', dem_tiles(h, X0, Y1, px, f'{a.out}/dem'))
