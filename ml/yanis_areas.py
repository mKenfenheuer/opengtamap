#!/usr/bin/env python3
"""Wetlands, farmland and industrial areas from the Yanis community map, as
an osmChange for the database.

    python3 ml/yanis_areas.py DB DATA_DIR OUT.osc [--geojson OUT.geojson]

DATA_DIR is ml/height_data.py's output (yanis.png on the 2 m grid). The
Yanis V18 map was traced on the official map and lies on it; its legend
gives each kind a colour:

    wetlands     (135, 202, 158) RGB          -> natural=wetland
    industrial   (238, 227, 147) RGB          -> landuse=industrial
    farm fields  dark green stripes (135, 174, 75) RGB on the terrain tint,
                 found by their density (over 20 % of a 42 m window)
                                              -> landuse=farmland

Each kind's mask is closed (roads, labels and grid lines across it are
filled), opened, freed of pieces under 2,000 m^2, traced, smoothed (Gaussian
of 4 m) and cut to the land the coastline encloses.

In the database: the scrub and grass the surface model drew (still unchecked)
that lies at least 60 % inside a wetland or farmland becomes that; the rest
of each area is added as a new polygon (multipolygon where it has holes or
more than 1,900 nodes). All new and changed elements carry ogm:review=model.
"""
import argparse, json, os, sqlite3, sys
from collections import Counter
from xml.sax.saxutils import quoteattr

import cv2, numpy as np
import shapely
from shapely.geometry import Polygon, mapping
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import smooth_areas as SM
import map_import as MI

M = 111320.0
KINDS = {
    'wetland': ({'natural': 'wetland'}, 11),
    'farmland': ({'landuse': 'farmland'}, 9),
    'industrial': ({'landuse': 'industrial'}, 9),
}
MIN_AREA = 2000.0


def masks(yanis):
    y = yanis.astype(np.int16)
    near = lambda bgr, tol: np.abs(y - np.array(bgr)).max(2) <= tol
    stripe = near((75, 174, 135), 10).astype(np.float32)
    return {
        'wetland': near((158, 202, 135), 9),
        'industrial': near((147, 227, 238), 9),
        'farmland': cv2.blur(stripe, (21, 21)) > 0.2,
    }


def polygons(mask, k, X0, Y1, px):
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    if hier is None: return out
    hier = hier[0]
    world = lambda c: np.array([(X0 + (x + 0.5) * px, Y1 - (yy + 0.5) * px) for x, yy in c[:, 0]], float)
    ring = lambda c: SM.smooth(world(c), True, 4.0, step=1.0, tol=0.5) if len(c) >= 8 else None
    for i, c in enumerate(cs):
        if hier[i][3] != -1 or cv2.contourArea(c) * px * px < MIN_AREA: continue
        outer = ring(c)
        if outer is None: continue
        holes, j = [], hier[i][2]
        while j != -1:
            if cv2.contourArea(cs[j]) * px * px >= MIN_AREA / 4:
                h = ring(cs[j])
                if h is not None: holes.append(h)
            j = hier[j][0]
        p = Polygon(outer, holes).buffer(0)
        if not p.is_empty: out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('data'); ap.add_argument('out'); ap.add_argument('--geojson')
    a = ap.parse_args()
    g = json.load(open(f'{a.data}/grid.json'))
    yanis = cv2.imread(f'{a.data}/yanis.png')
    land = MI.land_xy(a.db)
    areas = {}
    for kind, mk in masks(yanis).items():
        ps = polygons(mk, KINDS[kind][1], g['X0'], g['Y1'], g['px'])
        u = unary_union(ps).intersection(land) if ps else Polygon()
        areas[kind] = [p for p in getattr(u, 'geoms', [u]) if p.geom_type == 'Polygon' and p.area >= MIN_AREA]
        print(f'{kind}: {len(areas[kind])} areas, {sum(p.area for p in areas[kind]) / 1e6:.2f} km2', flush=True)
    if a.geojson:
        json.dump({'type': 'FeatureCollection', 'features': [
            {'type': 'Feature', 'properties': {'kind': k}, 'geometry': mapping(shapely.transform(p, lambda c: c / M))}
            for k, ps in areas.items() for p in ps]}, open(a.geojson, 'w'))

    # the surface model's scrub and grass inside wetlands and fields take the new kind
    old = MI.Old(a.db)
    zone = {k: unary_union(areas[k]) for k in ('wetland', 'farmland')}
    retag, covered = [], {k: [] for k in zone}
    def poly_of_way(w):
        ids = old.nodes[w]
        return Polygon(old.xy(w)).buffer(0) if len(ids) >= 4 and ids[0] == ids[-1] else None
    for w, (v, c, t) in old.way.items():
        if 'ogm:review' not in t or not (t.get('natural') == 'scrub' or t.get('landuse') == 'grass'): continue
        p = poly_of_way(w)
        if p is None or p.is_empty: continue
        for k, z in zone.items():
            if not z.is_empty and p.intersects(z) and p.intersection(z).area >= 0.6 * p.area:
                nt = {kk: vv for kk, vv in t.items() if kk not in ('natural', 'landuse')}
                nt.update(KINDS[k][0]); retag.append(('way', w, v, nt, old.nodes[w])); covered[k].append(p); break
    for r, (v, c, t) in old.rel.items():
        if 'ogm:review' not in t or t.get('type') != 'multipolygon' or not (t.get('natural') == 'scrub' or t.get('landuse') == 'grass'): continue
        outer = [poly_of_way(w) for kind, w, role in old.members[r] if kind == 'way' and role == 'outer' and w in old.way]
        outer = [p for p in outer if p is not None]
        if not outer: continue
        p = unary_union(outer)
        for k, z in zone.items():
            if not z.is_empty and p.intersects(z) and p.intersection(z).area >= 0.6 * p.area:
                nt = {kk: vv for kk, vv in t.items() if kk not in ('natural', 'landuse')}
                nt.update(KINDS[k][0]); retag.append(('relation', r, v, nt, old.members[r])); covered[k].append(p); break
    print('retagged:', dict(Counter(next(iter(KINDS[k][0].values())) for _, _, _, t, _ in retag for k in KINDS if KINDS[k][0].items() <= t.items())), flush=True)

    # what the retagged ones do not cover yet becomes new polygons
    w = MI.Writer()
    n_new = Counter()
    for kind, ps in areas.items():
        rest = unary_union(ps)
        if covered.get(kind): rest = rest.difference(unary_union(covered[kind]).buffer(0.5))
        for p in getattr(rest, 'geoms', [rest]):
            if p.geom_type != 'Polygon' or p.area < MIN_AREA / 2: continue
            p = p.simplify(0.5)
            if p.is_empty or p.geom_type != 'Polygon': continue
            tags = {**KINDS[kind][0], **MI.REVIEW, 'source': 'OpenGTAMap model (Yanis GTA VI Community Map)'}
            outer = MI.ring_ways(w, p.exterior.coords)
            if not p.interiors and len(outer) == 1: w.way(outer[0], tags)
            else:
                mem = [(w.way(ids, {}), 'outer') for ids in outer]
                for h in p.interiors: mem += [(w.way(ids, {}), 'inner') for ids in MI.ring_ways(w, h.coords)]
                w.relation(mem, {'type': 'multipolygon', **tags})
            n_new[kind] += 1
    print('new polygons:', dict(n_new), flush=True)

    tag = lambda t: ''.join(f'<tag k={quoteattr(k)} v={quoteattr(str(v))}/>' for k, v in t.items())
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/yanis_areas.py">\n<create>\n')
        for kind in ('node', 'way', 'relation'):
            for line in w.creates[kind]: f.write(line + '\n')
        f.write('</create>\n<modify>\n')
        for typ, i, v, t, body in retag:
            if typ == 'way':
                f.write(f'<way id="{i}" version="{v}">' + ''.join(f'<nd ref="{n}"/>' for n in body) + tag(t) + '</way>\n')
            else:
                f.write(f'<relation id="{i}" version="{v}">' + ''.join(f'<member type="{k}" ref="{ref}" role="{role}"/>' for k, ref, role in body) + tag(t) + '</relation>\n')
        f.write('</modify>\n</osmChange>\n')


if __name__ == '__main__':
    main()
