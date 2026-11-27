#!/usr/bin/env python3
"""Residential and commercial areas where the buildings are.

    python3 ml/landuse_built.py DB OUT.osc

The Yanis map tints only the densest town centres grey; most houses stand on
its terrain colour. So the built-up areas come from the buildings
themselves: each footprint grown by 25 m, the union shrunk by 15 m again,
cut apart along motorways, trunk, primary and secondary roads (so a
district is one block of the main road grid), clipped to the land and freed
of water, wetlands, beaches, parks, fields, industry, airports and other
land use already there (not of the scrub, grass and trees between houses). A piece of at least 1 ha with at least 8 buildings is landuse=
commercial where its buildings are large (median footprint 600 m^2 or more)
or cover 35 % of it, otherwise landuse=residential.

New areas carry ogm:review=model.
"""
import argparse, json, os, sqlite3, sys
from collections import Counter, defaultdict

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'osm'))
import map_import as MI

M = 111320.0
GROW, SHRINK, MIN_AREA, MIN_BUILDINGS = 25.0, 15.0, 10000.0, 8
MAIN = {'motorway': 12, 'trunk': 10, 'primary': 8, 'secondary': 6, 'motorway_link': 5}
# what a built-up area does not cover (scrub, grass and trees between the houses it does)
TAKEN = lambda t: (t.get('landuse') in ('industrial', 'farmland', 'commercial', 'residential', 'retail', 'cemetery', 'military', 'railway')
                   or t.get('natural') in ('water', 'wetland', 'beach', 'sand') or t.get('leisure') in ('park', 'golf_course')
                   or t.get('aeroway') == 'aerodrome')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('out')
    a = ap.parse_args()
    db = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
    loc = {i: (lon * M, lat * M) for i, lon, lat in db.execute('SELECT id, lon, lat FROM nodes WHERE visible = 1')}
    nodes = defaultdict(list)
    for w, n in db.execute('SELECT wn.way_id, wn.node_id FROM way_nodes wn JOIN ways w ON w.id = wn.way_id WHERE w.visible = 1 ORDER BY wn.way_id, wn.seq'):
        nodes[w].append(n)
    buildings, roads, taken = [], [], []
    for w, t in db.execute('SELECT id, tags FROM ways WHERE visible = 1 AND tags IS NOT NULL'):
        t = json.loads(t); ids = nodes[w]
        if len(ids) < 2: continue
        closed = len(ids) >= 4 and ids[0] == ids[-1]
        if t.get('building') and closed:
            p = Polygon([loc[n] for n in ids]).buffer(0)
            if not p.is_empty: buildings.append(p)
        elif t.get('highway') in MAIN and t.get('area') != 'yes':
            roads.append(LineString([loc[n] for n in ids]).buffer(MAIN[t['highway']] / 2 + 2, cap_style=2))
        elif closed and TAKEN(t):
            p = Polygon([loc[n] for n in ids]).buffer(0)
            if not p.is_empty: taken.append(p)
    # multipolygons already there (water, scrub, wetlands, ...)
    from tiles import Tiles
    import tempfile
    T = Tiles(a.db, tempfile.mkdtemp())
    for r, t in db.execute("SELECT id, tags FROM relations WHERE visible = 1 AND tags LIKE '%multipolygon%'"):
        t = json.loads(t)
        if not TAKEN(t): continue
        outers = [Polygon([loc[n] for n in nodes[ref]]) for (ref,) in db.execute(
            "SELECT ref FROM relation_members WHERE relation_id = ? AND type = 'way' AND role = 'outer'", (r,))
            if len(nodes[ref]) >= 4 and nodes[ref][0] == nodes[ref][-1]]
        if outers: taken.append(unary_union([o.buffer(0) for o in outers]))
    print(f'{len(buildings)} buildings, {len(roads)} main roads, {len(taken)} areas already there', flush=True)

    built = unary_union([b.buffer(GROW, join_style=2) for b in buildings]).buffer(-SHRINK, join_style=2)
    land = MI.land_xy(a.db)
    built = built.intersection(land).difference(unary_union(roads)).difference(unary_union(taken)).buffer(0)
    btree = STRtree(buildings)
    w_ = MI.Writer()
    kinds = Counter()
    for p in getattr(built, 'geoms', [built]):
        if p.geom_type != 'Polygon' or p.area < MIN_AREA: continue
        inside = [buildings[k] for k in btree.query(p) if buildings[k].centroid.within(p)]
        if len(inside) < MIN_BUILDINGS: continue
        areas = np.array([b.area for b in inside])
        cover = areas.sum() / p.area
        kind = 'commercial' if np.median(areas) >= 600 or cover >= 0.35 else 'residential'
        p = p.simplify(1.5)
        p = Polygon(p.exterior, [h for h in p.interiors if Polygon(h).area >= 2000])
        if p.is_empty or not p.is_valid: continue
        tags = {'landuse': kind, **MI.REVIEW, 'source': 'OpenGTAMap model (building clusters)'}
        outer = MI.ring_ways(w_, p.exterior.coords)
        if not p.interiors and len(outer) == 1: w_.way(outer[0], tags)
        else:
            mem = [(w_.way(ids, {}), 'outer') for ids in outer]
            for h in p.interiors: mem += [(w_.way(ids, {}), 'inner') for ids in MI.ring_ways(w_, h.coords)]
            w_.relation(mem, {'type': 'multipolygon', **tags})
        kinds[kind] += 1; kinds[kind + ' km2'] += p.area / 1e6
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/landuse_built.py">\n<create>\n')
        for kind in ('node', 'way', 'relation'):
            for line in w_.creates[kind]: f.write(line + '\n')
        f.write('</create>\n</osmChange>\n')
    print({k: round(v, 2) if isinstance(v, float) else v for k, v in kinds.items()})


if __name__ == '__main__':
    main()
