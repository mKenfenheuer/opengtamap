#!/usr/bin/env python3
"""Place names, districts and points of interest from GTADB's landmarks.

    python3 ml/gtadb_places.py DB OUT.osc [--landmarks source/gtadb/map/data/6/landmarks.json]

GTADB's landmark list (map/data/6/landmarks.json, CC BY 4.0) gives every
landmark an in-game position (metres, the map's own) and a name of the form
"Name, Neighbourhood, Town" (or "Name, Town"), with categories such as
hotel, #gas or residential. Real-world counterparts in the file are not used.

Places, as nodes at the medoid of their landmarks (the landmark nearest all
others), with at least 4 landmarks each; a name that comes up in both parts
is what it is more often:
    the last part      Vice City place=city; keys and islands place=island;
                       "... County" place=county; Leonida place=state;
                       other towns place=town (airports, ports and raceways
                       are not places)
    the part before    place=suburb (50 landmarks or more) or
                       place=neighbourhood; names of streets, bridges and
                       buildings are left out

Points of interest: landmarks with a name and a category OSM has a tag for
become nodes (#gas amenity=fuel, hotel tourism=hotel, ...). Named
residential, industrial and other buildings give their name to the building
they stand in, if it has none; named natural landmarks to the water they lie
in. Demolished, closed and "may not exist" landmarks are left out, as are
duplicates (same name within 40 m). Everything carries source=GTADB.
"""
import argparse, json, re, sqlite3, sys, os
from collections import Counter, defaultdict
from xml.sax.saxutils import quoteattr

import numpy as np
import shapely
from shapely.geometry import Point, Polygon

M = 111320.0
POI = {
    '#gas': {'amenity': 'fuel'}, '#supermarket': {'shop': 'supermarket'}, 'supermarket': {'shop': 'supermarket'},
    '#bar': {'amenity': 'bar'}, '#hospital': {'amenity': 'hospital'}, '#police': {'amenity': 'police'},
    '#marina': {'leisure': 'marina'}, '#train': {'railway': 'station', 'train': 'yes'},
    '#metro': {'railway': 'station', 'subway': 'yes'}, '#metromover': {'railway': 'station', 'monorail': 'yes'},
    '#bus': {'highway': 'bus_stop'}, '#clothes': {'shop': 'clothes'}, '#hair': {'shop': 'hairdresser'},
    '#guns': {'shop': 'weapons'}, '#modshop': {'shop': 'car_repair'}, "#pay'n'spray": {'shop': 'car_repair'},
    '#electronics': {'shop': 'electronics'}, '#tennis': {'leisure': 'pitch', 'sport': 'tennis'},
    '#racetrack': {'leisure': 'track', 'sport': 'motor'}, '#food': {'amenity': 'fast_food'}, '#vendor': {'shop': 'kiosk'},
    '#airport': {'aeroway': 'aerodrome'}, '#landmark': {'tourism': 'attraction'}, '#curiosity': {'tourism': 'attraction'},
    'hotel': {'tourism': 'hotel'}, 'restaurant': {'amenity': 'restaurant'}, 'landmark': {'tourism': 'attraction'},
    'government': {'office': 'government'}, 'events': {'amenity': 'events_venue'}, 'office': {'office': 'yes'},
    'retail': {'shop': 'yes'},
}
SKIP = {'demolished', '//may-not-exist', 'closed'}
NOT_A_PLACE = re.compile(r'\b(St|Ave|Blvd|Rd|Dr|Hwy|Route|Bridge|Tunnel|Building|Prison|Tower|Train|Lake|Airport|Raceway|Port|Station|Mall|Park|Club|Hotel|Oceanarium)\b')
SOURCE = {'source': 'GTADB'}


def place_kind(name):
    if name == 'Vice City': return 'city'
    if name == 'Leonida': return 'state'
    if name.endswith('County'): return 'county'
    if re.search(r'\b(Key|Keys|Island|Islands)\b', name): return 'island'
    if NOT_A_PLACE.search(name): return None
    return 'town'


def medoid(pts):
    pts = np.asarray(pts, float)
    if len(pts) > 400: pts = pts[np.random.default_rng(0).choice(len(pts), 400, replace=False)]
    d = np.hypot(*(pts[:, None] - pts[None]).transpose(2, 0, 1)).sum(1)
    return pts[d.argmin()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('out'); ap.add_argument('--landmarks', default='source/gtadb/map/data/6/landmarks.json')
    a = ap.parse_args()
    lm = []
    for k, v in json.load(open(a.landmarks)).items():
        if not v[1] or len(v[1]) < 2: continue
        parts = [p.strip() for p in v[0].split(',')]
        tags = set(v[6] or [])
        lm.append({'id': k, 'parts': parts, 'xy': (float(v[1][0]), float(v[1][1])), 'tags': tags})
    print(len(lm), 'landmarks with a position')

    # places
    towns, hoods = defaultdict(list), defaultdict(list)
    for l in lm:
        p = l['parts']
        if p[-1] and p[-1] != '?': towns[p[-1]].append(l['xy'])
        if len(p) >= 3 and p[-2] and p[-2] != '?': hoods[(p[-2], p[-1])].append(l['xy'])
    # a name can come up in both places ("X, Peacock Bay" and "X, Peacock Bay,
    # Vice City"): it is what it is more often, with all its landmarks
    hood_pts = defaultdict(list)
    for (name, town), pts in hoods.items(): hood_pts[name] += pts
    places = []
    for name in set(towns) | set(hood_pts):
        t, h = towns.get(name, []), hood_pts.get(name, [])
        pts = t + h
        if len(pts) < 4: continue
        if len(t) > len(h):
            kind = place_kind(name)
        else:
            kind = None if NOT_A_PLACE.search(name) or name in ('Leonida',) else ('suburb' if len(pts) >= 50 else 'neighbourhood')
        if kind: places.append((name, kind, medoid(pts)))
    print('places:', dict(Counter(k for _, k, _ in places)))

    # buildings and water from the database, for names
    db = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
    polys, info = [], []
    for w, v, t in db.execute("""SELECT id, version, tags FROM ways WHERE visible = 1 AND (tags LIKE '%"building"%' OR tags LIKE '%"natural": "water"%')"""):
        t = json.loads(t)
        c = db.execute('SELECT n.lon, n.lat FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id WHERE wn.way_id = ? ORDER BY wn.seq', (w,)).fetchall()
        if len(c) < 4 or c[0] != c[-1]: continue
        p = Polygon([(x * M, y * M) for x, y in c]).buffer(0)
        if p.is_empty: continue
        nodes = [r[0] for r in db.execute('SELECT node_id FROM way_nodes WHERE way_id = ? ORDER BY seq', (w,))]
        polys.append(p); info.append((w, v, t, nodes))
    tree = shapely.STRtree(polys)

    pois, named, seen, skipped = [], {}, [], Counter()
    for l in lm:
        name = l['parts'][0]
        if not name or name == '?' or len(l['parts']) < 2 and False: skipped['no name'] += 1; continue
        if l['tags'] & SKIP: skipped['demolished/closed'] += 1; continue
        x, y = l['xy']
        if any(n == name and abs(x - sx) < 40 and abs(y - sy) < 40 for n, sx, sy in seen): skipped['duplicate'] += 1; continue
        seen.append((name, x, y))
        tag = next((POI[t] for t in sorted(l['tags'], key=lambda t: not t.startswith('#')) if t in POI), None)
        if tag:
            pois.append((x, y, {'name': name, **tag, **SOURCE})); continue
        hit = [info[i] for i in tree.query(Point(x, y), predicate='within')]
        want_water = 'natural' in l['tags']
        hit = [h for h in hit if (h[2].get('natural') == 'water') == want_water and 'name' not in h[2] and h[0] not in named]
        if hit:
            w, v, t, nodes = hit[0]
            named[w] = (v, {**t, 'name': name}, nodes)
        else:
            skipped['no category, nothing to name'] += 1
    print('points of interest:', len(pois), dict(Counter(next(iter(set(t) - {'name', 'source'})) for _, _, t in pois).most_common(12)))
    print('named buildings and water:', len(named), ' skipped:', dict(skipped))

    tag = lambda t: ''.join(f'<tag k={quoteattr(k)} v={quoteattr(str(v))}/>' for k, v in t.items())
    nid = -1
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/gtadb_places.py">\n<create>\n')
        for name, kind, (x, y) in places:
            f.write(f'<node id="{nid}" version="0" lat="{y / M:.9f}" lon="{x / M:.9f}">' + tag({'place': kind, 'name': name, **SOURCE}) + '</node>\n'); nid -= 1
        for x, y, t in pois:
            f.write(f'<node id="{nid}" version="0" lat="{y / M:.9f}" lon="{x / M:.9f}">' + tag(t) + '</node>\n'); nid -= 1
        f.write('</create>\n<modify>\n')
        for w, (v, t, nodes) in named.items():
            f.write(f'<way id="{w}" version="{v}">' + ''.join(f'<nd ref="{n}"/>' for n in nodes) + tag(t) + '</way>\n')
        f.write('</modify>\n</osmChange>\n')


if __name__ == '__main__':
    main()
