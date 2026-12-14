#!/usr/bin/env python3
"""Pulls what the training tiles need out of an OSM extract.

    python3 ml/osm_extract.py source/osm/florida-latest.osm.pbf build/ml/miami.pkl \
        --bbox -80.50,25.40,-80.05,26.40

Keeps ways (and multipolygon areas) of the kinds the GTA map draws: roads,
railways, buildings, water, green, sand, coastline. Coordinates become local
metres (x east, y north) around the box's centre, so the renderer can work in
the same units as the GTA map.
"""
import argparse, math, pickle, sys
import osmium

ROADS = {'motorway', 'motorway_link', 'trunk', 'trunk_link', 'primary', 'primary_link', 'secondary',
         'secondary_link', 'tertiary', 'tertiary_link', 'residential', 'unclassified', 'living_street',
         'service', 'road', 'pedestrian', 'track'}
GREEN = {('leisure', 'park'), ('leisure', 'garden'), ('leisure', 'golf_course'), ('leisure', 'pitch'),
         ('landuse', 'grass'), ('landuse', 'meadow'), ('landuse', 'forest'), ('natural', 'wood'),
         ('natural', 'scrub'), ('natural', 'grassland'), ('natural', 'wetland'), ('landuse', 'recreation_ground'),
         ('landuse', 'cemetery'), ('landuse', 'village_green')}
# a nature reserve is a boundary, not a land cover: in the Everglades it
# spans sea, marsh and islands alike, so it is left out
WOOD = {('landuse', 'forest'), ('natural', 'wood'), ('natural', 'wetland'), ('natural', 'scrub')}
SAND = {('natural', 'beach'), ('natural', 'sand'), ('leisure', 'golf_course_bunker')}
WATER = {('natural', 'water'), ('waterway', 'riverbank'), ('landuse', 'reservoir'), ('landuse', 'basin'),
         ('leisure', 'swimming_pool'), ('natural', 'bay')}


PAVED = {('highway', 'pedestrian'), ('place', 'square'), ('aeroway', 'apron'),
         ('area:highway', 'yes'), ('landuse', 'garages'), ('amenity', 'fuel'), ('man_made', 'pier')}


def kind_of(t):
    hw = t.get('highway')
    if hw in ROADS:
        if t.get('area') == 'yes': return 'paved'
        # drawn on the map like a road, but not one: parking aisles, driveways
        if hw == 'service' and t.get('service') in ('driveway', 'parking_aisle', 'drive-through', 'emergency_access'): return 'aisle'
        return 'road'
    # car parks: the GTA map draws them as ground with light lanes (the aisles)
    if t.get('amenity') == 'parking' or t.get('parking') in ('surface', 'multi-storey'): return 'parking'
    if set(t.items()) & PAVED: return 'paved'
    if t.get('railway') in ('rail', 'light_rail', 'subway', 'monorail') and t.get('tunnel') != 'yes': return 'rail'
    if 'building' in t and t.get('building') != 'no': return 'building'
    if t.get('natural') == 'coastline': return 'coastline'
    kv = set(t.items())
    if kv & WATER: return 'water'
    if kv & SAND: return 'sand'
    if kv & WOOD: return 'wood'
    if kv & GREEN: return 'grass'
    if t.get('waterway') in ('river', 'canal'): return 'waterway'
    return None


class H(osmium.SimpleHandler):
    def __init__(self, box, lat0, lon0):
        super().__init__()
        self.box, self.lat0, self.lon0 = box, lat0, lon0
        self.kx = 111320 * math.cos(math.radians(lat0)); self.ky = 110540
        self.out = []

    def xy(self, loc):
        return ((loc.lon - self.lon0) * self.kx, (loc.lat - self.lat0) * self.ky)

    def way(self, w):
        t = {tag.k: tag.v for tag in w.tags}
        k = kind_of(t)
        if not k: return
        try:
            pts = [(n.ref, n.location) for n in w.nodes]
        except osmium.InvalidLocationError:
            return
        if not pts: return
        lons = [p[1].lon for p in pts]; lats = [p[1].lat for p in pts]
        b = self.box
        if max(lons) < b[0] or min(lons) > b[2] or max(lats) < b[1] or min(lats) > b[3]: return
        keep = {key: t[key] for key in ('highway', 'railway', 'bridge', 'tunnel', 'layer', 'oneway', 'service', 'area', 'name', 'lanes') if key in t}
        self.out.append((k, keep, [r for r, _ in pts], [self.xy(l) for _, l in pts]))

    def area(self, a):
        if a.from_way(): return                        # closed ways are handled as ways
        t = {tag.k: tag.v for tag in a.tags}
        k = kind_of(t)
        if k not in ('water', 'grass', 'wood', 'sand', 'building', 'paved', 'parking'): return
        try:
            for outer in a.outer_rings():
                ring = [self.xy(n.location) for n in outer]
                holes = [[self.xy(n.location) for n in inner] for inner in a.inner_rings(outer)]
                lon = [n.location.lon for n in outer]; lat = [n.location.lat for n in outer]
                b = self.box
                if max(lon) < b[0] or min(lon) > b[2] or max(lat) < b[1] or min(lat) > b[3]: continue
                self.out.append((k + '_mp', {}, None, (ring, holes)))
        except osmium.InvalidLocationError:
            return


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('pbf'); ap.add_argument('out')
    ap.add_argument('--bbox', default='-80.50,25.40,-80.05,26.40')
    a = ap.parse_args()
    box = [float(v) for v in a.bbox.split(',')]
    h = H(box, (box[1] + box[3]) / 2, (box[0] + box[2]) / 2)
    h.apply_file(a.pbf, locations=True, idx='flex_mem')
    pickle.dump({'box': box, 'lat0': h.lat0, 'lon0': h.lon0, 'features': h.out}, open(a.out, 'wb'))
    from collections import Counter
    print(len(h.out), 'features', Counter(f[0] for f in h.out))
