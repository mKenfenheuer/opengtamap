#!/usr/bin/env python3
"""Exports the edited map from the database.

    python3 osm/export.py [--db POSTGRESQL_URL] [--out build/osm] [--gzip]

Writes two files:
- leonida.osm: OpenStreetMap XML, the input for the vector tile build
  (tilemaker or planetiler read it after `osmium cat leonida.osm -o leonida.osm.pbf`);
- leonida.geojson: every tagged feature as GeoJSON (points, lines, polygons;
  multipolygon relations assembled), for quick looks and scripts.
Deleted entities are left out. Safe to run while the editor is running: it
reads the database as it was when the export began.
With --gzip both end up compressed (leonida.osm.gz, leonida.geojson.gz),
each replacing the last one only once it is complete: the server offers
them for download (/download/, linked on the copyright page).
"""
import argparse, json, os, sys
from xml.sax.saxutils import quoteattr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import osmdb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default=None, help='the PostgreSQL database (default: OGM_DATABASE_URL)')
    ap.add_argument('--out', default=os.path.join(ROOT, 'build', 'osm'))
    ap.add_argument('--gzip', action='store_true')
    a = ap.parse_args()
    write(osmdb.connect(a.db, max_size=2), a.out, a.gzip)


def write(db, out, gz=False):
    """leonida.osm and leonida.geojson (or, with gz, .osm.gz and .geojson.gz) in
    out, from the database db (osmdb.PG) as it is when this begins."""
    os.makedirs(out, exist_ok=True)
    with db.snapshot():
        _write(db, out)
    if gz:
        import gzip, shutil
        for name in ('leonida.osm', 'leonida.geojson'):
            src = f'{out}/{name}'
            # no time stamp in the gzip header: the same map gives the same file (git sees no change)
            with open(src, 'rb') as fi, open(src + '.gz.part', 'wb') as raw, \
                 gzip.GzipFile(filename='', mode='wb', compresslevel=6, fileobj=raw, mtime=0) as fo: shutil.copyfileobj(fi, fo)
            os.replace(src + '.gz.part', src + '.gz'); os.remove(src)


def _write(db, out):
    tagx = lambda t: ''.join(f'<tag k={quoteattr(k)} v={quoteattr(v)}/>' for k, v in osmdb.tags_of(t).items())

    loc = {}
    with open(f'{out}/leonida.osm', 'w') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osm version="0.6" generator="Leonida Mapper">\n')
        for i, lat, lon, v, ts, t in db.stream('SELECT id, lat, lon, version, timestamp, tags FROM nodes WHERE visible = 1 ORDER BY id'):
            loc[i] = (lon, lat)
            f.write(f'<node id="{i}" version="{v}" timestamp="{ts}" lat="{lat}" lon="{lon}"' + (f'>{tagx(t)}</node>\n' if t else '/>\n'))
        nds = {}
        for w, n in db.stream('SELECT way_id, node_id FROM way_nodes ORDER BY way_id, seq'):
            nds.setdefault(w, []).append(n)
        ways = {}
        for i, v, ts, t in db.stream('SELECT id, version, timestamp, tags FROM ways WHERE visible = 1 ORDER BY id'):
            ways[i] = (nds.get(i, []), osmdb.tags_of(t))
            f.write(f'<way id="{i}" version="{v}" timestamp="{ts}">' + ''.join(f'<nd ref="{n}"/>' for n in nds.get(i, [])) + tagx(t) + '</way>\n')
        mem = {}
        for r, ty, ref, role in db.stream('SELECT relation_id, type, ref, role FROM relation_members ORDER BY relation_id, seq'):
            mem.setdefault(r, []).append((ty, ref, role))
        rels = {}
        for i, v, ts, t in db.stream('SELECT id, version, timestamp, tags FROM relations WHERE visible = 1 ORDER BY id'):
            rels[i] = (mem.get(i, []), osmdb.tags_of(t))
            f.write(f'<relation id="{i}" version="{v}" timestamp="{ts}">'
                    + ''.join(f'<member type="{ty}" ref="{ref}" role={quoteattr(role)}/>' for ty, ref, role in mem.get(i, []))
                    + tagx(t) + '</relation>\n')
        f.write('</osm>\n')

    # GeoJSON
    from shapely.geometry import Polygon, LineString, Point, mapping
    from shapely.ops import linemerge, polygonize, unary_union
    AREA_KEYS = {'building', 'landuse', 'natural', 'leisure', 'amenity', 'place', 'boundary', 'area', 'water', 'aeroway', 'man_made'}
    LINEAR = {'highway', 'railway', 'waterway', 'barrier', 'power'}
    feats = []
    def coords(ns): return [loc[n] for n in ns if n in loc]
    in_rel = {ref for ms, _ in rels.values() for ty, ref, _ in ms if ty == 'way'}
    for i, (_, t) in ((i, (None, osmdb.tags_of(t))) for i, t in db.stream('SELECT id, tags FROM nodes WHERE visible = 1 AND tags IS NOT NULL ORDER BY id')):
        feats.append({'type': 'Feature', 'id': f'n{i}', 'properties': t, 'geometry': mapping(Point(loc[i]))})
    for i, (ns, t) in ways.items():
        if not t: continue
        c = coords(ns)
        closed = len(ns) > 3 and ns[0] == ns[-1]
        is_area = closed and (t.get('area') == 'yes' or (AREA_KEYS & set(t)) and not (LINEAR & set(t) and t.get('area') != 'yes'))
        if is_area and len(c) >= 4: g = Polygon(c)
        elif len(c) >= 2: g = LineString(c)
        else: continue
        feats.append({'type': 'Feature', 'id': f'w{i}', 'properties': t, 'geometry': mapping(g)})
    for i, (ms, t) in rels.items():
        if t.get('type') not in ('multipolygon', 'boundary'): continue
        outer = [LineString(coords(ways[ref][0])) for ty, ref, role in ms if ty == 'way' and ref in ways and role != 'inner' and len(ways[ref][0]) > 1]
        inner = [LineString(coords(ways[ref][0])) for ty, ref, role in ms if ty == 'way' and ref in ways and role == 'inner' and len(ways[ref][0]) > 1]
        outs = list(polygonize(linemerge(outer) if outer else []))
        ins = list(polygonize(linemerge(inner) if inner else []))
        if not outs: continue
        g = unary_union(outs)
        if ins: g = g.difference(unary_union(ins))
        props = {k: v for k, v in t.items() if k != 'type'}
        feats.append({'type': 'Feature', 'id': f'r{i}', 'properties': props, 'geometry': mapping(g)})
    json.dump({'type': 'FeatureCollection', 'features': feats}, open(f'{out}/leonida.geojson', 'w'))
    print(f'{len(loc)} nodes, {len(ways)} ways, {len(rels)} relations -> {out}/leonida.osm')
    print(f'{len(feats)} features -> {out}/leonida.geojson')


if __name__ == '__main__':
    main()
