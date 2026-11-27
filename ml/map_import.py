#!/usr/bin/env python3
"""Turns the models' map (ml/map_merge.py) into an osmChange for the database.

    python3 ml/map_import.py DB MAP_DIR OUT.osc.gz [--margin 50]

DB is (a copy of) the map database; MAP_DIR holds roads.geojson and
areas.geojson. The osmChange replaces what is left of the first vectorised
import (changeset 1) with the models' roads, surfaces and buildings; load it
with osm/admin.py apply as a changeset of "OpenGTAMap import".

What it replaces: the ways and multipolygons of changeset 1 tagged highway,
building, natural=water/wood/sand or landuse=grass, and their nodes. Railways,
the coastline (changeset 4) and everything a mapper has saved stay as they
are.

Where mappers have worked: around every element a mapper's changeset
touched, a zone of MARGIN metres (holes filled) counts as checked by hand.
Old roads that lie mostly in such a zone stay; new roads are cut off at the
zone and at 6 m from the roads that stay, and their cut ends are joined to
the nearest node of a road that stays within 15 m. New buildings that
overlap a building that stays are left out.

Water is cut to the land the coastline encloses (the sea is not an area in
OSM). Areas with holes or more than 1,900 nodes become multipolygons whose
rings are split into ways of at most 1,900 nodes.

Every new way and relation is tagged source=OpenGTAMap model and
ogm:review=model: the editor and the map highlight these until a mapper has
checked them and removed ogm:review.
"""
import argparse, gzip, json, math, os, sqlite3, sys, tempfile
from collections import Counter, defaultdict
from xml.sax.saxutils import quoteattr

import numpy as np
import shapely, shapely.prepared
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon, MultiPolygon
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'osm'))
import tiles as T

M = 111320.0
IMPORT_CS = 1
REVIEW = {'source': 'OpenGTAMap model', 'ogm:review': 'model'}
MAX_NODES = 1900
CUT_CLEAR, CUT_SNAP, END_SNAP = 6.0, 15.0, 5.0


def replaced(t):
    return ('highway' in t or 'building' in t or t.get('natural') in ('water', 'wood', 'sand', 'scrub', 'beach')
            or t.get('landuse') == 'grass')


def land_xy(db_path):
    """The land inside the coastline, in in-game metres."""
    with tempfile.TemporaryDirectory() as d:
        parts, _ = T.Tiles(db_path, d).land_polygons()
    def back(a):
        lon = np.degrees(a[:, 0] / T.R); lat = np.degrees(2 * np.arctan(np.exp(a[:, 1] / T.R)) - np.pi / 2)
        return np.column_stack([lon * M, lat * M])
    return unary_union([shapely.transform(p, back) for p in parts])


class Old:
    """The database as it is: visible elements, their versions and tags."""
    def __init__(self, path):
        db = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
        self.node = {i: (lon * M, lat * M, v, c, json.loads(t) if t else {})
                     for i, lon, lat, v, c, t in db.execute('SELECT id, lon, lat, version, changeset, tags FROM nodes WHERE visible = 1')}
        self.way = {i: (v, c, json.loads(t) if t else {}) for i, v, c, t in db.execute('SELECT id, version, changeset, tags FROM ways WHERE visible = 1')}
        self.nodes = defaultdict(list)
        for w, n in db.execute('SELECT wn.way_id, wn.node_id FROM way_nodes wn JOIN ways w ON w.id = wn.way_id WHERE w.visible = 1 ORDER BY wn.way_id, wn.seq'):
            self.nodes[w].append(n)
        self.rel = {i: (v, c, json.loads(t) if t else {}) for i, v, c, t in db.execute('SELECT id, version, changeset, tags FROM relations WHERE visible = 1')}
        self.members = defaultdict(list)
        for r, t, ref, role in db.execute('SELECT m.relation_id, m.type, m.ref, m.role FROM relation_members m JOIN relations r ON r.id = m.relation_id WHERE r.visible = 1 ORDER BY m.relation_id, m.seq'):
            self.members[r].append((t, ref, role))
        self.user_cs = {r[0] for r in db.execute('SELECT c.id FROM changesets c JOIN users u ON u.id = c.user_id WHERE u.role != ?', ('system',))}
        # what mappers touched, deleted elements included (their last place)
        q = ','.join(map(str, self.user_cs)) or '0'
        self.touched = []
        for (w,) in db.execute(f'SELECT id FROM ways WHERE changeset IN ({q})'):
            c = db.execute('SELECT n.lon, n.lat FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id WHERE wn.way_id = ? ORDER BY wn.seq', (w,)).fetchall()
            if len(c) >= 2: self.touched.append(LineString([(x * M, y * M) for x, y in c]))
        for x, y in db.execute(f'SELECT lon, lat FROM nodes WHERE changeset IN ({q})'):
            self.touched.append(Point(x * M, y * M))

    def xy(self, w):
        return [self.node[n][:2] for n in self.nodes[w]]


def zones(old, margin):
    if not old.touched: return Polygon()
    z = unary_union([g.buffer(margin) for g in old.touched])
    return unary_union([Polygon(p.exterior) for p in getattr(z, 'geoms', [z])])


def plan_deletes(old, zone):
    """Which old elements go, and which old roads stay in the zones."""
    del_rel, del_way, keep_road = set(), set(), set()
    in_kept_rel = set()
    for r, (v, c, t) in old.rel.items():
        mem = old.members[r]
        if c == IMPORT_CS and t.get('type') == 'multipolygon' and replaced(t) and \
                all(m[0] == 'way' and m[1] in old.way and old.way[m[1]][1] == IMPORT_CS for m in mem):
            del_rel.add(r)
        else:
            in_kept_rel |= {(m[0], m[1]) for m in mem}
    for r in del_rel:
        for kind, w, _ in old.members[r]:
            if ('way', w) in in_kept_rel: continue
            t = old.way[w][2]
            if not t or replaced(t): del_way.add(w)
    zt = shapely.prepared.prep(zone) if not zone.is_empty else None
    for w, (v, c, t) in old.way.items():
        if c != IMPORT_CS or not replaced(t) or ('way', w) in in_kept_rel: continue
        if 'highway' in t and zt is not None:
            ln = LineString(old.xy(w)) if len(old.nodes[w]) >= 2 else None
            if ln is not None and zt.intersects(ln) and ln.intersection(zone).length >= 0.5 * ln.length:
                keep_road.add(w); continue
        del_way.add(w)
    used = Counter()
    for w in old.way:
        if w in del_way: continue
        for n in set(old.nodes[w]): used[n] += 1
    for r in old.rel:
        if r in del_rel: continue
        for kind, ref, _ in old.members[r]:
            if kind == 'node': used[ref] += 1
    del_node = set()
    for w in del_way:
        for n in old.nodes[w]:
            x, y, v, c, t = old.node[n]
            if c == IMPORT_CS and not used[n] and set(t) <= {'fixme'}: del_node.add(n)
    return del_rel, del_way, del_node, keep_road


def new_roads(old, path, zone, del_way):
    """Lines (class, [(x, y)]) cut clear of the zones and of the roads that stay."""
    feats = json.load(open(path))['features']
    lines = [(f['properties']['highway'], [(x * M, y * M) for x, y in f['geometry']['coordinates']]) for f in feats]
    staying = [w for w, (v, c, t) in old.way.items() if 'highway' in t and w not in del_way and len(old.nodes[w]) >= 2]
    stay_geom = unary_union([LineString(old.xy(w)) for w in staying]).buffer(CUT_CLEAR) if staying else Polygon()
    block = unary_union([zone, stay_geom])
    prep = shapely.prepared.prep(block) if not block.is_empty else None
    out = []
    for cl, l in lines:
        ln = LineString(l)
        if prep is None or not prep.intersects(ln):
            out.append((cl, l, set())); continue
        rest = ln.difference(block)
        for p in getattr(rest, 'geoms', [rest]):
            if p.geom_type != 'LineString' or p.length < 4: continue
            c = list(p.coords)
            cut = {k for k, q in ((0, c[0]), (1, c[-1])) if q not in (l[0], l[-1])}
            out.append((cl, c, cut))
    return out, staying


def chains(lines):
    """Joins the lines end to end through nodes where exactly two of the same class meet."""
    key = lambda p: (round(p[0], 2), round(p[1], 2))
    ends = defaultdict(list)
    for i, (cl, c, cut) in enumerate(lines):
        ends[key(c[0])].append((i, 0)); ends[key(c[-1])].append((i, 1))
    used, out = set(), []
    def through(k, cl):
        e = ends[k]
        return len(e) == 2 and all(lines[i][0] == cl for i, _ in e)
    for i, (cl, c, cut) in enumerate(lines):
        if i in used: continue
        used.add(i)
        seq = list(c); cut_s, cut_e = 0 in cut, 1 in cut
        for direction in (1, 0):                         # grow at the end, then at the start
            while True:
                k = key(seq[-1]) if direction else key(seq[0])
                if not through(k, cl): break
                nxt = [(j, s) for j, s in ends[k] if j not in used]
                if not nxt: break
                j, s = nxt[0]; used.add(j)
                cj = lines[j][1]
                if direction:
                    add = cj if s == 0 else cj[::-1]; seq += add[1:]
                    cut_e = (1 in lines[j][2]) if s == 0 else (0 in lines[j][2])
                else:
                    add = cj if s == 1 else cj[::-1]; seq = add[:-1] + seq
                    cut_s = (0 in lines[j][2]) if s == 1 else (1 in lines[j][2])
        out.append((cl, seq, cut_s, cut_e))
    return out


def new_areas(path, land, old, del_way, del_rel):
    feats = json.load(open(path))['features']
    kept_bld = []
    for w, (v, c, t) in old.way.items():
        if w in del_way or 'building' not in t or len(old.nodes[w]) < 4: continue
        p = Polygon(old.xy(w)).buffer(0)
        if not p.is_empty: kept_bld.append(p)
    tree = shapely.STRtree(kept_bld) if kept_bld else None
    lp = shapely.prepared.prep(land)
    out, dropped = [], Counter()
    for f in feats:
        tags = f['properties']
        rings = f['geometry']['coordinates']
        poly = Polygon([(x * M, y * M) for x, y in rings[0]], [[(x * M, y * M) for x, y in h] for h in rings[1:]]).buffer(0)
        if poly.is_empty: continue
        if tags.get('natural') == 'water' and not lp.contains(poly):
            poly = poly.intersection(land).buffer(0)
        if tags.get('building') and tree is not None:
            hit = [kept_bld[i] for i in tree.query(poly)]
            if any(h.intersection(poly).area > 0.1 * poly.area for h in hit):
                dropped['building over a kept one'] += 1; continue
        for p in getattr(poly, 'geoms', [poly]):
            if p.geom_type != 'Polygon' or p.area < (8 if tags.get('building') else 20): continue
            p = p.simplify(0.25)
            if p.is_empty or p.geom_type != 'Polygon': continue
            out.append((tags, p))
    return out, dropped


class Writer:
    def __init__(self):
        self.creates = {'node': [], 'way': [], 'relation': []}
        self.next = {'node': -1, 'way': -1, 'relation': -1}
        self.where = {}

    def new_id(self, kind):
        i = self.next[kind]; self.next[kind] -= 1; return i

    def node(self, x, y, share=True):
        k = (round(x, 2), round(y, 2))
        if share and k in self.where: return self.where[k]
        i = self.new_id('node')
        self.creates['node'].append(f'<node id="{i}" version="0" lat="{y / M:.9f}" lon="{x / M:.9f}"/>')
        if share: self.where[k] = i
        return i

    @staticmethod
    def tags(t):
        return ''.join(f'<tag k={quoteattr(k)} v={quoteattr(str(v))}/>' for k, v in t.items())

    def way(self, nds, tags):
        i = self.new_id('way')
        self.creates['way'].append(f'<way id="{i}" version="0">' + ''.join(f'<nd ref="{n}"/>' for n in nds) + self.tags(tags) + '</way>')
        return i

    def relation(self, members, tags):
        i = self.new_id('relation')
        self.creates['relation'].append(f'<relation id="{i}" version="0">' + ''.join(
            f'<member type="way" ref="{r}" role="{role}"/>' for r, role in members) + self.tags(tags) + '</relation>')
        return i


def ring_ways(w, coords):
    """One closed ring as node ids, split into pieces of at most MAX_NODES."""
    pts = list(coords)[:-1]
    ids = [w.node(x, y, share=False) for x, y in pts]
    ids.append(ids[0])
    if len(ids) <= MAX_NODES: return [ids]
    out = []
    for s in range(0, len(ids) - 1, MAX_NODES - 1):
        out.append(ids[s:s + MAX_NODES])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('map'); ap.add_argument('out')
    ap.add_argument('--margin', type=float, default=50)
    a = ap.parse_args()
    old = Old(a.db)
    zone = zones(old, a.margin)
    print(f'mapped by hand: {len(old.touched)} elements, zones {zone.area / 1e4:.1f} ha', flush=True)
    del_rel, del_way, del_node, keep_road = plan_deletes(old, zone)
    print(f'delete: {len(del_rel)} relations, {len(del_way)} ways, {len(del_node)} nodes; {len(keep_road)} old roads stay in the zones', flush=True)

    w = Writer()
    # roads
    lines, staying = new_roads(old, f'{a.map}/roads.geojson', zone, del_way)
    stay_nodes = sorted({n for s in staying for n in old.nodes[s]})
    stay_xy = np.array([old.node[n][:2] for n in stay_nodes]) if stay_nodes else np.zeros((0, 2))
    stay_tree = cKDTree(stay_xy) if len(stay_xy) else None
    roads = chains(lines)
    deg = Counter()
    k2 = lambda p: (round(p[0], 2), round(p[1], 2))
    for cl, c, _, _ in roads:
        deg[k2(c[0])] += 1; deg[k2(c[-1])] += 1
    joined = 0
    for cl, c, cut_s, cut_e in roads:
        ids = []
        for k, (x, y) in enumerate(c):
            end = k == 0 or k == len(c) - 1
            if end and stay_tree is not None and deg[k2((x, y))] == 1:
                r = CUT_SNAP if (k == 0 and cut_s) or (k == len(c) - 1 and cut_e) else END_SNAP
                d, j = stay_tree.query((x, y))
                if d <= r:
                    ids.append(stay_nodes[j]); joined += 1; continue
            ids.append(w.node(x, y, share=end))
        ids = [n for i, n in enumerate(ids) if i == 0 or n != ids[i - 1]]
        if len(ids) < 2: continue
        for s in range(0, len(ids) - 1, MAX_NODES - 1):
            w.way(ids[s:s + MAX_NODES], {'highway': cl, **REVIEW})
    n_roads = len(w.creates['way'])
    print(f'roads: {n_roads} ways ({len(lines)} pieces), {joined} ends joined to roads that stay', flush=True)

    # areas
    land = land_xy(a.db)
    areas, dropped = new_areas(f'{a.map}/areas.geojson', land, old, del_way, del_rel)
    kinds = Counter()
    for tags, p in areas:
        t = {**tags, **REVIEW}
        kinds[json.dumps(tags, sort_keys=True)] += 1
        outer = ring_ways(w, p.exterior.coords)
        if not p.interiors and len(outer) == 1:
            w.way(outer[0], t); continue
        mem = [(w.way(ids, {}), 'outer') for ids in outer]
        for h in p.interiors:
            mem += [(w.way(ids, {}), 'inner') for ids in ring_ways(w, h.coords)]
        w.relation(mem, {'type': 'multipolygon', **t})
    print(f'areas: {len(areas)} ({dict(dropped)} left out)', {k: v for k, v in kinds.most_common()}, flush=True)

    with gzip.open(a.out, 'wt', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/map_import.py">\n')
        f.write('<delete>\n')
        for r in sorted(del_rel): f.write(f'<relation id="{r}" version="{old.rel[r][0]}"/>\n')
        for x in sorted(del_way): f.write(f'<way id="{x}" version="{old.way[x][0]}"/>\n')
        f.write('</delete>\n<delete if-unused="true">\n')
        for n in sorted(del_node): f.write(f'<node id="{n}" version="{old.node[n][2]}"/>\n')
        f.write('</delete>\n<create>\n')
        for kind in ('node', 'way', 'relation'):
            for line in w.creates[kind]: f.write(line + '\n')
        f.write('</create>\n</osmChange>\n')
    print(f'{a.out}: delete {len(del_rel)} relations, {len(del_way)} ways, {len(del_node)} nodes; create '
          f'{len(w.creates["node"])} nodes, {len(w.creates["way"])} ways, {len(w.creates["relation"])} relations')


if __name__ == '__main__':
    main()
