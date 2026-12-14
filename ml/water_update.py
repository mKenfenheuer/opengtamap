#!/usr/bin/env python3
"""Brings the surface model's new water into the map, where the map's
water is wrong: shallow water mapped as land, roofs, scrub or grass.

    python3 ml/water_update.py DB MAP_DIR OUT.osc.gz [--cls areas3] [--margin 50] [--report OUT.json]

DB is a SQLite copy of the map (osm/snapshot.py). MAP_DIR is the whole-map
run (ml/map_windows.py): win/windows.json and, in MAP_DIR/CLS, the surface
model's classes per window (ml/area_infer.py or ml/area_eval.py --out).

1. The water of every window's core (the middle 1792 px, as ml/map_merge.py
   keeps it) is traced and joined into one water surface; specks under 50 m²
   go, and so do islands under 100 m². The sea is not an area in OSM, so the
   water is cut to the land inside the coastline.
2. A body of that water counts where it holds at least --min-gain m² of
   water the map does not have yet (slivers along a shore that only moved
   a little do not count).
3. For each such body: the water areas the models drew there go, and the
   body (with their area added, so no water is lost) comes back as one
   natural=water area, its islands as inner rings, smoothed like
   ml/smooth_areas.py does. Buildings and squares the models drew mostly
   on that water go; land cover (scrub, grass, sand, beach, wetland) on it
   is cut back to the shore, so an island keeps its cover, and goes only
   where it lies all but wholly in the water.
4. A body that touches anything a mapper has saved (within --margin m of
   it, as ml/map_import.py counts it) is left alone and listed instead: a
   mapper has had a look there.

Only what the models drew and nobody has edited yet (ogm:review, no
mapper's changeset) is deleted or changed. New areas carry
source=OpenGTAMap model and ogm:review=model.

The result is an osmChange for osm/admin.py apply. Run ml/water_islands.py
on the map afterwards, so islands share their outline with the water.
"""
import argparse, gzip, json, os, sys
from collections import Counter, defaultdict

import cv2, numpy as np
import shapely, shapely.prepared
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from map_import import Old, Writer, ring_ways, land_xy, zones, M, REVIEW
from smooth_areas import smooth

C_WATER = 1
PX = 2.0
CORE0, CORE1 = 126, 1922          # the 1792 px core and 2 px either side, so neighbours join
COVER = {('natural', 'scrub'), ('natural', 'wood'), ('natural', 'sand'), ('natural', 'beach'), ('natural', 'wetland'),
         ('natural', 'grassland'), ('landuse', 'grass'), ('landuse', 'meadow')}
WATER = ('natural', 'water')


def kind_of(t):
    if t.get('natural') == 'water': return 'water'
    if 'building' in t: return 'building'
    if t.get('highway') == 'pedestrian' and t.get('area') == 'yes': return 'square'
    if any(t.get(k) == v for k, v in COVER): return 'cover'
    return None


def traced_water(map_dir, cls_dir):
    polys = []
    for w in json.load(open(f'{map_dir}/win/windows.json')):
        f = f'{map_dir}/{cls_dir}/{w["name"]}_cls.png'
        if not os.path.exists(f): continue
        m = np.zeros((2048, 2048), np.uint8)
        c = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        m[CORE0:CORE1, CORE0:CORE1] = (c[CORE0:CORE1, CORE0:CORE1] == C_WATER)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None: continue
        hier = hier[0]
        P = lambda c_: [(w['X0'] + (x + 0.5) / PX, w['Y1'] - (y + 0.5) / PX) for x, y in c_[:, 0]]
        for i, c_ in enumerate(cs):
            if hier[i][3] != -1 or cv2.contourArea(c_) < 200 or len(c_) < 3: continue
            holes, j = [], hier[i][2]
            while j != -1:
                if cv2.contourArea(cs[j]) >= 400 and len(cs[j]) >= 3: holes.append(P(cs[j]))
                j = hier[j][0]
            p = Polygon(P(c_), holes).buffer(0)
            if not p.is_empty: polys.append(p)
    return unary_union(polys)


def rings_of(old, members):
    """Join member ways into closed rings by role."""
    out = {'outer': [], 'inner': []}
    for role in out:
        segs = [list(old.nodes[ref]) for kind, ref, r in members if kind == 'way' and (r or 'outer') == role and ref in old.way and len(old.nodes[ref]) >= 2]
        while segs:
            ring = segs.pop(0)
            grew = True
            while ring[0] != ring[-1] and grew:
                grew = False
                for k, s in enumerate(segs):
                    if s[0] == ring[-1]: ring += s[1:]
                    elif s[-1] == ring[-1]: ring += s[::-1][1:]
                    elif s[-1] == ring[0]: ring = s + ring[1:]
                    elif s[0] == ring[0]: ring = s[::-1] + ring[1:]
                    else: continue
                    segs.pop(k); grew = True; break
            if ring[0] == ring[-1] and len(ring) >= 4: out[role].append([old.node[n][:2] for n in ring])
    return out


def geometry(old, kind, i):
    if kind == 'way':
        nd = old.nodes[i]
        if len(nd) < 4 or nd[0] != nd[-1]: return None
        return Polygon(old.xy(i)).buffer(0)
    r = rings_of(old, old.members[i])
    if not r['outer']: return None
    g = unary_union([Polygon(o).buffer(0) for o in r['outer']])
    if r['inner']: g = g.difference(unary_union([Polygon(h).buffer(0) for h in r['inner']]))
    return g.buffer(0)


def smoothed(p):
    """The polygon with every ring smoothed (sigma 3 m, 2 m or 1.2 m where that
    keeps the ring within 15 % of its area), or simplified to 0.25 m."""
    def ring(coords):
        xy = np.array(coords)[:-1]
        a0 = Polygon(xy).area
        for s in (3.0, 2.0, 1.2):
            r = smooth(xy, True, s)
            if r is not None and Polygon(r).is_valid and abs(Polygon(r).area - a0) <= 0.15 * a0: return r
        return np.array(Polygon(xy).simplify(0.25).exterior.coords)
    q = Polygon(ring(p.exterior.coords), [ring(h.coords) for h in p.interiors if Polygon(h).area >= 100]).buffer(0)
    return q if not q.is_empty else p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('map'); ap.add_argument('out')
    ap.add_argument('--cls', default='areas3'); ap.add_argument('--margin', type=float, default=50)
    ap.add_argument('--min-gain', type=float, default=200); ap.add_argument('--report')
    a = ap.parse_args()

    old = Old(a.db)
    mapper_cs = old.user_cs
    zone = zones(old, a.margin); zp = shapely.prepared.prep(zone) if not zone.is_empty else None
    land = land_xy(a.db)
    water = traced_water(a.map, a.cls).intersection(land).buffer(0)
    print(f'traced water on land: {water.area / 1e6:.3f} km²', flush=True)

    # what the map has, and whether the models still own it
    member_of = defaultdict(set)
    for r, mem in old.members.items():
        for kind, ref, _ in mem: member_of[(kind, ref)].add(r)
    def model_owned(kind, i):
        v, c, t = (old.way if kind == 'way' else old.rel)[i]
        if 'ogm:review' not in t or c in mapper_cs: return False
        if kind == 'relation':
            return all(m[0] != 'way' or (m[1] in old.way and old.way[m[1]][1] not in mapper_cs) for m in old.members[i])
        return True
    elems = []                                 # (kind, id, what, geometry, model-owned)
    for kind, table in (('way', old.way), ('relation', old.rel)):
        for i, (v, c, t) in table.items():
            k = kind_of(t)
            if k is None: continue
            g = geometry(old, kind, i)
            if g is None or g.is_empty: continue
            elems.append((kind, i, k, g, model_owned(kind, i)))
    tree = shapely.STRtree([e[3] for e in elems])
    print(f'{len(elems)} surfaces in the map ({Counter(e[2] for e in elems)})', flush=True)
    old_water = unary_union([e[3] for e in elems if e[2] == 'water'])

    bodies = [p for p in getattr(water, 'geoms', [water]) if p.geom_type == 'Polygon']
    gain_all = water.difference(old_water.buffer(1.0)).buffer(-2).buffer(2)
    gtree = shapely.STRtree([g for g in getattr(gain_all, 'geoms', [gain_all]) if g.area >= 20])
    gparts = gtree.geometries
    w = Writer()
    del_way, del_rel, report, skipped = set(), set(), [], []
    count = Counter()
    # bodies with new water; bodies that share an old water area are handled as one
    cands = []
    for body in bodies:
        gain = unary_union([gparts[k] for k in gtree.query(body) if gparts[k].intersects(body)]).intersection(body)
        if gain.area < a.min_gain: continue
        hits = [elems[k] for k in tree.query(body) if elems[k][3].intersects(body)]
        cands.append((body, gain, [e for e in hits if e[2] == 'water']))
    parent = list(range(len(cands)))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    owner = {}
    for k, (_, _, ow) in enumerate(cands):
        for e in ow:
            key = (e[0], e[1])
            if key in owner: parent[find(k)] = find(owner[key])
            else: owner[key] = k
    groups = defaultdict(list)
    for k in range(len(cands)): groups[find(k)].append(cands[k])
    done = set()
    for grp in groups.values():
        body = unary_union([g[0] for g in grp]); gain = unary_union([g[1] for g in grp])
        old_w = list({(e[0], e[1]): e for g in grp for e in g[2]}.values())
        where = {'x': round(body.centroid.x), 'y': round(body.centroid.y), 'gain_m2': round(gain.area)}
        if zp is not None and zp.intersects(body):
            skipped.append({**where, 'why': 'a mapper has worked within %g m' % a.margin}); continue
        if any(not e[4] for e in old_w):
            skipped.append({**where, 'why': 'water not drawn by the models'}); continue
        geom = unary_union([body] + [e[3] for e in old_w]).intersection(land).buffer(0)
        parts = [smoothed(p) for p in getattr(geom, 'geoms', [geom]) if p.geom_type == 'Polygon' and p.area >= 50]
        if not parts: continue
        final = unary_union(parts)
        for e in old_w:
            (del_way if e[0] == 'way' else del_rel).add(e[1]); count['water replaced'] += 1; done.add((e[0], e[1]))
        # what the models drew on the water
        extra = [elems[k] for k in tree.query(final) if elems[k][2] != 'water' and elems[k][4] and elems[k][3].intersects(final)]
        for kind, i, k, g, _ in extra:
            if (kind, i) in done: continue
            share = g.intersection(final).area / max(g.area, 1e-6)
            if (k in ('building', 'square') and share >= 0.5) or (k == 'cover' and share >= 0.98):
                (del_way if kind == 'way' else del_rel).add(i); count[f'{k} deleted'] += 1; done.add((kind, i))
            elif k == 'cover' and g.intersection(final).area > 50:
                rest = g.difference(final).buffer(0)
                (del_way if kind == 'way' else del_rel).add(i); count['cover cut back'] += 1; done.add((kind, i))
                t = {**(old.way if kind == 'way' else old.rel)[i][2]}; t.pop('type', None)
                for p in getattr(rest, 'geoms', [rest]):
                    if p.geom_type == 'Polygon' and p.area >= 20: write_area(w, p.simplify(0.25), {**t, **REVIEW})
        for p in parts:
            write_area(w, p, {'natural': 'water', **REVIEW}); count['water areas'] += 1
        report.append({'x': round(final.centroid.x), 'y': round(final.centroid.y), 'area_m2': round(final.area),
                       'gain_m2': round(gain.area), 'bounds': [round(v) for v in final.bounds]})

    # the member ways of deleted relations go with them, unless tagged or used elsewhere
    for r in del_rel:
        for kind, ref, _ in old.members[r]:
            if kind != 'way' or ref not in old.way: continue
            t = old.way[ref][2]
            if (not t or set(t) <= {'source', 'ogm:review'}) and member_of[('way', ref)] <= del_rel: del_way.add(ref)
    # ways still in a relation that stays cannot go: they keep their place
    del_way = {x for x in del_way if member_of[('way', x)] <= del_rel}
    used = Counter()
    for x in old.way:
        if x not in del_way:
            for n in set(old.nodes[x]): used[n] += 1
    del_node = {n for x in del_way for n in old.nodes[x] if not used[n] and not old.node[n][4]}

    with gzip.open(a.out, 'wt', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/water_update.py">\n<delete>\n')
        for r in sorted(del_rel): f.write(f'<relation id="{r}" version="{old.rel[r][0]}"/>\n')
        for x in sorted(del_way): f.write(f'<way id="{x}" version="{old.way[x][0]}"/>\n')
        f.write('</delete>\n<delete if-unused="true">\n')
        for n in sorted(del_node): f.write(f'<node id="{n}" version="{old.node[n][2]}"/>\n')
        f.write('</delete>\n<create>\n')
        for kind in ('node', 'way', 'relation'):
            for line in w.creates[kind]: f.write(line + '\n')
        f.write('</create>\n</osmChange>\n')
    report.sort(key=lambda r: -r['gain_m2'])
    print(f'{len(report)} bodies of water changed, {sum(r["gain_m2"] for r in report) / 1e6:.3f} km² of water added; '
          f'{len(skipped)} left alone where mappers work', dict(count))
    print(f'{a.out}: delete {len(del_rel)} relations, {len(del_way)} ways, {len(del_node)} nodes; create '
          f'{len(w.creates["node"])} nodes, {len(w.creates["way"])} ways, {len(w.creates["relation"])} relations')
    if a.report: json.dump({'changed': report, 'left_alone': skipped}, open(a.report, 'w'), indent=1)


def write_area(w, p, tags):
    outer = ring_ways(w, p.exterior.coords)
    if not p.interiors and len(outer) == 1:
        w.way(outer[0], tags); return
    mem = [(w.way(ids, {}), 'outer') for ids in outer]
    for h in p.interiors:
        mem += [(w.way(ids, {}), 'inner') for ids in ring_ways(w, h.coords)]
    w.relation(mem, {'type': 'multipolygon', **tags})


if __name__ == '__main__':
    main()
