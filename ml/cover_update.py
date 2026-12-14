#!/usr/bin/env python3
"""Fills land the map leaves bare where the surface model sees land cover,
and closes the holes model land cover has around buildings.

    python3 ml/cover_update.py DB MAP_DIR OUT.osc.gz [--cls areas3] [--margin 50] [--min-area 200] [--halo 3] [--report OUT.json]

DB, MAP_DIR and --cls as for ml/water_update.py.

1. Buildings: land cover goes under buildings, as usual in OSM. A hole in
   model land cover that holds buildings closes: what lies within --halo m
   of them becomes cover. What stays bare further off (a yard, a drive, at
   least 20 m² after opening by 1.5 m) and other surfaces in the hole (a
   pool, a square, other land cover) remain holes; a hole that matches a
   closed way of such a surface uses that way as its ring. The relation
   keeps its id; only its inner members change.
2. Bare land: land inside the coastline that no surface covers (water,
   building, square, land cover). Where the surface model sees sand, grass
   or natural cover on it (pieces of --min-area m² or more, opened by 1 m),
   it becomes natural=beach, landuse=grass or natural=scrub. A piece that
   touches model land cover of the same family (beach and sand; grass,
   meadow and grassland; scrub, wood and wetland) joins the one it shares
   the longest edge with: that cover is drawn again with the piece added,
   keeping its tags. Its holes that match a closed way of another surface
   (a lake, an island) keep that way as their ring.

Only what the models drew and nobody has edited yet is changed, and nothing
within --margin m of a mapper's work (as ml/map_import.py counts it). New
areas carry source=OpenGTAMap model and ogm:review=model.

The result is an osmChange for osm/admin.py apply.
"""
import argparse, gzip, json, os, sys
from collections import Counter, defaultdict

import cv2
import numpy as np
import shapely
import shapely.prepared
from shapely.geometry import Polygon
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from map_import import Old, Writer, ring_ways, land_xy, zones, M, REVIEW  # noqa: E402
from water_update import geometry, kind_of, smoothed, CORE0, CORE1, PX  # noqa: E402

FAMILY = {4: {('natural', 'beach'), ('natural', 'sand')},
          2: {('landuse', 'grass'), ('landuse', 'meadow'), ('natural', 'grassland')},
          3: {('natural', 'scrub'), ('natural', 'wood'), ('natural', 'wetland')}}
DEFAULT = {4: {'natural': 'beach'}, 2: {'landuse': 'grass'}, 3: {'natural': 'scrub'}}
NAME = {4: 'beach', 2: 'grass', 3: 'scrub'}


def traced(map_dir, cls_dir, cid):
    """The surface model's class cid over all window cores, as polygons."""
    polys = []
    for w in json.load(open(f'{map_dir}/win/windows.json')):
        f = f'{map_dir}/{cls_dir}/{w["name"]}_cls.png'
        if not os.path.exists(f): continue
        c = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        m = np.zeros((2048, 2048), np.uint8)
        m[CORE0:CORE1, CORE0:CORE1] = (c[CORE0:CORE1, CORE0:CORE1] == cid)
        cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None: continue
        hier = hier[0]
        P = lambda c_: [(w['X0'] + (x + 0.5) / PX, w['Y1'] - (y + 0.5) / PX) for x, y in c_[:, 0]]
        for i, c_ in enumerate(cs):
            if hier[i][3] != -1 or cv2.contourArea(c_) < 50 or len(c_) < 3: continue
            holes, j = [], hier[i][2]
            while j != -1:
                if cv2.contourArea(cs[j]) >= 50 and len(cs[j]) >= 3: holes.append(P(cs[j]))
                j = hier[j][0]
            p = Polygon(P(c_), holes).buffer(0)
            if not p.is_empty: polys.append(p)
    return unary_union(polys)


def inner_rings(old, r):
    """The relation's inner rings: (polygon, ids of the member ways that make it)."""
    segs = [(ref, list(old.nodes[ref])) for kind, ref, role in old.members[r]
            if kind == 'way' and role == 'inner' and ref in old.way and len(old.nodes[ref]) >= 2]
    out = []
    while segs:
        ids, ring = [segs[0][0]], segs.pop(0)[1]
        grew = True
        while ring[0] != ring[-1] and grew:
            grew = False
            for k, (ref, s) in enumerate(segs):
                if s[0] == ring[-1]: ring += s[1:]
                elif s[-1] == ring[-1]: ring += s[::-1][1:]
                elif s[-1] == ring[0]: ring = s + ring[1:]
                elif s[0] == ring[0]: ring = s[::-1] + ring[1:]
                else: continue
                ids.append(ref); segs.pop(k); grew = True; break
        if ring[0] == ring[-1] and len(ring) >= 4:
            out.append((Polygon([old.node[n][:2] for n in ring]).buffer(0), ids))
    return out


def polys(g):
    return [p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon' and not p.is_empty]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('map'); ap.add_argument('out')
    ap.add_argument('--cls', default='areas3')
    ap.add_argument('--margin', type=float, default=50)
    ap.add_argument('--min-area', type=float, default=200)
    ap.add_argument('--halo', type=float, default=3)
    ap.add_argument('--report')
    a = ap.parse_args()

    old = Old(a.db)
    mapper_cs = old.user_cs
    zone = zones(old, a.margin); zp = shapely.prepared.prep(zone) if not zone.is_empty else None
    in_zone = lambda g: zp is not None and zp.intersects(g)
    land = land_xy(a.db)
    member_of = defaultdict(set)
    for r, mem in old.members.items():
        for kind, ref, _ in mem: member_of[(kind, ref)].add(r)

    def model_owned(kind, i):
        v, c, t = (old.way if kind == 'way' else old.rel)[i]
        if 'ogm:review' not in t or c in mapper_cs: return False
        if kind == 'relation':
            return all(m[0] != 'way' or (m[1] in old.way and old.way[m[1]][1] not in mapper_cs) for m in old.members[i])
        return True
    elems = []                                 # (kind, id, what, geometry, model-owned, tags)
    for kind, table in (('way', old.way), ('relation', old.rel)):
        for i, (v, c, t) in table.items():
            k = kind_of(t)
            if k is None: continue
            g = geometry(old, kind, i)
            if g is None or g.is_empty: continue
            elems.append((kind, i, k, g, model_owned(kind, i), t))
    tree = shapely.STRtree([e[3] for e in elems])
    closed_ways = {e[1]: e[3] for e in elems if e[0] == 'way'}
    print(f'{len(elems)} surfaces in the map ({Counter(e[2] for e in elems)})', flush=True)

    w = Writer()
    count = Counter()
    report = []
    modify, del_way, del_rel = {}, set(), set()

    def shared_or_new(P, near):
        """Ways for a ring: a closed way of a surface with the same outline, else new untagged ways."""
        for e in near:
            if e[0] == 'way' and abs(e[3].area - P.area) <= 0.03 * P.area and e[3].symmetric_difference(P).area <= 0.05 * P.area:
                count['ring shared with a surface'] += 1
                return [e[1]], True
        return [w.way(ids, {}) for ids in ring_ways(w, P.simplify(0.25).exterior.coords)], False

    # 1. holes around buildings
    filled = []
    for kind, r, k, g, owned, t in elems:
        if kind != 'relation' or k != 'cover' or not owned: continue
        rings = inner_rings(old, r)
        if not rings: continue
        drop, add = set(), []
        for H, ids in rings:
            if H.is_empty or in_zone(H): continue
            near = [elems[j] for j in tree.query(H) if (elems[j][0], elems[j][1]) != (kind, r) and elems[j][3].intersects(H)
                    and elems[j][3].intersection(H).area > 1]
            bl = [e[3] for e in near if e[2] == 'building']
            if not bl: continue
            others = [e for e in near if e[2] != 'building']
            stay = H.difference(unary_union([b.buffer(a.halo) for b in bl]))
            if others: stay = stay.difference(unary_union([e[3] for e in others]))
            stay = [p for p in polys(stay.buffer(-1.5).buffer(1.5)) if p.area >= 20]
            keep = unary_union(stay + [e[3].intersection(H) for e in others]).buffer(0)
            keep = keep.intersection(H) if not keep.is_empty else keep
            gain = H.difference(keep) if not keep.is_empty else H
            if gain.area < 5: continue
            drop.update(ids)
            for P in polys(keep):
                P = Polygon(P.exterior)
                if P.area < 20: continue
                ring, _ = shared_or_new(P, others)
                add += ring
            filled.append(gain)
            count['holes around buildings closed' if keep.is_empty else 'holes around buildings shrunk'] += 1
        if not drop: continue
        mem = [(mk, ref, role) for mk, ref, role in old.members[r] if not (mk == 'way' and ref in drop)]
        mem += [('way', x, 'inner') for x in add]
        modify[r] = (mem, t)
        for x in drop:
            xt = old.way[x][2]
            if (not xt or set(xt) <= {'source', 'ogm:review'}) and member_of[('way', x)] == {r}: del_way.add(x)
    print(f'holes: {dict(count)}; {len(modify)} relations change', flush=True)

    # 2. bare land the model sees as land cover
    covered = unary_union([e[3] for e in elems] + filled)
    bare = land.difference(covered).buffer(0)
    print(f'bare land: {bare.area / 1e6:.3f} km²', flush=True)
    taken = defaultdict(list)                  # (kind, id) of the cover a piece joins -> pieces
    new = []
    for cid in (4, 2, 3):
        x = bare.intersection(traced(a.map, a.cls, cid)).buffer(-1).buffer(1)
        for p in polys(x):
            if p.area < a.min_area: continue
            if in_zone(p): count[f'{NAME[cid]} left alone near mappers'] += 1; continue
            q = smoothed(p).intersection(bare).buffer(0)
            q = max(polys(q), key=lambda z: z.area, default=None)
            if q is None or q.area < a.min_area: continue
            best, edge = None, 5.0
            for j in tree.query(q.buffer(0.5)):
                e = elems[j]
                if e[2] != 'cover' or not e[4] or (e[0] == 'relation' and e[1] in modify) or in_zone(e[3]): continue
                if not any(e[5].get(kk) == vv for kk, vv in FAMILY[cid]): continue
                l = q.exterior.intersection(e[3].buffer(0.5)).length
                if l > edge: best, edge = e, l
            if best is not None: taken[(best[0], best[1])].append(q)
            else: new.append((q, DEFAULT[cid]))
            count[f'{NAME[cid]} added'] += 1
            bare = bare.difference(q)
            report.append({'class': NAME[cid], 'x': round(q.centroid.x), 'y': round(q.centroid.y), 'area_m2': round(q.area),
                           'joins': f'{best[0]} {best[1]}' if best is not None else None})
    def write_area(P, tags, near):
        inner = []
        for h in P.interiors:
            Hh = Polygon(h)
            if Hh.area >= 20: inner += shared_or_new(Hh, near)[0]
        pieces = ring_ways(w, P.simplify(0.25).exterior.coords)
        if not inner and len(pieces) == 1:
            w.way(pieces[0], tags); return
        w.relation([(w.way(pc, {}), 'outer') for pc in pieces] + [(x, 'inner') for x in inner], {'type': 'multipolygon', **tags})

    for q, tags in new:
        write_area(q, {**tags, **REVIEW}, [elems[j] for j in tree.query(q)])
    for (kind, i), qs in taken.items():
        e = next(x for x in elems if x[0] == kind and x[1] == i)
        t = {kk: vv for kk, vv in e[5].items() if kk != 'type'}
        g = unary_union([e[3]] + qs).buffer(0.05).buffer(-0.05)
        (del_way if kind == 'way' else del_rel).add(i)
        near = [elems[j] for j in tree.query(g) if (elems[j][0], elems[j][1]) != (kind, i)]
        for P in polys(g):
            write_area(P, t, near)
        count['covers grown'] += 1

    # member ways of deleted relations go with them, unless tagged or used elsewhere
    for r in del_rel:
        for mk, ref, _ in old.members[r]:
            if mk != 'way' or ref not in old.way: continue
            xt = old.way[ref][2]
            if (not xt or set(xt) <= {'source', 'ogm:review'}) and member_of[('way', ref)] <= del_rel: del_way.add(ref)
    reused = {ref for mem, _ in modify.values() for mk, ref, _ in mem if mk == 'way' and ref > 0}
    reused |= {int(x) for line in w.creates['relation'] for x in __import__('re').findall(r'ref="(\d+)"', line)}
    del_way = {x for x in del_way if member_of[('way', x)] <= (del_rel | set(modify)) and x not in reused}
    used = Counter()
    for x in old.way:
        if x not in del_way:
            for n in set(old.nodes[x]): used[n] += 1
    del_node = {n for x in del_way for n in old.nodes[x] if not used[n] and not old.node[n][4]}

    with gzip.open(a.out, 'wt', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/cover_update.py">\n<create>\n')
        for kind in ('node', 'way', 'relation'):
            for line in w.creates[kind]: f.write(line + '\n')
        f.write('</create>\n<modify>\n')
        for r, (mem, t) in sorted(modify.items()):
            f.write(f'<relation id="{r}" version="{old.rel[r][0]}">' + ''.join(
                f'<member type="{mk}" ref="{ref}" role="{role}"/>' for mk, ref, role in mem) + Writer.tags(t) + '</relation>\n')
        f.write('</modify>\n<delete>\n')
        for r in sorted(del_rel): f.write(f'<relation id="{r}" version="{old.rel[r][0]}"/>\n')
        for x in sorted(del_way): f.write(f'<way id="{x}" version="{old.way[x][0]}"/>\n')
        f.write('</delete>\n<delete if-unused="true">\n')
        for n in sorted(del_node): f.write(f'<node id="{n}" version="{old.node[n][2]}"/>\n')
        f.write('</delete>\n</osmChange>\n')
    print(dict(count))
    print(f'{a.out}: create {len(w.creates["node"])} nodes, {len(w.creates["way"])} ways, {len(w.creates["relation"])} relations; '
          f'modify {len(modify)} relations; delete {len(del_rel)} relations, {len(del_way)} ways, {len(del_node)} nodes')
    if a.report: json.dump(report, open(a.report, 'w'), indent=1)


if __name__ == '__main__':
    main()
