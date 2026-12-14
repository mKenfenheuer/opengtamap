#!/usr/bin/env python3
"""Removes overlaps between land cover areas the models drew in different
runs: a beach under a wetland, two scrub areas on top of each other.

    python3 ml/overlap_fix.py DB MAP_DIR OUT.osc.gz [--cls areas3] [--margin 50] [--report OUT.json]

DB, MAP_DIR and --cls as for ml/water_update.py.

For every pair of overlapping areas (land cover or water) of 20 m² or more,
each piece of the overlap goes to one of the two: to the one whose kind the
surface model sees on most of the piece (water; sand for beach and sand;
grass for grass, meadow and grassland; natural cover for scrub, wood and
wetland), to water if neither, and to the larger area if both. The other
area is cut back. A way that is a ring of another area (an island in the
water, a lake in the land) keeps its shape: the other one gives way.
Holes of a cut area that match a closed way of another surface keep that
way as their ring.

Only areas the models drew and nobody has edited yet are cut, and nothing
within --margin m of a mapper's work. The result is an osmChange for
osm/admin.py apply.
"""
import argparse, gzip, json, os, sys
from collections import Counter, defaultdict

import numpy as np
import shapely
import shapely.prepared
from shapely.geometry import Polygon
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from map_import import Old, Writer, ring_ways, zones  # noqa: E402
from water_update import geometry, kind_of, ClassAt  # noqa: E402

FAMILY = {('natural', 'water'): 1, ('natural', 'beach'): 4, ('natural', 'sand'): 4,
          ('landuse', 'grass'): 2, ('landuse', 'meadow'): 2, ('natural', 'grassland'): 2,
          ('natural', 'scrub'): 3, ('natural', 'wood'): 3, ('natural', 'wetland'): 3}


def family(t):
    return next((c for (k, v), c in FAMILY.items() if t.get(k) == v), None)


def polys(g):
    return [p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon' and not p.is_empty]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('map'); ap.add_argument('out')
    ap.add_argument('--cls', default='areas3')
    ap.add_argument('--margin', type=float, default=50)
    ap.add_argument('--report')
    a = ap.parse_args()

    old = Old(a.db)
    zone = zones(old, a.margin); zp = shapely.prepared.prep(zone) if not zone.is_empty else None
    member_of = defaultdict(set)
    for r, mem in old.members.items():
        for kind, ref, _ in mem: member_of[(kind, ref)].add(r)

    def model_owned(kind, i):
        v, c, t = (old.way if kind == 'way' else old.rel)[i]
        if 'ogm:review' not in t or c in old.user_cs: return False
        if kind == 'relation':
            return all(m[0] != 'way' or (m[1] in old.way and old.way[m[1]][1] not in old.user_cs) for m in old.members[i])
        return True
    E = []                                     # kind, id, family, geometry, may be cut, tags
    for kind, table in (('way', old.way), ('relation', old.rel)):
        for i, (v, c, t) in table.items():
            if kind_of(t) not in ('cover', 'water'): continue
            f = family(t)
            if f is None: continue
            g = geometry(old, kind, i)
            if g is None or g.is_empty: continue
            cuttable = model_owned(kind, i) and not (kind == 'way' and member_of[('way', i)])
            E.append((kind, i, f, g, cuttable, t))
    tree = shapely.STRtree([e[3] for e in E])
    sample = ClassAt(a.map, a.cls)
    print(f'{len(E)} areas', flush=True)

    lose = defaultdict(list)                   # index -> pieces it gives away
    count, report = Counter(), []
    A_, B_ = tree.query([e[3] for e in E], predicate='intersects')
    for i, j in zip(A_, B_):
        if i >= j: continue
        P, Q = E[i], E[j]
        if not (P[4] or Q[4]): continue
        ov = P[3].intersection(Q[3])
        for piece in polys(ov):
            if piece.area < 20: continue
            if zp is not None and zp.intersects(piece): count['left alone near mappers'] += 1; continue
            # what the model sees on the piece, every 2 m
            x0, y0, x1, y1 = piece.bounds
            xs, ys = np.meshgrid(np.arange(x0 + 1, x1, 2.0), np.arange(y0 + 1, y1, 2.0))
            pts = shapely.points(xs.ravel(), ys.ravel())
            inside = shapely.contains(piece, pts)
            seen = Counter(sample(p.x, p.y) for p in pts[inside])
            sp, sq = seen.get(P[2], 0), seen.get(Q[2], 0)
            if P[2] == Q[2] or sp == sq:
                if P[2] == 1 and Q[2] != 1: win = i
                elif Q[2] == 1 and P[2] != 1: win = j
                else: win = i if P[3].area >= Q[3].area else j
            else:
                win = i if sp > sq else j
            loser = j if win == i else i
            if not E[loser][4]:
                if not E[win][4]: continue
                win, loser = loser, win        # the one that may not be cut keeps the piece
            lose[loser].append(piece)
            count['overlaps resolved'] += 1
            report.append({'x': round(piece.centroid.x), 'y': round(piece.centroid.y), 'area_m2': round(piece.area),
                           'kept': f'{E[win][0]} {E[win][1]}', 'cut': f'{E[loser][0]} {E[loser][1]}'})

    w = Writer()
    del_way, del_rel = set(), set()
    reused = set()

    def ring_for(P, near):
        for e in near:
            if e[0] == 'way' and abs(e[3].area - P.area) <= 0.03 * P.area and e[3].symmetric_difference(P).area <= 0.05 * P.area:
                reused.add(e[1]); count['ring shared with a surface'] += 1
                return [e[1]]
        return [w.way(ids, {}) for ids in ring_ways(w, P.simplify(0.25).exterior.coords)]

    for k, pieces in lose.items():
        kind, i, f, g, _, t = E[k]
        t = {kk: vv for kk, vv in t.items() if kk != 'type'}
        rest = g.difference(unary_union(pieces).buffer(0.01)).buffer(-0.3).buffer(0.3)
        (del_way if kind == 'way' else del_rel).add(i)
        count['areas cut back' if not rest.is_empty and rest.area >= 20 else 'areas gone'] += 1
        near = [E[j] for j in tree.query(g) if j != k]
        for P in polys(rest):
            if P.area < 20: continue
            inner = []
            for h in P.interiors:
                H = Polygon(h)
                if H.area >= 20: inner += ring_for(H, near)
            outer = ring_ways(w, P.simplify(0.25).exterior.coords)
            if not inner and len(outer) == 1: w.way(outer[0], t)
            else: w.relation([(w.way(pc, {}), 'outer') for pc in outer] + [(x, 'inner') for x in inner], {'type': 'multipolygon', **t})

    for r in del_rel:
        for mk, ref, _ in old.members[r]:
            if mk != 'way' or ref not in old.way: continue
            xt = old.way[ref][2]
            if (not xt or set(xt) <= {'source', 'ogm:review'}) and member_of[('way', ref)] <= del_rel: del_way.add(ref)
    del_way = {x for x in del_way if member_of[('way', x)] <= del_rel and x not in reused}
    used = Counter()
    for x in old.way:
        if x not in del_way:
            for n in set(old.nodes[x]): used[n] += 1
    del_node = {n for x in del_way for n in old.nodes[x] if not used[n] and not old.node[n][4]}

    with gzip.open(a.out, 'wt', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/overlap_fix.py">\n<create>\n')
        for kind in ('node', 'way', 'relation'):
            for line in w.creates[kind]: f.write(line + '\n')
        f.write('</create>\n<delete>\n')
        for r in sorted(del_rel): f.write(f'<relation id="{r}" version="{old.rel[r][0]}"/>\n')
        for x in sorted(del_way): f.write(f'<way id="{x}" version="{old.way[x][0]}"/>\n')
        f.write('</delete>\n<delete if-unused="true">\n')
        for n in sorted(del_node): f.write(f'<node id="{n}" version="{old.node[n][2]}"/>\n')
        f.write('</delete>\n</osmChange>\n')
    print(dict(count))
    print(f'{a.out}: create {len(w.creates["node"])} nodes, {len(w.creates["way"])} ways, {len(w.creates["relation"])} relations; '
          f'delete {len(del_rel)} relations, {len(del_way)} ways, {len(del_node)} nodes')
    if a.report: json.dump(report, open(a.report, 'w'), indent=1)


if __name__ == '__main__':
    main()
