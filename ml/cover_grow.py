#!/usr/bin/env python3
"""Grows model land cover over the bare strips it leaves along roads and
around buildings.

    python3 ml/cover_grow.py DB MAP_DIR OUT.osc.gz [--cls areas3] [--margin 50] [--reach 20] [--road-reach 6] [--report OUT.json]

DB, MAP_DIR and --cls as for ml/water_update.py.

The surface model sees grass or forest right up to the road and up to the
walls of a house; the land cover the models drew often stops a few metres
short and leaves a white strip. Each piece of land cover grows into the bare
land next to it (land no water, square or land cover covers), up to --reach
m, wherever the surface model sees grass, natural cover, sand, a building
or road: land cover goes under buildings and up to the middle of the road,
as usual in OSM. Growth stops at the centre line of roads and railways, so
the areas on both sides meet under the road. Road surface the model sees
counts only within --road-reach m of a road or railway line and of the
area's old edge: the wide shoulders and medians of a motorway stay bare. It stops at ground and paved areas
the model sees, which stay bare. Where two areas compete for a strip, each
takes the part nearer to it.

Only land cover the models drew and nobody has edited yet grows, and never
within --margin m of a mapper's work; the outline it has there stays. A grown way or relation keeps its id:
a way gets its new outline, a relation new outer rings. Its holes that match
a closed way of another surface (a lake) keep that way as their ring. The
result is an osmChange for osm/admin.py apply.
"""
import argparse, gzip, json, os, sys
from collections import Counter, defaultdict

import cv2
import numpy as np
import shapely
import shapely.prepared
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from map_import import Old, Writer, ring_ways, land_xy, zones  # noqa: E402
from water_update import geometry, kind_of, CORE0, CORE1, PX  # noqa: E402

GREEN = (2, 3, 4, 6)                 # park, natural, sand, building; road and rail (7, 8) too, up to --road-reach
LINES = ('highway', 'railway')


def polys(g):
    return [p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon' and not p.is_empty]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('map'); ap.add_argument('out')
    ap.add_argument('--cls', default='areas3')
    ap.add_argument('--margin', type=float, default=50)
    ap.add_argument('--reach', type=float, default=20)
    ap.add_argument('--road-reach', type=float, default=6)
    ap.add_argument('--report')
    a = ap.parse_args()

    old = Old(a.db)
    zone = zones(old, a.margin); zp = shapely.prepared.prep(zone) if not zone.is_empty else None
    in_zone = lambda g: zp is not None and zp.intersects(g)
    land = land_xy(a.db)
    member_of = defaultdict(set)
    for r, mem in old.members.items():
        for kind, ref, _ in mem: member_of[(kind, ref)].add(r)

    def model_owned(kind, i):
        v, c, t = (old.way if kind == 'way' else old.rel)[i]
        if 'ogm:review' not in t or c in old.user_cs: return False
        if kind == 'relation':
            return all(m[0] != 'way' or (m[1] in old.way and old.way[m[1]][1] not in old.user_cs) for m in old.members[i])
        return True
    E = []                                     # kind, id, what, geometry, grows, tags
    for kind, table in (('way', old.way), ('relation', old.rel)):
        for i, (v, c, t) in table.items():
            k = kind_of(t)
            if k is None: continue
            g = geometry(old, kind, i)
            if g is None or g.is_empty: continue
            grows = k == 'cover' and model_owned(kind, i) and not (kind == 'way' and member_of[('way', i)])
            E.append((kind, i, k, g, grows, t))
    tree = shapely.STRtree([e[3] for e in E])
    lines = [shapely.LineString(old.xy(x)) for x, (v, c, t) in old.way.items()
             if any(k in t for k in LINES) and t.get('area') != 'yes' and len(old.nodes[x]) >= 2]
    ltree = shapely.STRtree(lines)
    print(f'{len(E)} surfaces, {sum(e[4] for e in E)} land covers may grow, {len(lines)} road and rail lines', flush=True)

    def px(w, coords):
        return np.array([[(x - w['X0']) * PX, (w['Y1'] - y) * PX] for x, y in coords], np.int32)

    def fill(m, g, w, val):
        for p in polys(g):
            cv2.fillPoly(m, [px(w, p.exterior.coords)], val)
            for h in p.interiors: cv2.fillPoly(m, [px(w, h.coords)], 0 if m.dtype == np.uint8 else 0.0)

    gains = defaultdict(list)
    k3 = np.ones((3, 3), np.uint8)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    steps = int(a.reach * PX)
    road_px = a.road_reach * PX
    wins = json.load(open(f'{a.map}/win/windows.json'))
    for n, w in enumerate(wins):
        f = f'{a.map}/{a.cls}/{w["name"]}_cls.png'
        if not os.path.exists(f): continue
        full = box(w['X0'], w['Y1'] - 2048 / PX, w['X0'] + 2048 / PX, w['Y1'])
        near = sorted((j for j in tree.query(full) if E[j][2] in ('cover', 'water', 'square')), key=lambda j: E[j][2] != 'cover')
        if not any(E[j][4] for j in near): continue
        cl = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        lab = np.zeros((2048, 2048), np.float32)          # j + 1 of the surface a pixel belongs to
        for j in near: fill(lab, E[j][3], w, float(j + 1))
        ok = np.zeros((2048, 2048), np.uint8)
        fill(ok, land.intersection(full), w, 1)
        # specks of cover the model sees on a road or a square do not count
        green = cv2.morphologyEx(np.isin(cl, GREEN).astype(np.uint8), cv2.MORPH_OPEN, k5)
        ok &= green | np.isin(cl, (7, 8)).astype(np.uint8)
        bm = np.zeros((2048, 2048), np.uint8)
        for j in tree.query(full):
            if E[j][2] == 'building': fill(bm, E[j][3], w, 1)
        building = bm.astype(bool)
        ok |= bm
        ln = np.zeros((2048, 2048), np.uint8)
        for j in ltree.query(full):
            cv2.polylines(ln, [px(w, lines[j].coords)], False, 1, 3)
        # road surface only next to a drawn road: the strip up to its middle
        far = cv2.distanceTransform(1 - ln, cv2.DIST_L2, 5) > road_px
        road = np.isin(cl, (7, 8)) & ~building
        ok[road & far] = 0
        ok[ln > 0] = 0
        ok[lab > 0] = 0
        free = ok.astype(bool)
        for step in range(steps):
            if step == int(road_px): free &= ~road          # across a road, not along it
            d = cv2.dilate(lab, k3)
            new = free & (d > 0)
            if not new.any(): break
            lab[new] = d[new]; free &= ~new
        got = ok.astype(bool) & (lab > 0)
        core = np.zeros_like(got); core[CORE0:CORE1, CORE0:CORE1] = True
        got &= core
        for j in np.unique(lab[got]).astype(int) - 1:
            if not E[j][4] or E[j][2] != 'cover': continue
            m = (got & (lab == j + 1)).astype(np.uint8)
            cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hier is None: continue
            hier = hier[0]
            P = lambda c_: [(w['X0'] + (x + 0.5) / PX, w['Y1'] - (y + 0.5) / PX) for x, y in c_[:, 0]]
            for i, c_ in enumerate(cs):
                if hier[i][3] != -1 or len(c_) < 3: continue
                holes, k = [], hier[i][2]
                while k != -1:
                    if len(cs[k]) >= 3: holes.append(P(cs[k]))
                    k = hier[k][0]
                p = Polygon(P(c_), holes).buffer(0.25, join_style='mitre')   # pixel centres to pixel edges
                if not p.is_empty: gains[j].append(p)
        if n % 50 == 0: print(f'window {n}/{len(wins)}: {len(gains)} land covers grow', flush=True)

    w = Writer()
    count = Counter()
    report = []
    modify_way, modify_rel, del_way, del_rel = {}, {}, set(), set()

    def shared_or_new(P, near):
        for e in near:
            if e[0] == 'way' and abs(e[3].area - P.area) <= 0.03 * P.area and e[3].symmetric_difference(P).area <= 0.05 * P.area:
                count['rings shared'] += 1
                return [e[1]]
        return [w.way(ids, {}) for ids in ring_ways(w, P.simplify(0.25).exterior.coords)]

    for j, ps in gains.items():
        kind, i, _, g, _, t = E[j]
        others = [E[x] for x in tree.query(g.buffer(a.reach + 1)) if x != j]
        block = unary_union([e[3] for e in others if e[2] != 'building'])
        gain = unary_union(ps)
        gain = unary_union([gain, g.buffer(0.3).intersection(gain.buffer(0.6))]).simplify(0.45).difference(g)   # no sliver to the old edge
        if not block.is_empty: gain = gain.difference(block)
        if zp is not None: gain = gain.difference(zone)
        gain = unary_union([p for p in polys(gain.buffer(-0.3).buffer(0.3)) if p.area >= 4 and p.buffer(0.5).intersects(g)])
        if gain.is_empty or gain.area < 10: continue
        new = unary_union([g, gain]).buffer(0.05, join_style='mitre').buffer(-0.05, join_style='mitre')
        # holes the growth leaves under 20 m² close
        new = unary_union([Polygon(p.exterior, [h for h in p.interiors if Polygon(h).area >= 20]) for p in polys(new)])
        ws = [p for p in polys(new) if p.area >= 1]
        count['land covers grown'] += 1
        count['m2 added'] += gain.area
        report.append({'kind': kind, 'id': i, 'x': round(gain.centroid.x), 'y': round(gain.centroid.y), 'area_m2': round(gain.area)})
        if kind == 'way' and len(ws) == 1 and not ws[0].interiors:
            nodes = ring_ways(w, ws[0].simplify(0.05).exterior.coords)
            if len(nodes) == 1:
                modify_way[i] = (nodes[0], t); continue
        outer, inner = [], []
        for p in ws:
            outer += [w.way(pc, {}) for pc in ring_ways(w, p.simplify(0.05).exterior.coords)]
            for h in p.interiors:
                inner += shared_or_new(Polygon(h), others)
        mem = [('way', x, 'outer') for x in outer] + [('way', x, 'inner') for x in inner]
        if kind == 'way':
            del_way.add(i)
            w.relation([(x, role) for _, x, role in mem], {'type': 'multipolygon', **t})
            count['ways that became relations'] += 1
        else:
            modify_rel[i] = (mem, t)
            for mk, ref, _ in old.members[i]:
                if mk != 'way' or ref not in old.way: continue
                xt = old.way[ref][2]
                if (not xt or set(xt) <= {'source', 'ogm:review'}) and member_of[('way', ref)] == {i}: del_way.add(ref)

    reused = {ref for mem, _ in modify_rel.values() for _, ref, _ in mem if ref > 0}
    reused |= {int(x) for line in w.creates['relation'] for x in __import__('re').findall(r'ref="(\d+)"', line)}
    del_way -= reused
    used = Counter()
    for x in old.way:
        if x in del_way: continue
        for nd in set(old.nodes[x]): used[nd] += 1
    gone = set(del_way) | set(modify_way)
    del_node = {nd for x in gone for nd in old.nodes[x] if not used[nd] and not old.node[nd][4]}

    with gzip.open(a.out, 'wt', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/cover_grow.py">\n<create>\n')
        for kind in ('node', 'way', 'relation'):
            for line in w.creates[kind]: f.write(line + '\n')
        f.write('</create>\n<modify>\n')
        for i, (nds, t) in sorted(modify_way.items()):
            f.write(f'<way id="{i}" version="{old.way[i][0]}">' + ''.join(f'<nd ref="{x}"/>' for x in nds) + Writer.tags(t) + '</way>\n')
        for r, (mem, t) in sorted(modify_rel.items()):
            f.write(f'<relation id="{r}" version="{old.rel[r][0]}">' + ''.join(
                f'<member type="{mk}" ref="{ref}" role="{role}"/>' for mk, ref, role in mem) + Writer.tags(t) + '</relation>\n')
        f.write('</modify>\n<delete>\n')
        for r in sorted(del_rel): f.write(f'<relation id="{r}" version="{old.rel[r][0]}"/>\n')
        for x in sorted(del_way): f.write(f'<way id="{x}" version="{old.way[x][0]}"/>\n')
        f.write('</delete>\n<delete if-unused="true">\n')
        for nd in sorted(del_node): f.write(f'<node id="{nd}" version="{old.node[nd][2]}"/>\n')
        f.write('</delete>\n</osmChange>\n')
    count['m2 added'] = round(count['m2 added'])
    print(dict(count))
    print(f'{a.out}: create {len(w.creates["node"])} nodes, {len(w.creates["way"])} ways, {len(w.creates["relation"])} relations; '
          f'modify {len(modify_way)} ways, {len(modify_rel)} relations; delete {len(del_way)} ways, {len(del_node)} nodes')
    if a.report: json.dump(report, open(a.report, 'w'), indent=1)


if __name__ == '__main__':
    main()
