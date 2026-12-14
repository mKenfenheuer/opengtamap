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
   natural=water area, smoothed like ml/smooth_areas.py does. Islands are
   mapped as by hand on the first ones: each island is one closed way that
   is both its land cover and an inner ring of the water. Its cover is the
   one already on most of the island, else what the surface model saw there
   (scrub, grass or beach); model land cover the island way replaces goes.
   Buildings and squares the models drew mostly on the water go; land cover
   reaching into it is cut back to the shore. A lake that lies inside land
   cover becomes that cover's inner ring: the lake's outline way is shared.
4. A body that touches anything a mapper has saved (within --margin m of
   it, as ml/map_import.py counts it) is left alone and listed instead: a
   mapper has had a look there.

Only what the models drew and nobody has edited yet (ogm:review, no
mapper's changeset) is deleted or changed. New areas carry
source=OpenGTAMap model and ogm:review=model.

The result is an osmChange for osm/admin.py apply.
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
        hits = [elems[k] for k in tree.query(body.buffer(3)) if elems[k][3].intersects(body.buffer(3) if elems[k][2] == 'water' else body)]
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
    # bodies that share a model surface, or lie one inside the other (a pond on an island), are one group too
    filled = [unary_union([Polygon(q.exterior) for g in [c[0]] + [e[3] for e in c[2]] for q in getattr(g, 'geoms', [g])
                           if q.geom_type == 'Polygon']).buffer(1) for c in cands]
    ftree = shapely.STRtree(filled)
    for e in elems:
        if e[2] == 'water' or not e[4]: continue
        ks = [k for k in ftree.query(e[3]) if filled[k].intersects(e[3])]
        for k in ks[1:]: parent[find(k)] = find(ks[0])
    for k, c in enumerate(cands):
        pt = c[0].representative_point()
        for j in ftree.query(pt):
            if j != k and filled[j].contains(pt): parent[find(k)] = find(j)
    groups = defaultdict(list)
    for k in range(len(cands)): groups[find(k)].append(cands[k])
    print(f'{len(cands)} bodies with new water in {len(groups)} groups', flush=True)
    done = set()
    sample = ClassAt(a.map, a.cls)
    water_way_ids = lambda e: {e[1]} if e[0] == 'way' else {ref for kind, ref, _ in old.members[e[1]] if kind == 'way'}
    for grp in groups.values():
        body = unary_union([g[0] for g in grp]); gain = unary_union([g[1] for g in grp])
        old_w = list({(e[0], e[1]): e for g in grp for e in g[2]}.values())
        where = {'x': round(body.centroid.x), 'y': round(body.centroid.y), 'gain_m2': round(gain.area)}
        if zp is not None and zp.intersects(body):
            skipped.append({**where, 'why': 'a mapper has worked within %g m' % a.margin}); continue
        if any(not e[4] for e in old_w):
            skipped.append({**where, 'why': 'water not drawn by the models'}); continue
        # land cover that has one of these water areas as its inner ring (a lake in it) is rebuilt with the new one
        ww = set().union(*[water_way_ids(e) for e in old_w]) if old_w else set()
        linked = {(e[0], e[1]) for e in old_w}
        linked = [e for e in elems if e[0] == 'relation' and e[2] != 'water' and (e[0], e[1]) not in linked
                  and any(kind == 'way' and ref in ww for kind, ref, _ in old.members[e[1]])]
        if any(not e[4] for e in linked):
            skipped.append({**where, 'why': 'its water is a ring of an area a mapper has edited'}); continue
        # strips under 5 m between two waters are noise of the tracing: closing them makes the land beside them islands
        geom = unary_union([body] + [e[3] for e in old_w]).buffer(2.5).buffer(-2.5).intersection(land).buffer(0)
        parts = [smoothed(p) for p in getattr(geom, 'geoms', [geom]) if p.geom_type == 'Polygon' and p.area >= 50]
        # holes too small for an island are water
        parts = [Polygon(p.exterior, [h for h in p.interiors if Polygon(h).area >= 100]) for p in parts]
        if not parts: continue
        final = unary_union(parts)
        # only where nothing is checked: no surface a mapper has checked (or drew) may come under the new water
        fill = unary_union([Polygon(p.exterior) for p in parts])
        if any(not e[4] and e[2] != 'water' and e[3].intersection(fill).area > 1 for e in (elems[k] for k in tree.query(fill))):
            skipped.append({**where, 'why': 'checked surfaces in it'}); continue
        if any(not e[4] and e[2] == 'water' and e[3].intersection(fill).area > 1 for e in (elems[k] for k in tree.query(fill))):
            skipped.append({**where, 'why': 'checked water in it'}); continue
        for e in old_w:
            (del_way if e[0] == 'way' else del_rel).add(e[1]); count['water replaced'] += 1; done.add((e[0], e[1]))

        # islands: one closed land way each, the island's land cover and an inner ring of the water;
        # a pond on an island is in turn an inner ring of the island
        filled = unary_union([Polygon(p.exterior) for p in parts])
        near = [(*elems[k], (old.way if elems[k][0] == 'way' else old.rel)[elems[k][1]][2]) for k in tree.query(filled.buffer(1))
                if elems[k][2] == 'cover']
        water_parts, rel_parts = [], []
        for p in parts:
            pieces = ring_ways(w, p.exterior.coords)
            if not any(Polygon(h).area >= 100 for h in p.interiors) and len(pieces) == 1:
                water_parts.append((p, [w.way(pieces[0], {'natural': 'water', **REVIEW})])); rel_parts.append(False)
            else:
                water_parts.append((p, [w.way(pc, {}) for pc in pieces])); rel_parts.append(True)
            count['water areas'] += 1
        islands = []                           # (island, its cover tags)
        for (p, outer_ids), rel in zip(water_parts, rel_parts):
            inner_ids = []
            for h in p.interiors:
                I = Polygon(h)
                if I.area < 100: continue
                inside = [(q, ids) for q, ids in water_parts if q is not p and I.contains(q.representative_point())]
                ponds = [ids for q, ids in inside if not any(r is not q and Polygon(r.exterior).contains(q.representative_point())
                                                             for r, _ in inside)]
                # a model cover way that already outlines the island becomes the ring
                same = [e for e in near if e[0] == 'way' and e[4] and (e[0], e[1]) not in done and len(old.nodes[e[1]]) >= 4
                        and old.nodes[e[1]][0] == old.nodes[e[1]][-1] and e[3].symmetric_difference(I).area <= 0.1 * I.area
                        and e[3].difference(I.buffer(1)).area <= 0.03 * I.area]
                if same and not ponds:
                    e = same[0]; inner_ids.append(e[1]); REUSED.add(e[1]); done.add(('way', e[1]))
                    islands.append((Polygon(old.xy(e[1])).buffer(0), cover_tags(e[5]))); count['islands kept as drawn'] += 1
                    continue
                tags = island_cover(I, near, sample)
                count['islands ' + '='.join(next(iter(tags.items())))] += 1
                pieces = ring_ways(w, I.exterior.coords)
                if len(pieces) == 1 and not ponds:
                    ids = [w.way(pieces[0], {**tags, **REVIEW})]
                else:
                    ids = [w.way(pc, {}) for pc in pieces]
                    w.relation([(x, 'outer') for x in ids] + [(x, 'inner') for pd in ponds for x in pd],
                               {'type': 'multipolygon', **tags, **REVIEW})
                    if ponds: count['islands with a pond as inner ring'] += 1
                inner_ids += ids; islands.append((I, tags))
            if rel:
                w.relation([(x, 'outer') for x in outer_ids] + [(x, 'inner') for x in inner_ids], {'type': 'multipolygon', 'natural': 'water', **REVIEW})
        taken = unary_union([final] + [I for I, _ in islands])

        # what the models drew on the water and on the islands: the islands have their cover now
        pts = [p.representative_point() for p, _ in water_parts]
        def holes_with_water(g, me=None, taken_over=None):
            """g grown into its holes that hold water of this update (the lake becomes the ring). Model land cover mostly
            in such a hole goes into g (taken_over collects it); buildings and what mappers drew stay out."""
            add = []
            for q in getattr(g, 'geoms', [g]):
                if q.geom_type != 'Polygon': continue
                for h in q.interiors:
                    H = Polygon(h)
                    if not any(H.contains(pt) for pt in pts): continue
                    others = []
                    for j in tree.query(H):
                        e = elems[j]
                        if e[2] == 'water' or (e[0], e[1]) == me or not e[3].intersects(H): continue
                        if e[2] == 'cover' and e[4] and e[3].intersection(H).area >= 0.5 * e[3].area:
                            if taken_over is not None: taken_over.add((e[0], e[1]))
                            continue
                        others.append(e[3])
                    add.append(H.difference(unary_union(others)) if others else H)
            return unary_union([g] + add).buffer(0) if add else g
        extra = []
        for k in tree.query(filled.buffer(1)):
            e = elems[k]
            if e[2] == 'water' or not e[4]: continue
            if e[3].intersects(filled.buffer(1)): extra.append(e)
            elif e[2] == 'cover' and holes_with_water(e[3], (e[0], e[1])).area > e[3].area + 1: extra.append(e)
        extra += [e for e in linked if e not in extra]
        fills, taken_over = {}, set()
        for kind, i, k, g, _ in extra:
            if k == 'cover' and (kind, i) not in done:
                gf = holes_with_water(g, (kind, i), taken_over)
                if gf.area > g.area + 1: fills[(kind, i)] = gf
        for kind, i in taken_over - done - set(fills):
            (del_way if kind == 'way' else del_rel).add(i); done.add((kind, i)); count['cover taken into the land around a lake'] += 1
        for kind, i, k, g, _ in extra:
            forced_fill = (kind, i) in fills
            if forced_fill: g = fills[(kind, i)]
            if (kind, i) in done: continue
            t = {**(old.way if kind == 'way' else old.rel)[i][2]}; t.pop('type', None)
            share = g.intersection(final).area / max(g.area, 1e-6)
            forced = any(e[0] == kind and e[1] == i for e in linked) or forced_fill
            if k in ('building', 'square'):
                if share >= 0.5:
                    (del_way if kind == 'way' else del_rel).add(i); count[f'{k} deleted'] += 1; done.add((kind, i))
                continue
            rest = g.difference(taken).buffer(-0.5).buffer(0.5)
            if rest.area < max(50, 0.02 * g.area):
                (del_way if kind == 'way' else del_rel).add(i); done.add((kind, i))
                count['cover deleted' if share >= 0.5 else 'cover replaced by its island'] += 1
            elif forced or g.intersection(taken).area > 50:
                (del_way if kind == 'way' else del_rel).add(i); count['cover cut back'] += 1; done.add((kind, i))
                # its inner rings that stay (lakes the update does not touch, mapped as shared rings) are kept as they are
                kept = []
                if kind == 'relation':
                    for mk, ref, role in old.members[i]:
                        if mk == 'way' and role == 'inner' and ref in old.way and ref not in ww and len(old.nodes[ref]) >= 4 \
                                and old.nodes[ref][0] == old.nodes[ref][-1]:
                            kept.append((Polygon(old.xy(ref)).buffer(0), [ref]))
                for q in getattr(rest, 'geoms', [rest]):
                    if q.geom_type != 'Polygon' or q.area < 20: continue
                    write_cover(w, q, {**t, **REVIEW}, water_parts + kept, count)
        report.append({'x': round(final.centroid.x), 'y': round(final.centroid.y), 'area_m2': round(final.area),
                       'gain_m2': round(gain.area), 'bounds': [round(v) for v in final.bounds]})

    # the member ways of deleted relations go with them, unless tagged or used elsewhere
    for r in del_rel:
        for kind, ref, _ in old.members[r]:
            if kind != 'way' or ref not in old.way: continue
            t = old.way[ref][2]
            if (not t or set(t) <= {'source', 'ogm:review'}) and member_of[('way', ref)] <= del_rel: del_way.add(ref)
    # ways still in a relation that stays cannot go: they keep their place
    del_way = {x for x in del_way if member_of[('way', x)] <= del_rel and x not in REUSED}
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


def cover_tags(t):
    return next(({k: v} for k, v in sorted(COVER) if t.get(k) == v), {})


# what the surface model saw on an island, as its land cover
CLASS_COVER = {3: {'natural': 'scrub'}, 2: {'landuse': 'grass'}, 4: {'natural': 'beach'}}


class ClassAt:
    """The surface model's class at points in game metres, from the window whose core holds them."""
    def __init__(self, map_dir, cls_dir):
        self.wins = {(w['X0'], w['Y1']): w['name'] for w in json.load(open(f'{map_dir}/win/windows.json'))}
        self.dir = f'{map_dir}/{cls_dir}'; self.cache = {}

    def __call__(self, x, y):
        X0 = -4928.0 + np.floor((x - (-4928.0 + 64)) / 896) * 896
        Y1 = 10304.0 - np.floor(((10304.0 - 64) - y) / 896) * 896
        name = self.wins.get((float(X0), float(Y1)))
        if name is None: return None
        if name not in self.cache:
            f = f'{self.dir}/{name}_cls.png'
            self.cache[name] = cv2.imread(f, cv2.IMREAD_GRAYSCALE) if os.path.exists(f) else None
        c = self.cache[name]
        if c is None: return None
        px, py = int((x - X0) * PX), int((Y1 - y) * PX)
        return int(c[py, px]) if 0 <= px < 2048 and 0 <= py < 2048 else None


def island_cover(I, near, sample):
    """The island's land cover: the cover already on most of it, else what the model saw there most."""
    best, area = None, 0.0
    for kind, i, k, g, _, t in near:
        x = g.intersection(I).area
        if x > area: best, area = (kind, i, g, t), x
    if best is not None and area >= 0.3 * I.area:
        t = cover_tags(best[3])
        if t: return t
    x0, y0, x1, y1 = I.bounds
    step = max(1.0, np.sqrt(I.area / 400))
    pi = shapely.prepared.prep(I); votes = Counter()
    for x in np.arange(x0 + step / 2, x1, step):
        for y in np.arange(y0 + step / 2, y1, step):
            if pi.contains(shapely.Point(x, y)):
                c = sample(x, y)
                if c in CLASS_COVER: votes[c] += 1
    return dict(CLASS_COVER[votes.most_common(1)[0][0]]) if votes else {'natural': 'scrub'}


REUSED = set()   # old ways a new relation takes over as a ring: they must stay


def write_cover(w, q, tags, water_parts, count):
    """A land cover polygon; a hole that is a lake of the update gets that lake's outline way as its inner ring."""
    inner = []
    for h in q.interiors:
        H = Polygon(h)
        if H.area < 20: continue
        lake = next((ids for p, ids in water_parts if abs(Polygon(p.exterior).area - H.area) <= 0.03 * H.area
                     and H.contains(p.representative_point())), None)
        if lake is not None:
            inner += lake; count['inner ring shared with a lake'] += 1
            REUSED.update(x for x in lake if x > 0)
        else: inner += [w.way(ids, {}) for ids in ring_ways(w, h.coords)]
    q = q.simplify(0.25)
    outer = ring_ways(w, q.exterior.coords)
    if not inner and len(outer) == 1:
        w.way(outer[0], tags); return
    w.relation([(w.way(ids, {}), 'outer') for ids in outer] + [(x, 'inner') for x in inner], {'type': 'multipolygon', **tags})


if __name__ == '__main__':
    main()
