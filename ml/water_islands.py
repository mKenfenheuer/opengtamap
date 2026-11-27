#!/usr/bin/env python3
"""Islands share their outline with the water around them.

    python3 ml/water_islands.py DB OUT.osc

The surface model drew water with holes where islands are, and the islands'
grass, scrub or sand as polygons of their own: two outlines for one shore,
which never quite meet. As mapped by hand on the first islands, the island's
land cover polygon itself becomes an inner ring of the water's
multipolygon:

- Land cover polygons (scrub, sand, beach, grass, wetland, farmland, wood,
  park) lying wholly inside a water area are islands; touching ones form one
  island.
- If one of an island's polygons contains the others, that way is the inner
  ring. If not, a new untagged ring along the island's outline is.
- The water's own inner rings that describe the same island go (with their
  nodes, where nothing else uses them); others stay. Where the land cover
  covers less than 85 % of such a ring (the rest of the island is built-up
  ground or roads), the island keeps its old ring, so no water floods it.
- A plain closed water way that gets islands becomes a multipolygon (its
  tags move to the relation, the way stays as the outer ring).

With --lakes the same is done the other way round: lakes and ponds lying
inside grass, scrub and the like become inner rings of that land cover.

Only areas still as the models drew them (ogm:review) are changed.
"""
import argparse, json, sqlite3
from collections import defaultdict
from xml.sax.saxutils import quoteattr

from shapely import STRtree
from shapely.geometry import Polygon
from shapely.ops import unary_union

M = 111320.0
LAND = (('natural', 'scrub'), ('natural', 'sand'), ('natural', 'beach'), ('natural', 'wetland'), ('natural', 'wood'),
        ('landuse', 'grass'), ('landuse', 'farmland'), ('leisure', 'park'), ('natural', 'grassland'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('out')
    ap.add_argument('--lakes', action='store_true', help='the other way round: lakes become inner rings of the land cover around them')
    a = ap.parse_args()
    db = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
    ways = {i: {'v': v, 't': json.loads(t) if t else {}} for i, v, t in db.execute('SELECT id, version, tags FROM ways WHERE visible = 1')}
    nodes = defaultdict(list)
    for w, n in db.execute('SELECT way_id, node_id FROM way_nodes ORDER BY way_id, seq'):
        if w in ways: nodes[w].append(n)
    loc = {i: (lon * M, lat * M) for i, lon, lat in db.execute('SELECT id, lon, lat FROM nodes WHERE visible = 1')}
    rels = {i: {'v': v, 't': json.loads(t) if t else {}} for i, v, t in db.execute('SELECT id, version, tags FROM relations WHERE visible = 1')}
    members = defaultdict(list)
    for r, ty, ref, role in db.execute('SELECT relation_id, type, ref, role FROM relation_members ORDER BY relation_id, seq'):
        if r in rels: members[r].append((ty, ref, role))
    in_rels = defaultdict(set)
    for r, mem in members.items():
        for ty, ref, role in mem:
            if ty == 'way': in_rels[ref].add(r)

    def poly(w):
        ids = nodes[w]
        if len(ids) < 4 or ids[0] != ids[-1]: return None
        p = Polygon([loc[n] for n in ids]).buffer(0)
        return p if not p.is_empty and p.geom_type == 'Polygon' else None

    is_land = lambda t: any(t.get(k) == v for k, v in LAND)
    is_water = lambda t: t.get('natural') == 'water'
    # islands: land inside water; --lakes: water inside land
    inside_kind, around_kind = (is_water, is_land) if a.lakes else (is_land, is_water)
    land_ids, land_polys = [], []                         # what lies inside (the islands, or the lakes)
    for w, d in ways.items():
        if inside_kind(d['t']):
            p = poly(w)
            if p is not None: land_ids.append(w); land_polys.append(p)
    tree = STRtree(land_polys)

    # what lies around: plain ways and multipolygons the models drew
    water = []                                            # (kind, id, outer polygon, [(inner way, polygon)])
    for w, d in ways.items():
        if around_kind(d['t']) and 'ogm:review' in d['t']:
            p = poly(w)
            if p is not None: water.append(('way', w, p, []))
    for r, d in rels.items():
        t = d['t']
        if t.get('type') != 'multipolygon' or not around_kind(t) or 'ogm:review' not in t: continue
        outers = [poly(ref) for ty, ref, role in members[r] if ty == 'way' and role == 'outer']
        if not outers or any(o is None for o in outers): continue        # rings split over several ways: left alone
        inners = [(ref, poly(ref)) for ty, ref, role in members[r] if ty == 'way' and role == 'inner']
        water.append(('relation', r, unary_union(outers), [(w_, p) for w_, p in inners if p is not None]))

    new_nodes, new_ways, new_rels, mods, dead_ways = [], [], [], [], set()
    nid, wid, rid = -1, -1, -1
    tag = lambda t: ''.join(f'<tag k={quoteattr(k)} v={quoteattr(str(v))}/>' for k, v in t.items())
    stats = defaultdict(int)
    used_as_inner = set()
    in_water_rel = lambda w: any(around_kind(rels[r]['t']) for r in in_rels[w])
    for kind, i, outer, inners in water:
        # land polygons already inner rings (mapped by hand, or an earlier run) stay as they are
        done = [(w_, p) for w_, p in inners if ways[w_]['t']]
        done_area = unary_union([p for _, p in done]) if done else Polygon()
        cand = [k for k in tree.query(outer) if land_polys[k].within(outer.buffer(1.0)) and land_ids[k] not in used_as_inner
                and not in_water_rel(land_ids[k]) and not land_polys[k].intersects(done_area)]
        if not cand: continue
        # touching land polygons make one island
        groups, seen = [], set()
        for k in cand:
            if k in seen: continue
            stack, g = [k], []
            seen.add(k)
            while stack:
                x = stack.pop(); g.append(x)
                for y in cand:
                    if y not in seen and land_polys[x].distance(land_polys[y]) < 1.0: seen.add(y); stack.append(y)
            groups.append(g)
        rings = []                                        # (way id or None, polygon of the island)
        for g in groups:
            island = unary_union([land_polys[k] for k in g]).buffer(0)
            if island.geom_type != 'Polygon': continue
            shell = Polygon(island.exterior)
            whole = next((k for k in g if Polygon(land_polys[k].exterior).area >= 0.98 * shell.area), None)
            if whole is not None and not land_polys[whole].interiors:
                rings.append((land_ids[whole], Polygon(land_polys[whole].exterior)))
            else:
                rings.append((None, shell.simplify(0.3)))
        # an island whose land cover leaves part of the old hole uncovered (built-up
        # ground, roads) would let the water flood that part: such islands keep their old ring
        olds = [(w_, p) for w_, p in inners if not ways[w_]['t']]
        def covers(ring):
            for _, q in olds:
                x = q.intersection(ring).area
                if x > max(1.0, 0.05 * q.area) and x < 0.85 * q.area: return False
            return True
        rings = [(w_, p) for w_, p in rings if covers(p)]
        if not rings: continue
        # the water's old inner rings that describe these islands go; overlapping ones too
        islands = unary_union([p for _, p in rings])
        keep = [w_ for w_, _ in done]
        for w_, p in inners:
            if ways[w_]['t']: continue
            if p.intersection(islands).area > max(1.0, 0.05 * p.area): dead_ways.add(w_)
            else: keep.append(w_)
        # islands must not overlap the kept rings either
        rings = [(w_, p) for w_, p in rings if not any(p.intersects(q) for x, q in inners if x in keep)]
        if not rings: continue
        inner_ids = list(keep)
        for w_, p in rings:
            if w_ is not None:
                inner_ids.append(w_); used_as_inner.add(w_); stats['land polygon as inner'] += 1
            else:
                ids = []
                for x, y in list(p.exterior.coords)[:-1]:
                    new_nodes.append(f'<node id="{nid}" version="0" lat="{y / M:.9f}" lon="{x / M:.9f}"/>'); ids.append(nid); nid -= 1
                ids.append(ids[0])
                new_ways.append(f'<way id="{wid}" version="0">' + ''.join(f'<nd ref="{n}"/>' for n in ids) + '</way>')
                inner_ids.append(wid); wid -= 1; stats['new ring around several polygons'] += 1
        if kind == 'way':
            t = ways[i]['t']
            mods.append(f'<way id="{i}" version="{ways[i]["v"]}">' + ''.join(f'<nd ref="{n}"/>' for n in nodes[i]) + '</way>')
            new_rels.append(f'<relation id="{rid}" version="0"><member type="way" ref="{i}" role="outer"/>'
                            + ''.join(f'<member type="way" ref="{w_}" role="inner"/>' for w_ in inner_ids)
                            + tag({'type': 'multipolygon', **t}) + '</relation>'); rid -= 1
            stats['water ways made multipolygons'] += 1
        else:
            outs = [(ty, ref, role) for ty, ref, role in members[i] if role == 'outer']
            mods.append(f'<relation id="{i}" version="{rels[i]["v"]}">'
                        + ''.join(f'<member type="{ty}" ref="{ref}" role="outer"/>' for ty, ref, role in outs)
                        + ''.join(f'<member type="way" ref="{w_}" role="inner"/>' for w_ in inner_ids)
                        + tag(rels[i]['t']) + '</relation>')
            stats['water multipolygons changed'] += 1
    dead_ways = {w for w in dead_ways if not ways[w]['t'] and len(in_rels[w]) == 1}
    used = defaultdict(int)
    for w in ways:
        if w in dead_ways: continue
        for n in set(nodes[w]): used[n] += 1
    dead_nodes = {n for w in dead_ways for n in nodes[w] if not used[n]}
    nv = dict(db.execute('SELECT id, version FROM nodes WHERE visible = 1'))
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/water_islands.py">\n<create>\n')
        f.write('\n'.join(new_nodes + new_ways + new_rels)); f.write('\n</create>\n<modify>\n')
        f.write('\n'.join(mods)); f.write('\n</modify>\n<delete>\n')
        f.write('\n'.join(f'<way id="{w}" version="{ways[w]["v"]}"/>' for w in sorted(dead_ways)))
        f.write('\n</delete>\n<delete if-unused="true">\n')
        f.write('\n'.join(f'<node id="{n}" version="{nv[n]}"/>' for n in sorted(dead_nodes)))
        f.write('\n</delete>\n</osmChange>\n')
    print(dict(stats), f'old inner rings removed: {len(dead_ways)}')


if __name__ == '__main__':
    main()
