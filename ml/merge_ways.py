#!/usr/bin/env python3
"""Joins unchecked model ways that belong together, to cut the number of objects.

    python3 ml/merge_ways.py DB OUT.osc.gz [--margin 50] [--report R.json]

DB is a SQLite copy of the map (osm/snapshot.py). The osmChange keeps the
longest or largest way of every group, gives it the joined geometry and
deletes the others; nodes no way uses any more go too (if unused). Load it
with osm/admin.py apply as a changeset of "OpenGTAMap import".

Lines (highway, railway, waterway): two ways join where they end at the same
node with identical tags and no other line touches that node. Junctions with
more than two connections stay split, for navigation. A way whose tags
depend on its direction (oneway, *:forward, incline, waterways) only joins
in its own direction.

Areas (land cover and water as closed ways, no buildings): two areas with
identical tags join where they share an edge, if the result is one simple
ring of at most 1,900 nodes.

Only elements tagged ogm:review=model that no mapper changeset touched take
part, none that is a relation member, and none within MARGIN metres of
anything a mapper touched (the zones of ml/map_import.py).
"""
import argparse, gzip, json, os, sys
from collections import Counter, defaultdict

import shapely
from shapely.geometry import LineString, Polygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from map_import import Old, Writer, zones, MAX_NODES  # noqa: E402

LINE = ('highway', 'railway', 'waterway')
AREA = ('landuse', 'natural', 'leisure', 'water', 'wetland')
DIRECTED = ('oneway', 'forward', 'backward', 'incline', 'direction', 'turn')


def directed(t):
    return 'waterway' in t or any(d in k for k in t for d in DIRECTED)


class Groups:
    def __init__(self, items, size):
        self.parent = {i: i for i in items}; self.size = dict(size)

    def find(self, a):
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]; a = self.parent[a]
        return a

    def join(self, a, b):
        ra, rb = self.find(a), self.find(b)
        self.parent[ra] = rb; self.size[rb] += self.size[ra]


def merge_lines(old, free):
    """[(keep, node ids, [gone ways])] for chains of line ways."""
    line = [w for w in free if any(k in old.way[w][2] for k in LINE) and old.nodes[w][0] != old.nodes[w][-1]
            and not any(k in old.way[w][2] for k in ('area', 'building'))]
    key = {w: json.dumps(old.way[w][2], sort_keys=True) for w in line}
    ends = defaultdict(list)
    for w in line:
        ends[old.nodes[w][0]].append((w, 0)); ends[old.nodes[w][-1]].append((w, 1))
    # how many line ends meet at a node, counting every way (a way passing through counts twice)
    meet = Counter()
    for w, (v, c, t) in old.way.items():
        if not any(k in t for k in LINE): continue
        ns = old.nodes[w]
        for i, n in enumerate(ns):
            meet[n] += 1 if i in (0, len(ns) - 1) else 2

    g = Groups(line, {w: len(old.nodes[w]) for w in line})
    link = defaultdict(dict)                    # way -> {end: (other way, its end)}
    for n, e in ends.items():
        if len(e) != 2 or meet[n] != 2: continue        # a junction: stays split
        (a, ea), (b, eb) = e
        if key[a] != key[b] or ea == eb and directed(old.way[a][2]): continue
        if g.find(a) == g.find(b) or g.size[g.find(a)] + g.size[g.find(b)] - 1 > MAX_NODES: continue
        g.join(a, b)
        link[a][ea] = (b, eb); link[b][eb] = (a, ea)
    comp = defaultdict(list)
    for w in line:
        if link[w]: comp[g.find(w)].append(w)
    out = []
    for ws in comp.values():
        start = next(w for w in ws if len(link[w]) == 1)         # chains, no rings (find() above)
        end = 1 - next(iter(link[start]))                         # the free end
        seq, w, free_end = [], start, end
        while True:
            ns = old.nodes[w] if free_end == 0 else old.nodes[w][::-1]   # walk from the free end
            seq.append((w, free_end == 1))
            nxt = link[w].get(1 - free_end)
            if nxt is None: break
            w, free_end = nxt[0], nxt[1]
        keep = max(ws, key=lambda x: (len(old.nodes[x]), -x))
        # run in the direction the kept way has
        if dict(seq)[keep]: seq = [(x, not r) for x, r in seq[::-1]]
        ids = []
        for x, rev in seq:
            ns = old.nodes[x][::-1] if rev else old.nodes[x]
            ids += ns if not ids else ns[1:]
        out.append((keep, ids, [x for x in ws if x != keep]))
    return out


def ring_merge(old, a, b):
    """Node ids of the ring that rings a and b (closed node lists) form, or None."""
    def ccw(ns):
        p = Polygon([old.node[n][:2] for n in ns])
        return ns if p.exterior.is_ccw else ns[::-1]
    edges = Counter()
    for ns in (ccw(a), ccw(b)):
        for i in range(len(ns) - 1): edges[(ns[i], ns[i + 1])] += 1
    left = {e for e in edges if (e[1], e[0]) not in edges}
    if not left or len(left) == len(edges): return None
    nxt = {}
    for u, v in left:
        if u in nxt: return None                 # pinched: a node twice on the ring
        nxt[u] = v
    start = next(iter(nxt)); ring = [start]; u = start
    while True:
        u = nxt[u]; ring.append(u)
        if u == start: break
        if len(ring) > len(nxt) + 1: return None
    if len(ring) - 1 != len(nxt) or len(ring) > MAX_NODES: return None     # more than one ring: a hole
    if not Polygon([old.node[n][:2] for n in ring]).is_valid: return None
    return ring


def merge_areas(old, free):
    area = [w for w in free if old.nodes[w][0] == old.nodes[w][-1] and len(old.nodes[w]) >= 4
            and 'building' not in old.way[w][2] and not any(k in old.way[w][2] for k in LINE)
            and old.way[w][2].get('natural') != 'coastline' and any(k in old.way[w][2] for k in AREA)]
    key = {w: json.dumps(old.way[w][2], sort_keys=True) for w in area}
    edges = defaultdict(list)
    for w in area:
        ns = old.nodes[w]
        for i in range(len(ns) - 1): edges[frozenset((ns[i], ns[i + 1]))].append(w)
    nb = defaultdict(set)
    for ws in edges.values():
        if len(ws) == 2 and ws[0] != ws[1] and key[ws[0]] == key[ws[1]]:
            nb[ws[0]].add(ws[1]); nb[ws[1]].add(ws[0])
    area_of = {w: Polygon(old.xy(w)).area for w in nb}
    done, out = set(), []
    for w in sorted(nb, key=lambda x: -area_of[x]):     # grow from the largest
        if w in done: continue
        ring, gone, todo = old.nodes[w], [], sorted(nb[w] - done, key=lambda x: -area_of[x])
        done.add(w)
        while todo:
            x = todo.pop(0)
            if x in done: continue
            r = ring_merge(old, ring, old.nodes[x])
            if r is None: continue
            ring = r; gone.append(x); done.add(x)
            todo += sorted(nb[x] - done, key=lambda y: -area_of[y])
        if gone: out.append((w, ring, gone))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('out')
    ap.add_argument('--margin', type=float, default=50)
    ap.add_argument('--report')
    a = ap.parse_args()
    old = Old(a.db)
    zone = zones(old, a.margin)
    shapely.prepare(zone)
    in_rel = {ref for r in old.members for kind, ref, _ in old.members[r] if kind == 'way'}
    free = [w for w, (v, c, t) in old.way.items()
            if t.get('ogm:review') == 'model' and c not in old.user_cs and w not in in_rel
            and len(old.nodes[w]) >= 2 and not zone.intersects(LineString(old.xy(w)))]
    print(f'{len(free)} unchecked ways outside the zones', flush=True)

    lines = merge_lines(old, free)
    areas = merge_areas(old, free)
    modify, gone, count = {}, set(), Counter()
    for keep, ids, rest in lines + areas:
        modify[keep] = ids; gone |= set(rest)
        t = old.way[keep][2]
        count[next((k + '=' + t[k] for k in LINE + AREA if k in t), '?')] += len(rest)
    kept_nodes = {n for w in old.way if w not in gone for n in (modify.get(w) or old.nodes[w])}
    del_node = {n for w in list(gone) + list(modify) for n in old.nodes[w]
                if n not in kept_nodes and not old.node[n][4]}
    with gzip.open(a.out, 'wt', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/merge_ways.py">\n<modify>\n')
        for i, nds in sorted(modify.items()):
            f.write(f'<way id="{i}" version="{old.way[i][0]}">' + ''.join(f'<nd ref="{x}"/>' for x in nds)
                    + Writer.tags(old.way[i][2]) + '</way>\n')
        f.write('</modify>\n<delete>\n')
        for x in sorted(gone): f.write(f'<way id="{x}" version="{old.way[x][0]}"/>\n')
        f.write('</delete>\n<delete if-unused="true">\n')
        for n in sorted(del_node): f.write(f'<node id="{n}" version="{old.node[n][2]}"/>\n')
        f.write('</delete>\n</osmChange>\n')
    nl, na = sum(len(r) for _, _, r in lines), sum(len(r) for _, _, r in areas)
    print(f'lines: {len(lines)} chains replace {len(lines) + nl} ways; areas: {len(areas)} areas replace {len(areas) + na} ways')
    print(dict(count.most_common()))
    print(f'{a.out}: modify {len(modify)} ways; delete {len(gone)} ways, {len(del_node)} nodes')
    if a.report:
        json.dump({'lines': [[k, r] for k, _, r in lines], 'areas': [[k, r] for k, _, r in areas]}, open(a.report, 'w'))


if __name__ == '__main__':
    main()
