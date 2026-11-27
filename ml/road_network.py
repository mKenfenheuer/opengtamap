#!/usr/bin/env python3
"""Road classes from the network: ramps, through routes, route numbers.

    python3 ml/road_network.py DB DATA_DIR OUT.osc [--draw DIR]

The road model took a road's class from its width on the map, so the main
roads through the hills came out residential, and every motorway, ramps
included, motorway. DATA_DIR is ml/height_data.py's (grid.json); the
official map is read at full resolution (level 5).

1. Motorway connectors: on the map motorways are cream, and so are the
   connectors between two of them. A motorway stroke (ways that continue one
   another straight on) whose cream is under 11 m wide, or under 14 m and
   that turns more than 60 degrees on less than 1.5 km, is a ramp:
   motorway_link.
2. Exits and entries: the ramps between a motorway and the streets are
   grey, so the model gave them a street's class. A road that leaves a
   motorway at less than 40 degrees and is under 800 m long is a
   motorway_link, pointing the way traffic flows: beside an outgoing
   motorway it starts at the motorway (an exit), beside an incoming one it
   ends there (an entry).
3. What ml/motorway_direction.py cannot point: a motorway with a carriageway
   within 25 m on both sides is a line the model drew on the median (the map
   draws the median cream too) and goes; one that touches no other motorway
   at all is no motorway (an island's beach road) and becomes unclassified;
   the rest gets fixme=direction unknown.
4. Through routes: cars drive the fastest way between 300 points spread
   over the map (motorways 110 km/h, main roads 70, streets 45, service
   roads 20, tracks 15). The streets they use most are main roads: the
   busiest 2 % of the network's length primary, the next 4 % secondary, the
   next 8 % tertiary.
5. Route numbers (ml/yanis_names.py): US routes at least primary, State
   Roads secondary, County Roads tertiary.

Classes only go up, never down, and only on ways still as the models drew
them (ogm:review). Everything keeps ogm:review.
"""
import argparse, json, math, os, re, sqlite3, sys
from collections import Counter, defaultdict
from xml.sax.saxutils import quoteattr

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import height_data as HD
import motorway_direction as MD

M = 111320.0
RANK = ['service', 'unclassified', 'residential', 'tertiary', 'secondary', 'primary', 'trunk', 'motorway']
SPEED = {'motorway': 110, 'motorway_link': 60, 'trunk': 80, 'trunk_link': 50, 'primary': 70, 'primary_link': 40,
         'secondary': 60, 'secondary_link': 40, 'tertiary': 50, 'tertiary_link': 35, 'residential': 45, 'unclassified': 45,
         'living_street': 20, 'road': 40, 'service': 20, 'track': 15, 'busway': 40}
UPGRADE = ('residential', 'unclassified', 'tertiary', 'secondary', 'road')
SHARES = (('primary', 0.02), ('secondary', 0.04), ('tertiary', 0.08))
REF_MIN = {'US': 'primary', 'SR': 'secondary', 'CR': 'tertiary'}


def rank(c):
    return RANK.index(c) if c in RANK else -1


def surface(im):
    """The motorways' surface on the official map: bright, not bluish (cream and white lines)."""
    im = im.astype(np.int16)
    return (im.mean(2) >= 190) & (im[..., 0] - im[..., 2] <= 12)


def cream_width(xy, reach=15):
    """Median width (m) of the bright surface across a line, every 10 m."""
    x0, y0 = xy.min(0) - reach - 2; x1, y1 = xy.max(0) + reach + 2
    W, H = int(x1 - x0) + 1, int(y1 - y0) + 1
    if W * H > 4e7: return None
    m = ndimage.binary_closing(surface(HD.level5('day', x0, y1, W, H)), np.ones((3, 3)))
    out = []
    for p, d in MD.samples(xy, 10.0):
        n = np.array([-d[1], d[0]]); q = p + np.arange(-reach, reach + 1)[:, None] * n
        v = m[np.clip((y1 - q[:, 1]).astype(int), 0, H - 1), np.clip((q[:, 0] - x0).astype(int), 0, W - 1)]
        k = reach
        if not v[k - 1:k + 2].any(): out.append(0); continue
        k = k - 1 + int(np.argmax(v[k - 1:k + 2])); a = b = k
        while a > 0 and v[a - 1]: a -= 1
        while b < len(v) - 1 and v[b + 1]: b += 1
        out.append(b - a + 1)
    return out


def turning(xy):
    d = np.diff(xy, axis=0); d = d[np.hypot(*d.T) > 0.5]
    if len(d) < 2: return 0.0
    a = np.arctan2(d[:, 1], d[:, 0]); t = np.diff(a); t = (t + np.pi) % (2 * np.pi) - np.pi
    return abs(np.degrees(t.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('data'); ap.add_argument('out')
    ap.add_argument('--sources', type=int, default=300)
    a = ap.parse_args()
    db = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
    ways = {}
    for i, v, t in db.execute("SELECT id, version, tags FROM ways WHERE visible = 1 AND tags LIKE '%\"highway\"%'"):
        t = json.loads(t)
        if t.get('highway') not in SPEED or t.get('area') == 'yes': continue
        ways[i] = {'version': v, 'tags': t, 'free': 'ogm:review' in t, 'nodes': []}
    for w, n, lon, lat in db.execute('''SELECT wn.way_id, wn.node_id, n.lon, n.lat FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id
                                        JOIN ways w ON w.id = wn.way_id WHERE w.visible = 1 AND w.tags LIKE '%"highway"%' ORDER BY wn.way_id, wn.seq'''):
        if w in ways: ways[w]['nodes'].append((n, lon * M, lat * M))
    for w in ways.values():
        w['xy'] = np.array([(x, y) for _, x, y in w['nodes']]); w['ids'] = [n for n, _, _ in w['nodes']]
        w['len'] = float(np.hypot(*np.diff(w['xy'], axis=0).T).sum()) if len(w['ids']) >= 2 else 0
    ways = {i: w for i, w in ways.items() if len(w['ids']) >= 2}
    new_cls, reverse, delete, fixme = {}, set(), set(), set()
    stats = Counter()
    hw = lambda w: new_cls.get(w, ways[w]['tags']['highway'])

    # ---- 1. motorway connectors
    mw = {i: w for i, w in ways.items() if w['tags']['highway'] == 'motorway'}
    strk, at, away = MD.strokes(mw)
    for length, seq in strk:
        widths = sum((cream_width(mw[w]['xy']) or [] for w, _ in seq), [])
        if not widths: continue
        wd = float(np.median(widths))
        xy = np.vstack([mw[w]['xy'] if s == 1 else mw[w]['xy'][::-1] for w, s in seq])
        if wd < 11 or wd < 14 and length < 1500 and turning(xy) > 60:
            for w, _ in seq:
                if mw[w]['free']: new_cls[w] = 'motorway_link'; stats['motorway connector'] += 1

    # ---- 3. motorways that cannot be pointed (before 2: ghosts must not count as motorways)
    from scipy.spatial import cKDTree
    ori = MD.solve(mw, strk, MD.pair_votes(mw, strk), at, away)
    pts, dirs, owner = [], [], []
    for i, w in mw.items():
        for p, d in MD.samples(w['xy'], 5.0): pts.append(p); dirs.append(d); owner.append(i)
    pts, dirs, owner = np.array(pts), np.array(dirs), np.array(owner)
    tree = cKDTree(pts)
    mw_at = defaultdict(set)
    for i, w in mw.items():
        for n in w['ids']: mw_at[n].add(i)
    for k, (length, seq) in enumerate(strk):
        ids = [w for w, _ in seq]
        if all(w in ori for w in ids) or not all(mw[w]['free'] for w in ids): continue
        mine = set(ids)
        sides = []
        for w in ids:
            for p, d in MD.samples(mw[w]['xy'], 10.0):
                l = r = False
                for j in tree.query_ball_point(p, 25.0):
                    if owner[j] in mine or abs(dirs[j] @ d) < 0.9: continue
                    q = pts[j] - p
                    if np.hypot(*q) < 3: continue
                    if d[0] * q[1] - d[1] * q[0] > 0: l = True
                    else: r = True
                sides.append(l and r)
        touches = any(x not in mine for w in ids for n in mw[w]['ids'] for x in mw_at[n])
        if sides and np.mean(sides) >= 0.7:
            delete |= mine; stats['median ghost line'] += len(mine)
        elif not touches:
            for w in ids: new_cls[w] = 'unclassified'
            stats['not a motorway'] += len(mine)
        else:
            fixme |= mine; stats['direction unknown'] += len(mine)

    # ---- 2. exits and entries
    at_node = defaultdict(list)
    for i, w in ways.items():
        at_node[w['ids'][0]].append((i, 0)); at_node[w['ids'][-1]].append((i, 1))
    def leave(w, end):                                     # unit direction leaving the node along way w
        xy = ways[w]['xy'] if end == 0 else ways[w]['xy'][::-1]
        cum = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
        k = min(np.searchsorted(cum, 25.0), len(xy) - 1); v = xy[k] - xy[0]; n = np.hypot(*v)
        return v / n if n else v
    for i, w in ways.items():
        c = hw(i)
        if c.startswith('motorway') or c in ('service', 'track', 'living_street') or not w['free'] or i in delete: continue
        if w['len'] > 800: continue
        for end in (0, 1):
            node = w['ids'][0 if end == 0 else -1]
            here = [(j, e) for j, e in at_node[node] if j != i and j in mw and j not in delete and hw(j) == 'motorway']
            if not here: continue
            d0 = leave(i, end)
            best = max(here, key=lambda je: d0 @ leave(*je))
            if d0 @ leave(*best) < math.cos(math.radians(40)): continue
            j, e = best
            out_j = (e == 0)                               # the motorway way leaves this node as drawn
            exit_ = out_j                                  # beside an outgoing carriageway: an exit
            # an exit starts at the motorway, an entry ends there
            starts_here = exit_
            if starts_here != (end == 0): reverse.add(i)
            new_cls[i] = 'motorway_link'; stats['exit' if exit_ else 'entry'] += 1
            break

    # ---- 4. through routes
    nid = {}
    for w in ways.values():
        for n in w['ids']: nid.setdefault(n, len(nid))
    N = len(nid); rows, cols, cost, eway = [], [], [], []
    for i, w in ways.items():
        if i in delete: continue
        c = hw(i); sp = SPEED.get(c, 30) / 3.6
        oneway = c in ('motorway', 'motorway_link') or w['tags'].get('oneway') in ('yes', '1')
        rev = i in reverse
        for k in range(len(w['ids']) - 1):
            u, v = nid[w['ids'][k]], nid[w['ids'][k + 1]]
            if rev: u, v = v, u
            t = float(np.hypot(*(w['xy'][k + 1] - w['xy'][k]))) / sp + 1e-3
            rows.append(u); cols.append(v); cost.append(t); eway.append(i)
            if not oneway: rows.append(v); cols.append(u); cost.append(t); eway.append(i)
    rows, cols, cost, eway = map(np.array, (rows, cols, cost, eway))
    # parallel edges: keep the cheapest per (u, v)
    order = np.lexsort((cost, cols, rows)); rows, cols, cost, eway = rows[order], cols[order], cost[order], eway[order]
    first = np.ones(len(rows), bool); first[1:] = (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])
    rows, cols, cost, eway = rows[first], cols[first], cost[first], eway[first]
    G = csr_matrix((cost, (rows, cols)), shape=(N, N))
    # sources: road nodes spread evenly over the map (one per cell of a grid)
    loc = np.zeros((N, 2))
    for w in ways.values():
        for n, xy in zip(w['ids'], w['xy']): loc[nid[n]] = xy
    rng = np.random.default_rng(1)
    deg = np.bincount(rows, minlength=N)
    cand = np.where(deg >= 1)[0]
    cell = 600.0
    keys = defaultdict(list)
    for n in cand: keys[(int(loc[n, 0] // cell), int(loc[n, 1] // cell))].append(n)
    src = np.array([rng.choice(v) for v in keys.values()])
    if len(src) > a.sources: src = rng.choice(src, a.sources, replace=False)
    target = np.zeros(N); target[src] = 1.0
    print(f'graph: {N} nodes, {len(rows)} edges; {len(src)} sources', flush=True)
    T = np.zeros(N)                                        # trips through each node
    for s in src:
        dist, pred = dijkstra(G, indices=int(s), return_predecessors=True)
        anc = np.where(pred >= 0, pred, np.arange(N)); dep = (pred >= 0).astype(np.int64)
        for _ in range(24):                                # depth in the tree by pointer doubling
            dep = dep + dep[anc]; anc = anc[anc]
        cnt = np.where(np.isfinite(dist), target, 0.0)
        r_ = np.where(pred >= 0)[0]
        r_ = r_[np.argsort(-dep[r_], kind='stable')]
        dd = dep[r_]
        cuts = np.flatnonzero(np.diff(dd)) + 1
        for ns in np.split(r_, cuts):                      # deepest first: each node passes its trips to its parent
            np.add.at(cnt, pred[ns], cnt[ns])
        T += cnt
    use = {}
    for i, w in ways.items():
        inner = [nid[n] for n in w['ids'][1:-1]] or [nid[w['ids'][0]], nid[w['ids'][-1]]]
        use[i] = float(np.median(T[inner])) if len(w['ids']) > 2 else float(min(T[inner]))
    # per way: trips per metre is the same along it; rank the upgradeable ways by it
    cand_w = [(use.get(i, 0.0), i) for i, w in ways.items() if w['free'] and hw(i) in UPGRADE and i not in delete]
    cand_w.sort(reverse=True)
    total = sum(w['len'] for i, w in ways.items() if hw(i) not in ('service', 'track') and i not in delete)
    acc = 0.0; cls_by_share = {}
    bounds = []; s_ = 0.0
    for c, f in SHARES: s_ += f; bounds.append((c, s_ * total))
    for u, i in cand_w:
        if u <= 0: break
        acc += ways[i]['len']
        c = next((c for c, b in bounds if acc <= b), None)
        if c is None: break
        cls_by_share[i] = c
    for i, c in cls_by_share.items():
        if rank(c) > rank(hw(i)): new_cls[i] = c; stats[f'through route -> {c}'] += 1

    # ---- 5. route numbers
    for i, w in ways.items():
        ref = w['tags'].get('ref')
        if not ref or not w['free'] or i in delete or hw(i).startswith('motorway'): continue
        want = max((REF_MIN.get(r.split()[0], '') for r in ref.split(';')), key=rank, default='')
        if want and rank(want) > rank(hw(i)) and hw(i) in UPGRADE + ('service',):
            new_cls[i] = want; stats[f'route number -> {want}'] += 1

    # ---- write
    changed = {i for i in new_cls if new_cls[i] != ways[i]['tags']['highway']} | reverse | fixme
    changed -= delete
    used = Counter(n for i, w in ways.items() if i not in delete for n in set(w['ids']))
    other = Counter(n for (n,) in db.execute('''SELECT wn.node_id FROM way_nodes wn JOIN ways w ON w.id = wn.way_id
                                                 WHERE w.visible = 1 AND w.tags NOT LIKE '%"highway"%' '''))
    nv = dict(db.execute('SELECT id, version FROM nodes WHERE visible = 1'))
    ntag = {i for (i,) in db.execute("SELECT id FROM nodes WHERE visible = 1 AND tags IS NOT NULL AND tags != '{}' AND tags != ''")}
    dead_nodes = {n for i in delete for n in ways[i]['ids'] if not used[n] and not other[n] and n not in ntag}
    tag = lambda t: ''.join(f'<tag k={quoteattr(k)} v={quoteattr(str(v))}/>' for k, v in t.items())
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/road_network.py">\n<modify>\n')
        for i in sorted(changed):
            w = ways[i]; t = dict(w['tags'])
            t['highway'] = hw(i)
            if i in fixme: t['fixme'] = 'direction unknown'
            ids = w['ids'][::-1] if i in reverse else w['ids']
            f.write(f'<way id="{i}" version="{w["version"]}">' + ''.join(f'<nd ref="{n}"/>' for n in ids) + tag(t) + '</way>\n')
        f.write('</modify>\n<delete>\n')
        for i in sorted(delete): f.write(f'<way id="{i}" version="{ways[i]["version"]}"/>\n')
        f.write('</delete>\n<delete if-unused="true">\n')
        for n in sorted(dead_nodes): f.write(f'<node id="{n}" version="{nv[n]}"/>\n')
        f.write('</delete>\n</osmChange>\n')
    print(dict(stats))
    print(f'{len(changed)} ways changed, {len(delete)} deleted ({len(dead_nodes)} nodes)')
    json.dump({'class': {str(k): v for k, v in new_cls.items()}, 'reverse': sorted(reverse), 'delete': sorted(delete), 'fixme': sorted(fixme)},
              open(os.path.splitext(a.out)[0] + '.json', 'w'))


if __name__ == '__main__':
    main()
