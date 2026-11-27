#!/usr/bin/env python3
"""Points every motorway the models drew in the direction traffic flows.

    python3 ml/motorway_direction.py DB OUT.osc [--draw DIR]

The road model draws lines without a direction, but highway=motorway means
one-way in OSM, so the order of a way's nodes is its direction of travel.
Leonida drives on the right, which fixes the direction of every carriageway
that runs beside its opposite one: the opposite carriageway lies on the left.

1. Strokes: ways that continue one another straight on (turning less
   than 25 degrees) form one carriageway or ramp and share its direction.
2. Pairs: along each stroke, every 10 m, the nearest other motorway within
   60 m that runs parallel (within 25 degrees) counts on its side, left or
   right, weighted by the length of its stroke: the opposite carriageway is
   long, a ramp beside it short. Opposite on the left: the stroke is right;
   on the right: it is turned round.
3. The rest (ramps, single carriageways, short pieces between junctions)
   follow from their neighbours, round after round: where only two
   motorways meet, traffic flows on; at a junction, a way that leaves in
   the direction of an outgoing way is an exit (it starts there), one that
   leaves back along an incoming way is an entry (it ends there).

Only ways still as the import left them (ogm:review, not edited since) are
turned; everything else only lends its direction to its neighbours. Writes
an osmChange that reverses the node order of the ways that run the wrong
way; load it with osm/admin.py apply.
"""
import argparse, json, math, os, sqlite3
from xml.sax.saxutils import quoteattr
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

M = 111320.0
STEP, REACH, PARALLEL = 10.0, 60.0, math.cos(math.radians(25))


def load(path):
    db = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    ways = {}
    for i, v, c, t in db.execute("SELECT id, version, changeset, tags FROM ways WHERE visible = 1 AND tags LIKE '%\"highway\": \"motorway%'"):
        t = json.loads(t)
        if t.get('highway') not in ('motorway', 'motorway_link'): continue
        ways[i] = {'version': v, 'tags': t, 'free': 'ogm:review' in t, 'nodes': [], 'xy': None}
    for w, n, lon, lat in db.execute('''SELECT wn.way_id, wn.node_id, n.lon, n.lat FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id
                                        WHERE wn.way_id IN (SELECT id FROM ways WHERE visible = 1 AND tags LIKE '%"highway": "motorway%')
                                        ORDER BY wn.way_id, wn.seq'''):
        if w in ways: ways[w]['nodes'].append((n, lon * M, lat * M))
    for w in ways.values():
        w['xy'] = np.array([(x, y) for _, x, y in w['nodes']])
        w['ids'] = [n for n, _, _ in w['nodes']]
    return {i: w for i, w in ways.items() if len(w['ids']) >= 2}


def samples(xy, step):
    """Points every `step` metres along a line, with the unit direction there."""
    seg = np.diff(xy, axis=0); ln = np.hypot(seg[:, 0], seg[:, 1]); cum = np.concatenate([[0], np.cumsum(ln)])
    out = []
    for s in np.arange(step / 2, cum[-1], step):
        k = min(np.searchsorted(cum, s, side='right') - 1, len(seg) - 1)
        if ln[k] == 0: continue
        d = seg[k] / ln[k]; p = xy[k] + d * (s - cum[k])
        out.append((p, d))
    return out


def strokes(ways):
    """Chains of ways that continue one another (turning less than 25 degrees,
    each the other's straightest continuation): a carriageway or a ramp.
    Returns [(length, [(way, +1 as drawn / -1 reversed), ...])]."""
    at = defaultdict(list)
    for i, w in ways.items():
        at[w['ids'][0]].append((i, 0)); at[w['ids'][-1]].append((i, 1))

    def away(i, end):
        xy = ways[i]['xy'] if end == 0 else ways[i]['xy'][::-1]
        cum = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
        k = min(np.searchsorted(cum, 30.0), len(xy) - 1)
        v = xy[k] - xy[0]; n = np.hypot(*v)
        return v / n if n else v

    def follow(i, end):
        """The way that continues way i beyond its end `end`, and at which of its ends."""
        node = ways[i]['ids'][0 if end == 0 else -1]
        back = away(i, end)
        best = None
        for j, e in at[node]:
            if j == i: continue
            c = -(back @ away(j, e))                        # straight on: leaving directions opposite
            if c >= math.cos(math.radians(25)) and (best is None or c > best[0]): best = (c, j, e)
        if best is None: return None
        _, j, e = best
        # mutual: i must be j's straightest continuation too
        back_j = away(j, e)
        rival = max((-(back_j @ away(k, f)), k) for k, f in at[node] if k != j)
        return (j, e) if rival[1] == i else None

    used, out = set(), []
    for i in ways:
        if i in used: continue
        used.add(i); seq = [(i, 1)]
        for side in (1, 0):                                  # beyond the last node, then before the first
            cur, cur_end = i, side
            while True:
                nxt = follow(cur, cur_end)
                if nxt is None or nxt[0] in used: break
                j, e = nxt; used.add(j)
                if side == 1: seq.append((j, 1 if e == 0 else -1))
                else: seq.insert(0, (j, 1 if e == 1 else -1))
                cur, cur_end = j, 1 - e
        length = sum(np.hypot(*np.diff(ways[w]['xy'], axis=0).T).sum() for w, _ in seq)
        out.append((length, seq))
    return out, at, away


def pair_votes(ways, strk):
    """Per stroke: metres with a parallel neighbour on the left and on the right,
    each weighted by how long the neighbour's stroke is (carriageways outvote ramps)."""
    sid = {w: k for k, (_, seq) in enumerate(strk) for w, _ in seq}
    pts, dirs, owner = [], [], []
    for i, w in ways.items():
        for p, d in samples(w['xy'], 5.0):
            pts.append(p); dirs.append(d); owner.append(sid[i])
    pts, dirs, owner = np.array(pts), np.array(dirs), np.array(owner)
    tree = cKDTree(pts)
    votes = []
    for k, (length, seq) in enumerate(strk):
        left = right = 0.0
        for w, sgn in seq:
            xy = ways[w]['xy'] if sgn == 1 else ways[w]['xy'][::-1]
            for p, d in samples(xy, STEP):
                idx = [j for j in tree.query_ball_point(p, REACH) if owner[j] != k and abs(dirs[j] @ d) >= PARALLEL]
                idx = [j for j in idx if np.hypot(*(pts[j] - p)) >= 3]      # touching: a junction, not a neighbour
                if not idx: continue
                j = min(idx, key=lambda j: np.hypot(*(pts[j] - p)))
                q = pts[j] - p
                wgt = min(strk[owner[j]][0], 3000.0)
                if d[0] * q[1] - d[1] * q[0] > 0: left += wgt
                else: right += wgt
        votes.append((left, right))
    return votes


def solve(ways, strk, votes, at, away):
    """way id -> +1 (as drawn) or -1 (reverse), for the ways that can be told."""
    ori = {}
    def set_stroke(k, s):
        for w, sgn in strk[k][1]:
            if ways[w]['free']: ori[w] = s * sgn
            else: ori.setdefault(w, 1)
    decided = set()
    for k, (length, seq) in enumerate(strk):
        hand = [sgn for w, sgn in seq if not ways[w]['free']]
        if hand:                                             # mapped by hand: its direction is taken as right
            set_stroke(k, 1 if sum(hand) >= 0 else -1); decided.add(k); continue
        l, r = votes[k]
        if l + r > 0 and max(l, r) >= 2 * min(l, r):
            set_stroke(k, 1 if l > r else -1); decided.add(k)

    def starts(i, end):
        return (end == 0) == (ori[i] == 1)

    changed = True
    while changed:
        changed = False
        for k, (length, seq) in enumerate(strk):
            if k in decided: continue
            # the stroke's two ends: (way, end) at its start and at its finish, in stroke direction
            (w0, s0), (w1, s1) = seq[0], seq[-1]
            for w, end, stroke_end in ((w0, 0 if s0 == 1 else 1, 0), (w1, 1 if s1 == 1 else 0, 1)):
                here = [(j, e) for j, e in at[ways[w]['ids'][0 if end == 0 else -1]] if j != w]
                known = [(j, e) for j, e in here if j in ori]
                if not known: continue
                if len(here) == 1:
                    j, e = known[0]; w_starts = not starts(j, e)
                else:
                    a = away(w, end)
                    best = max(known, key=lambda je: a @ away(*je))
                    w_starts = starts(*best)                 # beside an outgoing way: an exit; beside an incoming one: an entry
                # the stroke runs forwards if it starts at its own start
                forward = w_starts == (stroke_end == 0)
                set_stroke(k, 1 if forward else -1); decided.add(k); changed = True
                break
    return ori


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('out')
    a = ap.parse_args()
    ways = load(a.db)
    strk, at, away = strokes(ways)
    votes = pair_votes(ways, strk)
    ori = solve(ways, strk, votes, at, away)
    print(f'{len(strk)} strokes, {sum(1 for l, _ in strk if l >= 1000)} of them 1 km or longer')
    free = [i for i, w in ways.items() if w['free']]
    flip = sorted(i for i in free if ori.get(i) == -1)
    unknown = [i for i in free if i not in ori]
    print(f'{len(ways)} motorway ways, {len(free)} as imported: {len(flip)} to turn round, '
          f'{len(free) - len(flip) - len(unknown)} right already, {len(unknown)} undecided')
    db = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/motorway_direction.py">\n<modify>\n')
        for i in flip:
            w = ways[i]
            tags = ''.join(f'<tag k={quoteattr(k)} v={quoteattr(str(v))}/>' for k, v in w['tags'].items())
            f.write(f'<way id="{i}" version="{w["version"]}">' + ''.join(f'<nd ref="{n}"/>' for n in w['ids'][::-1]) + tags + '</way>\n')
        f.write('</modify>\n</osmChange>\n')
    json.dump({'flip': flip, 'unknown': unknown, 'ori': {str(k): v for k, v in ori.items()}}, open(os.path.splitext(a.out)[0] + '.json', 'w'))


if __name__ == '__main__':
    main()
