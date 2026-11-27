#!/usr/bin/env python3
"""Straightens the road graph SAM-Road reads off a picture.

    python3 ml/refine.py IMG.png GRAPH.json ROAD.png OUT.json [--draw OUT.jpg]

SAM-Road puts a point on the road about every 8 m, each a few pixels off the
middle, so its lines zigzag. Two steps take that out:

1. Every point moves across the road (along the line's normal, at most 6 px)
   to the ridge of the model's road mask, which runs down the road's middle.
2. Each stretch between two junctions (or a junction and an end) is resampled
   every 2 px and smoothed with a Gaussian of 5 px; its ends stay where they
   are, so roads still meet. Then it is simplified to 0.6 px.

Writes {"lines": [[[row, col], ...], ...]}: one polyline per stretch, the
ends of stretches that meet are the same point.
"""
import argparse, json, math
import cv2, numpy as np
import networkx as nx
from scipy.ndimage import gaussian_filter1d, map_coordinates

SNAP, STEP, SIGMA, SIMPLIFY = 6.0, 2.0, 5.0, 0.6


def graph(nodes, edges):
    g = nx.Graph()
    for k, p in enumerate(nodes): g.add_node(k, p=np.asarray(p, float))
    for a, b in edges:
        if a != b: g.add_edge(int(a), int(b))
    g.remove_nodes_from([n for n in list(g) if g.degree(n) == 0])
    return g


def stretches(g):
    """Polylines of node ids between nodes whose degree is not 2; loops too."""
    seen, out = set(), []
    ends = {n for n in g if g.degree(n) != 2}
    for a in ends:
        for b in g[a]:
            if (a, b) in seen: continue
            path = [a, b]; seen.add((a, b)); seen.add((b, a))
            while path[-1] not in ends:
                nxt = [c for c in g[path[-1]] if c != path[-2]]
                if not nxt: break
                c = nxt[0]
                if (path[-1], c) in seen: break
                seen.add((path[-1], c)); seen.add((c, path[-1])); path.append(c)
            out.append(path)
    for comp in nx.connected_components(g):                 # rings without a junction
        if comp & ends: continue
        cyc = [e[0] for e in nx.find_cycle(g.subgraph(comp))]
        out.append(cyc + [cyc[0]])
    return out


def snap(pts, ridge):
    """Moves every inner point across the line to the ridge of the road mask."""
    out = pts.copy()
    offs = np.arange(-SNAP, SNAP + 0.5, 0.5)
    for i in range(1, len(pts) - 1):
        t = pts[i + 1] - pts[i - 1]; L = np.hypot(*t)
        if L < 1e-6: continue
        nrm = np.array([-t[1], t[0]]) / L
        cand = pts[i] + offs[:, None] * nrm
        v = map_coordinates(ridge, cand.T, order=1, mode='nearest')
        v = v - 0.002 * np.abs(offs)                            # stay put when the ridge is flat
        out[i] = cand[int(np.argmax(v))]
    return out


def resample(pts, step):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    if d[-1] < step: return pts
    s = np.linspace(0, d[-1], max(2, int(round(d[-1] / step)) + 1))
    return np.column_stack([np.interp(s, d, pts[:, 0]), np.interp(s, d, pts[:, 1])])


def smooth(pts, closed):
    if len(pts) < 4: return pts
    sig = SIGMA / STEP
    if closed:
        core = pts[:-1]
        sm = np.column_stack([gaussian_filter1d(core[:, k], sig, mode='wrap') for k in (0, 1)])
        return np.vstack([sm, sm[:1]])
    # pin the ends: smooth the offset from the straight line between them
    t = np.linspace(0, 1, len(pts))[:, None]
    base = pts[0] + t * (pts[-1] - pts[0])
    off = pts - base
    pad = int(3 * sig) + 1
    ext = np.vstack([-off[pad:0:-1], off, -off[-2:-pad - 2:-1]])          # odd reflection keeps the ends at 0
    sm = np.column_stack([gaussian_filter1d(ext[:, k], sig) for k in (0, 1)])[pad:pad + len(pts)]
    out = base + sm; out[0], out[-1] = pts[0], pts[-1]
    return out


def dp(pts, tol):
    keep = np.zeros(len(pts), bool); keep[0] = keep[-1] = True; st = [(0, len(pts) - 1)]
    while st:
        a, b = st.pop()
        if b <= a + 1: continue
        d = pts[b] - pts[a]; L = np.hypot(*d); seg = pts[a + 1:b]
        dist = np.hypot(*(seg - pts[a]).T) if L < 1e-9 else np.abs((seg[:, 0] - pts[a, 0]) * d[1] - (seg[:, 1] - pts[a, 1]) * d[0]) / L
        k = int(np.argmax(dist))
        if dist[k] > tol: keep[a + 1 + k] = True; st += [(a, a + 1 + k), (a + 1 + k, b)]
    return pts[keep]


# ---------------------------------------------------------------- topology
# The graph SAM-Road extracts has a few typical faults, all of them at
# junctions. They are repaired on stretches (polylines between junctions and
# ends) before the lines are smoothed:
#   split junction   two junctions closer than 11 m become one
#   spur             a dead end shorter than 12 m off a junction is removed
#   small loop       a stretch from a junction back to it under 20 m is removed
#   overpass         motorways and their ramps are cream on the GTA map, and a
#                    street never meets a motorway part-way at grade: a street
#                    joined to a motorway that runs straight through the
#                    junction is cut off; where two roads cross straight
#                    through one point and one of them is a motorway, the
#                    point is split into a crossing without a shared node
#   gap              two dead ends that face each other within 35 m, of the
#                    same kind (motorway or street), are joined; a dead end
#                    whose road surface goes on meets the next line within 20 m

MERGE, SPUR, LOOP, GAP, REACH, ALIGN = 22.0, 24.0, 40.0, 70.0, 40.0, 35.0


def cream_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] >= 15) & (hsv[..., 0] <= 35) & (hsv[..., 1] >= 25) & (hsv[..., 1] <= 110) & (hsv[..., 2] >= 180)
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0


def length(p):
    return float(np.sum(np.hypot(*np.diff(p, axis=0).T))) if len(p) > 1 else 0.0


def on_mask(p, m, upto=None):
    q = resample(np.asarray(p, float), 2.0)
    if upto: q = q[:max(2, int(upto / 2))]
    r = np.clip(np.round(q[:, 0]).astype(int), 0, m.shape[0] - 1); c = np.clip(np.round(q[:, 1]).astype(int), 0, m.shape[1] - 1)
    return float(m[r, c].mean())


def angle(u, v):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))))))


class Net:
    def __init__(self, g):
        self.pos = {n: g.nodes[n]['p'].copy() for n in g}
        self.S = [{'a': p[0], 'b': p[-1], 'pts': np.array([g.nodes[n]['p'] for n in p])} for p in stretches(g)]
        self.next = max(self.pos, default=0) + 1

    def deg(self, n):
        return sum((s['a'] == n) + (s['b'] == n) for s in self.S)

    def at(self, n):
        """(stretch, its points starting at n) for every stretch end at n."""
        out = []
        for s in self.S:
            if s['a'] == n: out.append((s, s['pts']))
            if s['b'] == n: out.append((s, s['pts'][::-1]))
        return out

    def new_node(self, p):
        n = self.next; self.next += 1; self.pos[n] = np.asarray(p, float).copy(); return n

    def fix_ends(self):
        for s in self.S:
            s['pts'][0] = self.pos[s['a']]; s['pts'][-1] = self.pos[s['b']]


def rm(net, s):
    net.S = [t for t in net.S if t is not s]


def has(net, s):
    return any(t is s for t in net.S)


def direction(p, reach=16.0):
    """Direction leaving the first point of p, from the point about `reach` px along."""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    k = int(np.searchsorted(d, min(reach, d[-1])))
    v = p[min(k, len(p) - 1)] - p[0]
    return v / (np.linalg.norm(v) + 1e-9)


def join(net, s, t, n):
    """Merges stretches s and t, which meet at node n, into one."""
    ps = s['pts'] if s['b'] == n else s['pts'][::-1]
    pt = t['pts'] if t['a'] == n else t['pts'][::-1]
    a = s['a'] if s['b'] == n else s['b']; b = t['b'] if t['a'] == n else t['a']
    rm(net, s); rm(net, t)
    net.S.append({'a': a, 'b': b, 'pts': np.vstack([ps, pt[1:]])})


def tidy(net):
    changed = True
    while changed:
        changed = False
        for s in list(net.S):                                   # split junctions
            a, b = s['a'], s['b']
            if a != b and net.deg(a) >= 3 and net.deg(b) >= 3 and length(s['pts']) < MERGE:
                net.pos[a] = (net.pos[a] + net.pos[b]) / 2
                rm(net, s)
                for t in net.S:
                    if t['a'] == b: t['a'] = a
                    if t['b'] == b: t['b'] = a
                net.fix_ends(); changed = True; break
        if changed: continue
        for s in list(net.S):                                   # small loops
            if s['a'] == s['b'] and net.deg(s['a']) >= 3 and length(s['pts']) < LOOP:
                rm(net, s); changed = True; break
        if changed: continue
        for s in list(net.S):                                   # spurs
            da, db = net.deg(s['a']), net.deg(s['b'])
            if ((da == 1 and db >= 3) or (db == 1 and da >= 3)) and length(s['pts']) < SPUR:
                rm(net, s); changed = True; break
        if changed: continue
        for n in list(net.pos):                                 # through nodes
            inc = net.at(n)
            if len(inc) == 2 and inc[0][0] is not inc[1][0]:
                join(net, inc[0][0], inc[1][0], n); changed = True; break


def overpasses(net, cream):
    for n in list(net.pos):
        inc = net.at(n)
        if len(inc) < 3: continue
        info = [(s, p, direction(p), on_mask(p, cream, upto=60) >= 0.6) for s, p in inc]
        pairs = []
        for i in range(len(info)):
            for j in range(i + 1, len(info)):
                if angle(info[i][2], -info[j][2]) < 30: pairs.append((angle(info[i][2], -info[j][2]), i, j))
        pairs.sort()
        used, through = set(), []
        for _, i, j in pairs:
            if i in used or j in used: continue
            used |= {i, j}; through.append((i, j))
        mw = [(i, j) for i, j in through if info[i][3] and info[j][3]]
        if not mw: continue
        keep = set(mw[0])
        for i, j in through[:]:
            if (i, j) == mw[0]: continue
            # a second road straight through the same point: a crossing
            si, sj = info[i][0], info[j][0]
            ni, nj = net.new_node(net.pos[n]), net.new_node(net.pos[n])
            for s, m in ((si, ni), (sj, nj)):
                if s['a'] == n and s['b'] == n: continue
                if s['a'] == n: s['a'] = m
                else: s['b'] = m
            if si is not sj:
                ps = si['pts'] if si['b'] == ni else si['pts'][::-1]
                pt = sj['pts'] if sj['a'] == nj else sj['pts'][::-1]
                a = si['a'] if si['b'] == ni else si['b']; b = sj['b'] if sj['a'] == nj else sj['a']
                rm(net, si); rm(net, sj)
                net.S.append({'a': a, 'b': b, 'pts': np.vstack([ps, pt[1:]])})
                del net.pos[ni], net.pos[nj]
            keep |= {i, j}
        for k, (s, p, d, is_mw) in enumerate(info):
            if k in keep or is_mw: continue
            # a street ending part-way along a motorway: not connected
            m = net.new_node(p[min(len(p) - 1, 3)])
            if s['a'] == n and has(net, s): s['a'] = m; s['pts'] = s['pts'][3:] if len(s['pts']) > 5 else s['pts']
            elif s['b'] == n and has(net, s): s['b'] = m; s['pts'] = s['pts'][:-3] if len(s['pts']) > 5 else s['pts']
            net.pos[m] = s['pts'][0] if s['a'] == m else s['pts'][-1]
        net.fix_ends()


def gaps(net, road, cream, size):
    from shapely.geometry import LineString, Point
    def ends():
        out = []
        for n in net.pos:
            inc = net.at(n)
            if len(inc) != 1: continue
            s, p = inc[0]
            if min(p[0].min(), size - 1 - p[0].max()) < 16: continue
            out.append((n, s, p, -direction(p), on_mask(p, cream, upto=60) >= 0.6))
        return out
    # dead ends that face each other
    E = ends(); cand = []
    for x in range(len(E)):
        for y in range(x + 1, len(E)):
            n1, s1, p1, d1, m1 = E[x]; n2, s2, p2, d2, m2 = E[y]
            if s1 is s2 or m1 != m2: continue
            v = p2[0] - p1[0]; L = np.linalg.norm(v)
            if L > GAP or L < 1: continue
            if angle(d1, v) < ALIGN and angle(d2, -v) < ALIGN: cand.append((L, x, y))
    done = set()
    for L, x, y in sorted(cand):
        if x in done or y in done: continue
        n1, s1, _, _, _ = E[x]; n2, s2, _, _, _ = E[y]
        if not has(net, s1) or not has(net, s2): continue
        p1 = s1['pts'] if s1['b'] == n1 else s1['pts'][::-1]
        p2 = s2['pts'] if s2['a'] == n2 else s2['pts'][::-1]
        a = s1['a'] if s1['b'] == n1 else s1['b']; b = s2['b'] if s2['a'] == n2 else s2['a']
        rm(net, s1); rm(net, s2)
        net.S.append({'a': a, 'b': b, 'pts': np.vstack([p1, p2])})
        del net.pos[n1], net.pos[n2]; done |= {x, y}
    # dead ends whose road goes on to meet another line
    for n, s, p, d, m in ends():
        if not has(net, s): continue
        ray = LineString([p[0], p[0] + d * REACH])
        best = None
        for t in net.S:
            if t is s or len(t['pts']) < 2: continue
            if (on_mask(t['pts'], cream) >= 0.6) != m: continue
            hit = ray.intersection(LineString(t['pts']))
            if hit.is_empty: continue
            q = np.array(hit.coords[0] if hit.geom_type == 'Point' else hit.geoms[0].coords[0]) if hit.geom_type != 'LineString' else np.array(hit.coords[0])
            dist = np.linalg.norm(q - p[0])
            if best is None or dist < best[0]: best = (dist, t, q)
        if best is None: continue
        dist, t, q = best
        seg = resample(np.array([p[0], q]), 2.0)
        r = np.clip(np.round(seg[:, 0]).astype(int), 0, size - 1); c = np.clip(np.round(seg[:, 1]).astype(int), 0, size - 1)
        if road[r, c].mean() < 60: continue
        # split t at q into two, meeting the extended end
        tl = LineString(t['pts']); k = tl.project(Point(q))
        cum = np.r_[0, np.cumsum(np.hypot(*np.diff(t['pts'], axis=0).T))]
        i = int(np.searchsorted(cum, k))
        if i <= 0 or i >= len(t['pts']): continue
        j = net.new_node(q)
        rm(net, t)
        net.S.append({'a': t['a'], 'b': j, 'pts': np.vstack([t['pts'][:i], q])})
        net.S.append({'a': j, 'b': t['b'], 'pts': np.vstack([q, t['pts'][i:]])})
        if s['a'] == n: s['a'] = j; s['pts'] = np.vstack([q, s['pts']])
        else: s['b'] = j; s['pts'] = np.vstack([s['pts'], q])
        del net.pos[n]


def refine(nodes, edges, road, img=None):
    """nodes [[row, col]], edges [[a, b]], road: the model's road mask (0..255),
    img: the picture (BGR); without it the topology is left as it is."""
    ridge = cv2.GaussianBlur(road.astype(np.float32) / 255, (0, 0), 1.5)
    g = graph(nodes, edges)
    net = Net(g)
    if img is not None:
        cream = cream_mask(img)
        tidy(net); overpasses(net, cream); tidy(net); gaps(net, road, cream, road.shape[0]); tidy(net)
    lines = []
    for s in net.S:
        pts = np.asarray(s['pts'], float)
        if len(pts) < 2 or length(pts) < 2: continue
        closed = s['a'] == s['b'] and len(pts) > 2
        pts = snap(pts, ridge)
        pts = smooth(resample(pts, STEP), closed)
        lines.append(dp(pts, SIMPLIFY))
    return lines


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('img'); ap.add_argument('graph'); ap.add_argument('road'); ap.add_argument('out')
    ap.add_argument('--draw')
    a = ap.parse_args()
    d = json.load(open(a.graph))
    lines = refine(d['nodes'], d['edges'], cv2.imread(a.road, cv2.IMREAD_GRAYSCALE), cv2.imread(a.img))
    json.dump({'lines': [l.round(2).tolist() for l in lines]}, open(a.out, 'w'))
    if a.draw:
        v = cv2.imread(a.img)
        for l in lines:
            cv2.polylines(v, [np.round(l[:, ::-1]).astype(np.int32)], False, (0, 0, 230), 2, cv2.LINE_AA)
        cv2.imwrite(a.draw, v, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(len(lines), 'lines,', sum(len(l) for l in lines), 'points')
