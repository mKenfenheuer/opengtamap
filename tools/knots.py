"""Resolves interchange knots in a highway graph (pixel coordinates, 0.5 m/px).

Where several carriageways cross at different levels, the lower ones are cut
into fragments by the bands above them, and the skeleton ends up as a cluster
of junctions and short pieces. resolve_knots() finds such clusters (three or
more junctions within ~15 m of each other, plus the fragments that only
connect them), and for every line leaving the cluster looks for the line on
the far side that continues it: within 12 degrees of the same direction
(measured over ~30 m) and within a lateral offset that grows with the gap.
Pairs are joined by a smooth curve with no shared node, which is an overpass.
Lines without a certain partner are left as open ends (node attribute
open_end) for a person to finish in the editor; nothing is guessed.
"""
import math, numpy as np, networkx as nx
from scipy.spatial import cKDTree

def length(p): return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))

def resolve_knots(G, radius=30, max_lateral=10, min_nodes=3, max_gap=150):
    pos = lambda n: np.array(G.nodes[n]['o'][::-1], float)
    junc = [n for n in G.nodes if G.degree(n) >= 3]
    if not junc: return 0
    P = np.array([pos(n) for n in junc]); tree = cKDTree(P)
    U = nx.Graph(); U.add_nodes_from(range(len(junc)))
    for i, j in tree.query_pairs(radius): U.add_edge(i, j)
    # short edges between junctions also bind them into one knot
    jset = {n: i for i, n in enumerate(junc)}
    for a, b in G.edges:
        if a in jset and b in jset and G.edges[a, b]['len'] < radius * 1.5: U.add_edge(jset[a], jset[b])
    done = 0
    for comp in nx.connected_components(U):
        nodes = {junc[i] for i in comp}
        if len(nodes) < min_nodes: continue
        # grow the knot by the fragments that only connect knot nodes or end inside it
        changed = True
        while changed:
            changed = False
            for n in list(nodes):
                for m in G.neighbors(n):
                    if m in nodes: continue
                    if G.edges[n, m]['len'] < radius and (G.degree(m) == 1 or all(k in nodes or k == n for k in G.neighbors(m))):
                        nodes.add(m); changed = True
        centre = np.mean([pos(n) for n in nodes], axis=0)
        # edges leaving the knot: the part outside, oriented outwards
        leaving = []
        for n in nodes:
            for m in G.neighbors(n):
                if m in nodes: continue
                p = G.edges[n, m]['p']
                if np.linalg.norm(p[0] - pos(n)) > np.linalg.norm(p[-1] - pos(n)): p = p[::-1]
                k = min(len(p) - 1, 60)                      # direction over ~30 m
                seg = p[:k + 1]
                if len(seg) >= 3:
                    c0 = seg.mean(0); u, s_, vt = np.linalg.svd(seg - c0); d = vt[0]
                    if np.dot(d, seg[-1] - seg[0]) < 0: d = -d
                else:
                    d = p[-1] - p[0]
                d = d / (np.linalg.norm(d) + 1e-9)
                leaving.append(dict(n=n, m=m, p=p, start=p[0], d=d))
        if len(leaving) < 2: continue
        # pair leaving edges that continue each other straight through the knot
        cands = []
        for i in range(len(leaving)):
            for j in range(i + 1, len(leaving)):
                A, B = leaving[i], leaving[j]
                if np.dot(A['d'], B['d']) > -math.cos(math.radians(12)): continue
                v = B['start'] - A['start']; dist = np.linalg.norm(v)
                if dist > max_gap: continue                    # no overpass is that long
                lat = abs(v[0] * A['d'][1] - v[1] * A['d'][0])
                lat2 = abs(-v[0] * B['d'][1] + v[1] * B['d'][0])
                if max(lat, lat2) > max(max_lateral, 0.06 * dist): continue
                if np.dot(v, -A['d']) <= 0: continue                     # B must lie ahead of A
                cands.append((max(lat, lat2) + 20 * (1 + np.dot(A['d'], B['d'])), i, j))
        paired, used = [], set()
        for c, i, j in sorted(cands):
            if i in used or j in used: continue
            used |= {i, j}; paired.append((i, j))
        # rebuild: remove the knot, then add through-lines and attach the rest
        G.remove_nodes_from(nodes)
        through = []
        for i, j in paired:
            A, B = leaving[i], leaving[j]
            a0, b0 = A['start'], B['start']; L = np.linalg.norm(b0 - a0)
            t = np.linspace(0, 1, max(4, int(L / 3)))[:, None]
            h00 = 2 * t**3 - 3 * t**2 + 1; h10 = t**3 - 2 * t**2 + t; h01 = -2 * t**3 + 3 * t**2; h11 = t**3 - t**2
            curve = h00 * a0 + h10 * (-A['d']) * L + h01 * b0 + h11 * (B['d']) * L     # Hermite: leave A backwards, arrive B forwards
            path = np.vstack([A['p'][::-1], curve[1:-1], B['p']])
            G.add_edge(A['m'], B['m'], p=path, len=length(path), through=True)
            through.append(path)
        # unpaired: left as open ends where they leave the knot; nothing is guessed
        for k, A in enumerate(leaving):
            if k in used: continue
            new = max(G.nodes) + 1 if G.number_of_nodes() else 0
            G.add_node(new, o=np.array([A['start'][1], A['start'][0]]), open_end=True)
            G.add_edge(new, A['m'], p=A['p'], len=length(A['p']))
        done += 1
    return done
