"""Line-network helpers shared by the map tracers.

network() turns a binary line mask into a graph: junctions are nodes, the
lines between them are edges with their pixel paths. It prunes skeleton spurs,
rejoins short breaks between dead ends that face each other, and attaches dead
ends that stop just short of another line. smooth_line() turns an edge's pixel
path into a smooth curve pinned to its two junctions.
"""
import math, sys
import numpy as np, networkx as nx, sknw
from skimage.morphology import skeletonize
from scipy.interpolate import splprep, splev
from scipy.spatial import cKDTree

def length(p): return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))

def smooth_line(p):
    """A smoothing spline through the skeleton pixels, pinned to both junctions.

    Skeleton pixels zig-zag by a pixel at every step, and near a junction they
    bend towards its centre. The spline is fitted to the inner pixels only and
    may deviate from them by about a pixel on average, which removes the
    stair-steps and keeps the road where it is drawn; the exact junction
    points are then put back at both ends so the network stays connected."""
    ends = p[0], p[-1]
    q = p[1:-1]
    if len(q) < 2:                     # a straight join across a gap
        return np.vstack([ends[0], ends[1]])
    trim = min(6, max(0, (len(q) - 8) // 4))
    if trim: q = q[trim:-trim]
    q = q[np.r_[True, np.any(np.diff(q, axis=0) != 0, axis=1)]]  # no repeated points
    if len(q) < 6:
        return np.vstack([ends[0], ends[1]]) if len(q) < 2 else np.vstack([ends[0], q, ends[1]])
    try:
        tck, _ = splprep([q[:, 0], q[:, 1]], s=len(q) * 1.2, k=3)
        xs, ys = splev(np.linspace(0, 1, max(4, int(length(q) / 4))), tck)
        body = np.column_stack([xs, ys])
    except Exception:
        body = q
    return np.vstack([ends[0], body, ends[1]])

def network(mask, name, spur=26, min_total=70):
    """Skeleton of a line mask as a graph: junctions are nodes, the lines
    between them are edges. Cleans it up and returns the graph."""
    # Two roads between the same two junctions (a lane round a block, a loop)
    # are two edges; a simple graph keeps only one of them, so the skeleton is
    # read as a multigraph and every extra parallel edge (and every self-loop)
    # gets a node at its middle before it goes into the simple graph.
    M = sknw.build_sknw(skeletonize(mask).astype(np.uint16), multi=True)
    G = nx.Graph()
    for n_, d_ in M.nodes(data=True): G.add_node(n_, **d_)
    nxt = max(M.nodes) + 1 if M.number_of_nodes() else 0
    for a_, b_, d_ in M.edges(data=True):
        pts_ = d_['pts']
        if a_ != b_ and not G.has_edge(a_, b_):
            G.add_edge(a_, b_, pts=pts_); continue
        if len(pts_) < 4: continue
        if a_ == b_:                                  # a ring on one node: two cuts
            k1, k2 = len(pts_) // 3, 2 * len(pts_) // 3
            G.add_node(nxt, o=pts_[k1].astype(float)); G.add_node(nxt + 1, o=pts_[k2].astype(float))
            G.add_edge(a_, nxt, pts=pts_[:k1 + 1]); G.add_edge(nxt, nxt + 1, pts=pts_[k1:k2 + 1]); G.add_edge(nxt + 1, b_, pts=pts_[k2:])
            nxt += 2; continue
        k_ = len(pts_) // 2
        G.add_node(nxt, o=pts_[k_].astype(float))
        G.add_edge(a_, nxt, pts=pts_[:k_ + 1]); G.add_edge(nxt, b_, pts=pts_[k_:])
        nxt += 1
    print(f'{name} graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges', file=sys.stderr)
    def node_xy(n): return np.array(G.nodes[n]['o'][::-1], float)  # sknw is (row, col)
    for a, b in list(G.edges):
        pts = G[a][b]['pts'][:, ::-1].astype(float)
        if len(pts) and np.linalg.norm(pts[0] - node_xy(a)) > np.linalg.norm(pts[-1] - node_xy(a)): pts = pts[::-1]
        p = np.vstack([node_xy(a), pts, node_xy(b)]); G.edges[a, b]['p'] = p; G.edges[a, b]['len'] = length(p)
    # prune spurs: short dead ends are skeleton noise from blobs and corners
    for _ in range(3):
        spurs = [(a, b) for a, b in G.edges if (G.degree(a) == 1 or G.degree(b) == 1) and G.edges[a, b]['len'] < spur]
        G.remove_edges_from(spurs); G.remove_nodes_from([n for n in list(G.nodes) if G.degree(n) == 0])
    def oriented(a, n):  # edge (a, n) as points running from a to n
        p = G.edges[a, n]['p']
        return p if np.linalg.norm(p[-1] - node_xy(n)) <= np.linalg.norm(p[0] - node_xy(n)) else p[::-1]
    def merge_degree2():
        for n in [n for n in list(G.nodes) if G.degree(n) == 2]:
            if n not in G or G.degree(n) != 2 or G.has_edge(n, n): continue  # a self-loop also counts 2
            a, b = list(G.neighbors(n))
            if a == b or G.has_edge(a, b): continue
            p = np.vstack([oriented(a, n), oriented(n, b)[1:]])
            G.remove_node(n); G.add_edge(a, b, p=p, len=length(p))
    merge_degree2()
    def end_dir(n):
        (m,) = list(G.neighbors(n)); p = oriented(m, n)
        d = node_xy(n) - p[max(0, len(p) - 16)]; return d / (np.linalg.norm(d) + 1e-9)
    # rejoin breaks: pair dead ends that face each other across a short gap
    ends = [n for n in G.nodes if G.degree(n) == 1]
    if ends:
        pos = np.array([node_xy(n) for n in ends]); tree = cKDTree(pos); cands = []
        for i, a in enumerate(ends):
            da = end_dir(a)
            for j in tree.query_ball_point(pos[i], 40):
                if j <= i: continue
                b = ends[j]; vec = pos[j] - pos[i]; dl = np.linalg.norm(vec)
                if dl < 2: continue
                u = vec / dl
                if np.dot(da, u) > math.cos(math.radians(28)) and np.dot(end_dir(b), -u) > math.cos(math.radians(28)):
                    cands.append((dl, a, b))
        used = set(); joined = 0
        for dl, a, b in sorted(cands):
            if a in used or b in used: continue
            used |= {a, b}; G.add_edge(a, b, p=np.vstack([node_xy(a), node_xy(b)]), len=dl); joined += 1
        print(f'{name}: rejoined {joined} breaks', file=sys.stderr)
    # attach dead ends that stop just short of another line (T-junctions)
    seg = [(p[k][0], p[k][1], a, b) for a, b in G.edges for p in [G.edges[a, b]['p']] for k in range(0, len(p), 3)]
    attached = 0
    if seg:
        tree = cKDTree(np.array([[s_[0], s_[1]] for s_ in seg]))
        for n in [n for n in G.nodes if G.degree(n) == 1]:
            if G.degree(n) != 1: continue
            pn, dn = node_xy(n), end_dir(n); (own,) = list(G.neighbors(n)); best = None
            for j in tree.query_ball_point(pn, 18):
                x, y, a, b = seg[j]
                if {a, b} == {n, own} or not G.has_edge(a, b): continue
                vec = np.array([x, y]) - pn; dl = np.linalg.norm(vec)
                if dl < 1 or np.dot(dn, vec / dl) < 0.3: continue
                if best is None or dl < best[0]: best = (dl, a, b, np.array([x, y]))
            if not best: continue
            _, a, b, xy = best
            p = G.edges[a, b]['p']; k = int(np.argmin(np.linalg.norm(p - xy, axis=1)))
            if k == 0 or k == len(p) - 1: continue
            new = max(G.nodes) + 1; G.add_node(new, o=np.array([xy[1], xy[0]])); G.remove_edge(a, b)
            for u_, v_, q in ((a, new, np.vstack([p[:k], xy])), (new, b, np.vstack([xy, p[k + 1:]])), (n, new, np.vstack([pn, xy]))):
                G.add_edge(u_, v_, p=q, len=length(q))
            attached += 1
    print(f'{name}: attached {attached} dead ends', file=sys.stderr)
    merge_degree2()
    for comp in list(nx.connected_components(G)):       # isolated scraps
        if sum(G.edges[e]['len'] for e in G.subgraph(comp).edges) < min_total: G.remove_nodes_from(comp)
    return G


def consolidate_junctions(G, max_len=30, approach=24, width=None):
    """One junction where roads meet, not several.

    A skeleton turns a crossing of wide roads into two or more junctions
    joined by short stubs, and the through road gets a jog between them.
    Junctions joined by an edge shorter than `max_len` px (or 1.2 times the
    road's width at the junction, given a `width` map) become one node,
    placed where the incoming roads actually meet: the least-squares
    intersection of their straight approaches, each measured from `approach`
    px out to three times that. Every incoming road is cut back to where it
    leaves the old cluster and led straight to the new node."""
    import networkx as nx
    pos = lambda n: np.array(G.nodes[n]['o'][::-1], float)
    def limit(n):
        # on a wide road the skeleton's junction points lie further apart:
        # scale the distance with the road's width there (`width`, px)
        if width is None: return max_len
        y, x = (int(v) for v in G.nodes[n]['o'])
        y = min(max(y, 0), width.shape[0] - 1); x = min(max(x, 0), width.shape[1] - 1)
        return max(max_len, 1.2 * float(width[y, x]))
    # Clusters grow greedily, shortest stub first, and only while every node
    # stays within twice the junction limit of every other. Without that cap a
    # chain of short edges (ramps meeting one after another at an
    # interchange) became one cluster 100 m long, and every road leaving it
    # was led in a straight line to its single new node.
    cand = sorted((G.edges[a, b]['len'], a, b) for a, b in G.edges
                  if a != b and G.degree(a) >= 3 and G.degree(b) >= 3
                  and G.edges[a, b]['len'] < max(limit(a), limit(b)))
    owner, members = {}, {}
    for _, a, b in cand:
        ca, cb = owner.get(a, ('n', a)), owner.get(b, ('n', b))
        if ca == cb: continue
        ma, mb = members.get(ca, {a}), members.get(cb, {b})
        both = ma | mb
        cap = 2 * max(limit(n) for n in both)
        P = np.array([pos(n) for n in both])
        if np.linalg.norm(P[:, None] - P[None], axis=2).max() > cap: continue
        members.pop(ca, None); members.pop(cb, None)
        members[ca] = both
        for n in both: owner[n] = ca
    merged = 0
    for comp in list(members.values()):
        comp = set(comp)
        ext = []                                      # (outside node, path from cluster outward)
        for n in comp:
            for m in list(G.neighbors(n)):
                if m in comp: continue
                p = G.edges[n, m]['p']
                if np.linalg.norm(p[0] - pos(n)) > np.linalg.norm(p[-1] - pos(n)): p = p[::-1]
                ext.append((m, p, dict(G.edges[n, m])))
        if len(ext) < 2: continue
        # least-squares meeting point of the approach lines
        A = np.zeros((2, 2)); bvec = np.zeros(2); centre = np.mean([pos(n) for n in comp], axis=0)
        for _, p, _ in ext:
            seg = p[min(len(p) - 1, approach): min(len(p), approach * 3)]
            if len(seg) < 3: seg = p
            c0 = seg.mean(0); _, _, vt = np.linalg.svd(seg - c0); d = vt[0]
            P = np.eye(2) - np.outer(d, d)
            A += P; bvec += P @ c0
        try:
            x = np.linalg.solve(A + 1e-6 * np.eye(2), bvec + 1e-6 * centre)
        except np.linalg.LinAlgError:
            x = centre
        if np.linalg.norm(x - centre) > max_len: x = centre   # near-parallel roads: keep the centre
        # edges inside the cluster: the short ones are the skeleton's stubs and
        # go; a long one (a loop round a block between two of the merged
        # points) is a road and stays, split at its middle so the two halves
        # do not become a duplicate edge on the new node
        keep_inside = []
        for a_, b_ in G.subgraph(comp).edges:
            p_ = G.edges[a_, b_]['p']
            if G.edges[a_, b_]['len'] >= 3 * max(limit(a_), limit(b_)):
                keep_inside.append(p_)
        G.remove_nodes_from(comp)
        new = max(G.nodes) + 1 if G.number_of_nodes() else 0
        G.add_node(new, o=np.array([x[1], x[0]]))
        for p_ in keep_inside:
            # three pieces, new -> m1 -> m2 -> new, so no two edges share both ends
            k1, k2 = len(p_) // 3, 2 * len(p_) // 3
            m1 = max(G.nodes) + 1; G.add_node(m1, o=np.array([p_[k1][1], p_[k1][0]]))
            m2 = m1 + 1;           G.add_node(m2, o=np.array([p_[k2][1], p_[k2][0]]))
            for u_, v_, q_ in ((new, m1, np.vstack([x, p_[:k1 + 1]])), (m1, m2, p_[k1:k2 + 1]), (m2, new, np.vstack([p_[k2:], x]))):
                G.add_edge(u_, v_, p=q_, len=length(q_))
        for m, p, attrs in ext:
            dist = np.linalg.norm(p - x, axis=1)
            k = int(np.argmax(dist > max_len * 0.6)) if (dist > max_len * 0.6).any() else len(p) - 1
            q = np.vstack([x, p[k:]])
            attrs = {k_: v for k_, v in attrs.items() if k_ not in ('p', 'len')}
            if m == new or G.has_edge(new, m): continue
            G.add_edge(new, m, p=q, len=length(q), **attrs)
        merged += 1
    return merged
