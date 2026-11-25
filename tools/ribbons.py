"""Highway centre lines by ribbon tracking.

A skeleton cannot tell an overpass from a junction: where one carriageway
crosses another the drawn bands merge into one blob, and the blob's skeleton
is a knot of short edges. This module follows each carriageway instead, the
way road trackers do. From a seed in the middle of a clean stretch it steps
along the band, about 1.5 m at a time, and at every step measures the band
across: where the cross-section has the expected width it re-centres on it;
where it is much wider (another band crosses, or a ramp splits off) it keeps
to whichever edge is still continuous, or, if neither is, holds its heading
and curvature and coasts until the band is clean again. A track that runs
into an earlier track at a shallow angle (a ramp joining or leaving the
carriageway) ends there in a junction; one that meets an earlier track at a
steep angle passes it without a node, because that is a bridge.

track_ribbons(R) returns the same graph form as netlib.network(): nodes carry
'o' as (row, col), edges carry 'p' as (x, y) points and 'len'.
"""
import math, sys
import numpy as np, networkx as nx, sknw
from skimage.morphology import skeletonize
from netlib import length

_DEBUG = None
def _perp(d): return np.array([-d[1], d[0]])
def _rot(d, a):
    c, s = math.cos(a), math.sin(a); return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
def _heading(d): return math.atan2(d[1], d[0])
def _wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi

def track_ribbons(R, A=None, step=3.0, max_coast=400, merge_angle=32, min_track=36, log='highway'):
    """R: the band cores to follow (each carriageway apart from its neighbours).
    A: everything that is still highway, cores and edges; where R has a gap
    but A does not (a band washed out under a crossing) the track coasts
    instead of ending."""
    if A is None: A = R
    H, W = R.shape
    owner = np.zeros((H, W), np.int32)               # painted finished tracks (id + 1)
    def inside(q): return 0 <= q[0] < W - 1 and 0 <= q[1] < H - 1
    def at(img, q): return img[int(round(q[1])), int(round(q[0]))]

    def profile(q, n, half, M=None):
        ts = np.arange(-half, half + 0.25, 0.5)
        xs = np.clip(np.round(q[0] + ts * n[0]).astype(int), 0, W - 1)
        ys = np.clip(np.round(q[1] + ts * n[1]).astype(int), 0, H - 1)
        v = (R if M is None else M)[ys, xs]
        i0 = len(ts) // 2
        if not v[i0]:
            near = [i for i in range(max(0, i0 - 4), min(len(v), i0 + 5)) if v[i]]
            if not near: return None
            i0 = min(near, key=lambda i: abs(i - len(ts) // 2))
        a = i0
        while a > 0 and v[a - 1]: a -= 1
        b = i0
        while b < len(v) - 1 and v[b + 1]: b += 1
        return ts[a] - 0.25, ts[b] + 0.25, a == 0 or b == len(v) - 1

    tracks, ends, widths, touch_at = [], [], [], []   # ends: per track [start_join, end_join]

    def continues(q, d, k, w, wa, o):
        """Whether the band reappears ahead, clear of track o: then a
        shallow meeting with o is a crossing, not a merge."""
        hits = 0; p_, d_ = q.copy(), d.copy()
        for i in range(int(8 * max(w, wa or 0, 8) / step)):
            d_ = _rot(d_, k); p_ = p_ + step * d_
            if not inside(p_): break
            if i * step < 2 * max(w, wa or 0, 8) or at(owner, p_) == o: continue
            n_ = _perp(d_)
            for M_, w_ in ((R, w), (A, wa)):
                if not w_: continue
                pr_ = profile(p_, n_, max(1.8 * w_, w_ / 2 + 24), M_)
                if pr_ and not pr_[2] and 0.7 * w_ <= pr_[1] - pr_[0] <= 1.35 * w_ and abs(pr_[0] + pr_[1]) / 2 <= max(3.0, 0.3 * w_):
                    hits += 1; break
            if hits >= 3: return True
        return False

    def clean_centre(q, n, w, wa):
        """Offset of a clean cross-section of the band at q, or None."""
        for M_, w_ in ((R, w), (A, wa)):
            if not w_: continue
            pr_ = profile(q, n, max(1.8 * w_, w_ / 2 + 24), M_)
            if pr_ and not pr_[2] and 0.75 * w_ <= pr_[1] - pr_[0] <= 1.3 * w_:
                return (pr_[0] + pr_[1]) / 2
        return None

    def passes_through(T, q, d, w, wT):
        """Whether track T goes from one side of the line (q, d) to the other."""
        near = T[np.linalg.norm(T - q, axis=1) < 3 * max(w, wT, 8)]
        if len(near) < 2: return False
        s_ = d[0] * (near[:, 1] - q[1]) - d[1] * (near[:, 0] - q[0])
        m = max(3.0, 0.5 * w)
        return s_.min() < -m and s_.max() > m

    def run(p, d, w, wa, tid, start):
        """Follows the band from p along d. Returns points and how it ended:
        ('join', track, point) or ('end', None, None)."""
        pts = [p.copy()]; good = [True]; gp = [p.copy()]; k = 0.0
        touches = []; decided = set()
        ea, eb = -w / 2, w / 2; coast = gap = 0.0; travelled = 0.0; reacq = 0
        def fit_dir(P, ref):
            P = np.asarray(P); c0 = P.mean(0); _, _, vt = np.linalg.svd(P - c0); u = vt[0]
            return u if np.dot(u, ref) >= 0 else -u
        while True:
            d = _rot(d, k)
            q = p + step * d
            if not inside(q): break
            n = _perp(d)
            pr = profile(q, n, max(1.8 * w, w / 2 + 24))
            # what the cross-section says: 'good' (clean, the expected width,
            # about centred), 'edge' (wider, but one edge is still where it
            # was), or nothing usable
            cand = None
            if pr:
                ta, tb, open_ = pr; width = tb - ta; tc = (ta + tb) / 2
                if not open_ and 0.75 * w <= width <= 1.3 * w and abs(tc) <= max(3.0, 0.25 * w):
                    cand = 'good'
                elif coast == 0 and (width > 1.3 * w or open_):
                    # another band crosses or a ramp splits off: keep to the
                    # edge that has not moved
                    if abs(ta - ea) < 1.5 and abs(tb - eb) >= 2.0: tc = ta + w / 2; cand = 'edge'
                    elif abs(tb - eb) < 1.5 and abs(ta - ea) >= 2.0: tc = tb - w / 2; cand = 'edge'
            if cand is None and wa:
                # no clean core here (a ramp the vectoriser drew all white):
                # the whole band, edges included, if it stands on its own
                pa = profile(q, n, max(1.8 * wa, wa / 2 + 24), A)
                if pa and not pa[2]:
                    width_a = pa[1] - pa[0]; tca = (pa[0] + pa[1]) / 2
                    if 0.75 * wa <= width_a <= 1.3 * wa and abs(tca) <= max(3.0, 0.25 * wa):
                        cand = 'band'; tc = tca; ta, tb = pa[0], pa[1]; width = w
            # after coasting the band must look clean three steps running
            # before it steers again; one lucky reading inside a crossing
            # must not pull the track sideways
            if cand and coast > 0:
                # and run the same way: the centres a little further on must
                # not drift sideways (a band crossing at an angle would)
                cs = [clean_centre(q + t_ * d, n, w, wa) for t_ in (4.0, 8.0)]
                if None in cs or abs(cs[1] - tc) / 8.0 > math.tan(math.radians(10)):
                    reacq = 0
                else:
                    reacq += 1
                status = cand if reacq >= 3 else 'coast'
            elif cand:
                status = cand
            else:
                status = 'gap' if pr is None else 'coast'; reacq = 0
            if status == 'band': status = 'good'; ta, tb = tc - w / 2, tc + w / 2
            if status in ('good', 'edge'):
                q = q + float(np.clip(0.5 * tc, -0.8, 0.8)) * n
                if status == 'good':
                    w = 0.92 * w + 0.08 * width
                ea, eb = ta - tc, tb - tc
                coast = gap = 0.0; reacq = 0
            else:
                coast += step
                k *= 0.985
                gap = gap + step if not at(A, q) else 0.0
            if _DEBUG is not None and np.linalg.norm(q - _DEBUG) < 60: print('dbg', tid, q.round(1), status, round(w, 1), pr and (round(pr[0], 1), round(pr[1], 1), pr[2]), 'coast', coast, 'gap', gap, round(k, 3), file=sys.stderr)
            # a confident track crosses a strip of ground between two bands
            # it passes under; a new one stops at the first
            if gap > (32 if len(gp) > 15 else 8) or coast > (max_coast if abs(k) < 0.006 else 100): break
            travelled += step
            # heading and turn rate from line fits over the last good stretch,
            # long enough that re-centring jitter does not read as a bend
            if status in ('good', 'edge'):
                gp.append(q)
                if len(gp) >= 6:
                    du = fit_dir(gp[-10:], d)
                    if len(gp) >= 20:
                        h1 = _heading(fit_dir(gp[-20:-10], d)); h2 = _heading(du)
                        k = float(np.clip(_wrap(h2 - h1) / 10, -0.06, 0.06))
                    d = _rot(du, k * 5)              # the fit lags half its window behind
            pts.append(q); good.append(status in ('good', 'edge')); p = q
            # a ring closes on its own start
            if travelled > 6 * w and np.linalg.norm(q - start) < 2 * step and tid is not None:
                return pts, good, ('ring', None, None), touches
            # an earlier track. Steep: a bridge. Shallow: the band either ends
            # in it (a ramp running into a carriageway: a junction, and this
            # track ends), or carries on beyond it; then the other track
            # either passes from one side of this one to the other (a
            # shallow bridge) or stays on one side (a ramp branching off this
            # one: a junction, and this track carries on)
            o = at(owner, q)
            decided &= {o}
            if o and travelled > w and o not in decided:
                T = tracks[o - 1]
                j = int(np.argmin(np.linalg.norm(T - q, axis=1)))
                td = T[min(len(T) - 1, j + 2)] - T[max(0, j - 2)]
                ang = abs(math.degrees(_wrap(_heading(d) - _heading(td))))
                ang = min(ang, 180 - ang)
                if ang < merge_angle:
                    ahead = continues(q, d, k, w, wa, o)
                    if not ahead:
                        if good[-1]:
                            # the junction lies where this track would meet
                            # T's centre line, a little further on
                            dist_ = float(np.linalg.norm(T[j] - q))
                            ahead_pt = q + d * min(3 * max(w, widths[o - 1]), dist_ / max(math.tan(math.radians(ang)), 0.25))
                            j = int(np.argmin(np.linalg.norm(T - ahead_pt, axis=1)))
                            if _DEBUG is not None and np.linalg.norm(q - _DEBUG) < 60: print('dbg join', tid, 'onto', o - 1, round(ang), file=sys.stderr)
                            return pts, good, ('join', o - 1, j), touches
                    else:
                        decided.add(o)
                        if not (ang >= 10 and passes_through(T, q, d, w, widths[o - 1])):
                            touches.append((o - 1, j, q.copy()))
                        if _DEBUG is not None and np.linalg.norm(q - _DEBUG) < 60: print('dbg', 'touch' if touches and touches[-1][0] == o - 1 else 'bridge', tid, 'with', o - 1, round(ang), file=sys.stderr)
                else:
                    decided.add(o)
        # drop the coasting tail: the track ends where the band was last seen
        while len(pts) > 1 and not good[-1]: pts.pop(); good.pop()
        return pts, good, ('end', None, None), touches

    # seeds: the middles of the band skeleton's longer edges, longest first
    dt = cv2_distance(R)
    S = sknw.build_sknw(skeletonize(R).astype(np.uint16), multi=True)
    seeds = []
    for a, b, dd in S.edges(data=True):
        pts = dd['pts'][:, ::-1].astype(float)
        if len(pts) < 40: continue
        m = len(pts) // 2
        seg = pts[max(0, m - 8): m + 9]
        c0 = seg.mean(0); _, _, vt = np.linalg.svd(seg - c0)
        w = 2 * float(dt[int(pts[m][1]), int(pts[m][0])])
        if w < 4: continue
        seeds.append((len(pts), pts[m], vt[0], w))
    # wide bands first: the carriageways, then the ramps that join them
    seeds.sort(key=lambda s: -s[3] * min(s[0], 200))
    for _, p0, d0, w0 in seeds:
        if at(owner, p0): continue
        # the seed must sit on a clean cross-section
        pr = profile(p0, _perp(d0), max(1.8 * w0, w0 / 2 + 24))
        if not pr or pr[2]: continue
        ta, tb, _ = pr
        if not 0.6 * w0 <= tb - ta <= 1.4 * w0: continue
        p0 = p0 + (ta + tb) / 2 * _perp(d0); w0 = tb - ta
        pa = profile(p0, _perp(d0), max(1.8 * w0, w0 / 2 + 24), A)
        wa = (pa[1] - pa[0]) if pa and not pa[2] and pa[1] - pa[0] < 2.2 * w0 + 8 else None
        tid = len(tracks)
        f_pts, _, f_end, f_t = run(p0.copy(), d0.copy(), w0, wa, tid, p0)
        if f_end[0] == 'ring':
            b_pts, b_end, b_t = [p0], ('end', None, None), []
        else:
            b_pts, _, b_end, b_t = run(p0.copy(), -d0, w0, wa, tid, p0)
        line = np.array(b_pts[::-1] + f_pts[1:])
        if length(line) < min_track: continue
        # a short piece that joins nothing is a patch of colour, not a road
        if length(line) < 50 and b_end[0] != 'join' and f_end[0] != 'join': continue
        if f_end[0] == 'ring': line = np.vstack([line, line[:1]])
        tracks.append(line); ends.append([b_end, f_end, w0]); widths.append(w0)
        touch_at.append([(int(np.argmin(np.linalg.norm(line - xy, axis=1))), T_, j_) for T_, j_, xy in f_t + b_t])
        # paint it: its band up to half its width, so a ramp running in along
        # its edge is caught, and a separate band beside it stays free
        r = max(2, int(0.5 * w0))
        import cv2
        cv2.polylines(owner, [np.round(line).astype(np.int32)], False, tid + 1, thickness=2 * r + 1)

    # graph: split every track where another one joins it
    splits = {i: set() for i in range(len(tracks))}
    for i, (s_end, e_end, _) in enumerate(ends):
        for e in (s_end, e_end):
            if e[0] == 'join': splits[e[1]].add(e[2])
        for jo, T_, j_ in touch_at[i]:
            splits[T_].add(j_); splits[i].add(jo)
    G = nx.Graph(); nid = {}
    def node(key, xy):
        if key not in nid:
            nid[key] = len(nid); G.add_node(nid[key], o=np.array([xy[1], xy[0]], float))
        return nid[key]
    for i, T in enumerate(tracks):
        s_end, e_end, _ = ends[i]
        cuts = sorted({0, len(T) - 1} | {j for j in splits[i] if 0 < j < len(T) - 1})
        ring = np.allclose(T[0], T[-1])
        touched = {jo: ('t', T_, j_) for jo, T_, j_ in touch_at[i]}
        def key_of(j):
            if j in touched: return touched[j]
            if ring and j in (0, len(T) - 1): return ('t', i, 0)
            if j == 0 and s_end[0] == 'join': return ('t', s_end[1], s_end[2])
            if j == len(T) - 1 and e_end[0] == 'join': return ('t', e_end[1], e_end[2])
            return ('t', i, j)
        for a, b in zip(cuts[:-1], cuts[1:]):
            seg = T[a:b + 1].copy()
            ka, kb = key_of(a), key_of(b)
            if a == 0 and s_end[0] == 'join': seg = np.vstack([tracks[s_end[1]][s_end[2]], seg])
            if b == len(T) - 1 and e_end[0] == 'join': seg = np.vstack([seg, tracks[e_end[1]][e_end[2]]])
            na, nb = node(ka, seg[0]), node(kb, seg[-1])
            if na == nb or G.has_edge(na, nb):
                if len(seg) < 4: continue
                m = len(seg) // 2; nm = node(('m', i, a, b), seg[m])
                G.add_edge(na, nm, p=seg[:m + 1], len=length(seg[:m + 1]))
                G.add_edge(nm, nb, p=seg[m:], len=length(seg[m:]))
            else:
                G.add_edge(na, nb, p=seg, len=length(seg))
    # node widths, for the bridging below
    for i, T in enumerate(tracks):
        for xy in (T[0], T[-1]):
            k_ = ('t', i, 0) if np.allclose(xy, T[0]) else ('t', i, len(T) - 1)
            if k_ in nid: G.nodes[nid[k_]].setdefault('w', widths[i])
    bridge_ends(G, A)
    # resample every edge to one point per pixel, the spacing smooth_line() expects
    for a, b in G.edges:
        p = G.edges[a, b]['p']
        cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if cum[-1] < 1: continue
        t = np.linspace(0, cum[-1], max(2, int(cum[-1]) + 1))
        G.edges[a, b]['p'] = np.column_stack([np.interp(t, cum, p[:, 0]), np.interp(t, cum, p[:, 1])])
    print(f'{log}: {len(tracks)} tracks, {G.number_of_nodes()} nodes, {G.number_of_edges()} edges', file=sys.stderr)
    return G

def _end_state(G, n):
    """Position, outward heading and turn rate (rad/px) at dead end n."""
    (m,) = list(G.neighbors(n)); p = G.edges[m, n]['p']
    xy = np.array(G.nodes[n]['o'][::-1], float)
    if np.linalg.norm(p[0] - xy) < np.linalg.norm(p[-1] - xy): p = p[::-1]
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; L = cum[-1]
    def seg(d0, d1):
        return p[(cum >= L - d1) & (cum <= L - d0)]
    def fit(P, ref):
        if len(P) < 4: return None
        c0 = P.mean(0); _, _, vt = np.linalg.svd(P - c0); u = vt[0]
        return u if np.dot(u, ref) >= 0 else -u
    # the last metres of a dead end are where the band was being lost: the
    # heading comes from a fit 6 to 30 m before the end
    ref = p[-1] - p[max(0, len(p) - 30)]
    if np.linalg.norm(ref) < 1e-6: return p[-1].copy(), None, 0.0
    d = fit(seg(12, 60), ref) if L > 30 else None
    if d is None: d = ref / np.linalg.norm(ref); return p[-1].copy(), d, 0.0
    d_far = fit(seg(60, 108), ref) if L > 90 else None
    k = _wrap(_heading(d) - _heading(d_far)) / 48 if d_far is not None else 0.0
    # carry the fitted heading on to the end itself
    d = _rot(d, k * 36)
    return p[-1].copy(), d, float(np.clip(k, -0.03, 0.03))

def _hermite(a, b, ta, tb, n=40):
    t = np.linspace(0, 1, n)[:, None]
    h00, h10, h01, h11 = 2*t**3 - 3*t**2 + 1, t**3 - 2*t**2 + t, -2*t**3 + 3*t**2, t**3 - t**2
    return h00 * a + h10 * ta + h01 * b + h11 * tb

def bridge_ends(G, A, max_dist=300):
    """Joins dead ends that continue each other across a crossing they pass
    under: each end, carried on along its own heading and curvature, must
    arrive at the other one, and the curve between them must run over
    highway. No node is made; the join is a bridge."""
    H, W = A.shape
    ends = [n for n in G.nodes if G.degree(n) == 1]
    st = {n: _end_state(G, n) for n in ends}
    def miss(a, b):
        p, d, k = st[a]; target = st[b][0]
        L = np.linalg.norm(target - p); best = 1e9; q = p.copy(); dd = d.copy()
        for _ in range(int(L * 1.3 / 2)):
            dd = _rot(dd, 2 * k); q = q + 2 * dd
            best = min(best, float(np.linalg.norm(q - target)))
        return best
    cands = []
    for i, a in enumerate(ends):
        if st[a][1] is None: continue
        for b in ends[i + 1:]:
            if st[b][1] is None: continue
            pa, da, _ = st[a]; pb, db, _ = st[b]
            v = pb - pa; L = float(np.linalg.norm(v))
            if L < 4 or L > max_dist: continue
            if _DEBUG is not None and min(np.linalg.norm(pa - _DEBUG), np.linalg.norm(pb - _DEBUG)) < 30 and L < 200:
                print('dbg cand', pa.round(), da.round(2), pb.round(), db.round(2), round(L), round(float(np.dot(da, v) / L), 2), round(float(np.dot(db, -v) / L), 2), file=sys.stderr)
            if np.dot(da, v) <= 0.5 * L or np.dot(db, -v) <= 0.5 * L: continue   # facing each other
            wa_, wb_ = G.nodes[a].get('w'), G.nodes[b].get('w')
            if wa_ and wb_ and max(wa_, wb_) > 1.7 * min(wa_, wb_): continue
            tol = max(8.0, 0.12 * L)
            ea, eb = miss(a, b), miss(b, a)
            if _DEBUG is not None and min(np.linalg.norm(pa - _DEBUG), np.linalg.norm(pb - _DEBUG)) < 30:
                print('dbg pair', pa.round(), pb.round(), 'L', round(L), 'miss', round(ea, 1), round(eb, 1), 'tol', round(tol, 1), file=sys.stderr)
            if ea > tol or eb > tol: continue
            c = _hermite(pa, pb, da * L, -db * L)
            xs = np.clip(np.round(c[:, 0]).astype(int), 0, W - 1); ys = np.clip(np.round(c[:, 1]).astype(int), 0, H - 1)
            if A[ys, xs].mean() < 0.8: continue
            cands.append((ea + eb + 0.02 * L, a, b, c))
    used = set(); n_ = 0
    for _, a, b, c in sorted(cands, key=lambda x: x[0]):
        if a in used or b in used or nx.has_path(G, a, b) and nx.shortest_path_length(G, a, b) < 3: continue
        used |= {a, b}
        G.add_edge(a, b, p=c, len=length(c), bridge=True); n_ += 1
    print(f'bridged {n_} pairs of ends', file=sys.stderr)

def cv2_distance(R):
    import cv2
    return cv2.distanceTransform(R.astype(np.uint8), cv2.DIST_L2, 5)
