#!/usr/bin/env python3
"""Counts the faults of a road graph read off the GTA map.

    python3 ml/evaluate.py OUT_DIR [--gt build/ml/gt_port.json] [--draw DIR]

OUT_DIR holds, per test region NAME, NAME_refined.json (ml/refine.py),
NAME_itsc.png and NAME_road.png (the model's masks); the pictures are in
build/ml/gta_test/NAME.png.

Two kinds of count:

Against ground truth (port, the area the editors corrected by hand): every
1 m of road is a sample. A predicted sample with no true road within 4 m is
a false road, a true sample with no predicted road within 4 m a missed road;
both are counted as stretches of at least 8 m. Junctions match within 8 m.

Without ground truth (all regions), from the model's own masks:
  false junction  a meeting of three or more lines where the junction mask
                  is below 30/255: the model itself sees no junction there.
                  This is how overpasses show: two levels joined in one point.
  break           a line end, away from the picture's edge, where the road
                  mask goes on beyond the end: the road continues, the line
                  does not.
"""
import argparse, json, os
from collections import Counter
import cv2, numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = os.path.join(os.path.dirname(HERE), 'build', 'ml', 'gta_test')
PX = 2.0                       # pixels per metre
NAMES = ['port', 'downtown', 'hills', 'cloverleaf']


def samples(lines, step=PX):
    out = []
    for l in lines:
        l = np.asarray(l, float)
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(l, axis=0).T))]
        if d[-1] == 0: continue
        s = np.arange(0, d[-1] + 1e-6, step)
        out.append(np.column_stack([np.interp(s, d, l[:, 0]), np.interp(s, d, l[:, 1])]))
    return np.vstack(out) if out else np.zeros((0, 2))


def ends_and_junctions(lines, snap=1.5):
    """Points where lines end, with how many line ends meet there."""
    pts = np.array([l[k] for l in lines for k in (0, -1)], float)
    if not len(pts): return np.zeros((0, 2)), np.zeros(0, int)
    t = cKDTree(pts); seen = np.zeros(len(pts), bool); P, D = [], []
    for i in range(len(pts)):
        if seen[i]: continue
        g = t.query_ball_point(pts[i], snap); seen[g] = True
        P.append(pts[g].mean(0)); D.append(len(g))
    return np.array(P), np.array(D)


def stretches(mask_bool, min_len):
    """Number of runs of True at least min_len samples long, in sample order per line."""
    n, run = 0, 0
    for v in list(mask_bool) + [False]:
        if v: run += 1
        else:
            if run >= min_len: n += 1
            run = 0
    return n


def mask_continues(road, p, d, size):
    """Does the road mask go on beyond an end p in direction d?"""
    vals = []
    for s in (6, 10, 14, 18):
        q = np.round(p + d * s).astype(int)
        if not (0 <= q[0] < size and 0 <= q[1] < size): return False
        vals.append(road[q[0], q[1]])
    return min(vals) > 100


def blind(name, lines, itsc, road, size):
    P, D = ends_and_junctions(lines)
    fj = []
    for p, k in zip(P, D):
        if k >= 3:
            r, c = np.round(p).astype(int)
            if itsc[max(0, r - 4):r + 5, max(0, c - 4):c + 5].max() < 30: fj.append(p)
    brk = []
    for l in lines:
        l = np.asarray(l, float)
        for a, b in ((0, 1), (-1, -2)):
            p = l[a]
            if min(p.min(), size - 1 - p.max()) < 24: continue
            # an end only if no other line meets it
            k = D[np.argmin(np.hypot(*(P - p).T))]
            if k != 1: continue
            q = l[b] if len(l) > 1 else p
            # direction from a point ~8 px back along the line
            dist = np.hypot(*(l - p).T)
            back = l[np.argmin(np.abs(dist - 8))] if len(l) > 2 else q
            d = p - back; n = np.hypot(*d)
            if n < 1e-6: continue
            if mask_continues(road, p, d / n, size): brk.append(p)
    return fj, brk


def against_truth(lines, gt, size):
    # ground truth: polylines by node id; junctions are nodes shared by 3+ segments
    deg = Counter(); glines = []
    for w in gt:
        ids = [n[0] for n in w['nodes']]
        for a, b in zip(ids[:-1], ids[1:]): deg[a] += 1; deg[b] += 1
        glines.append([[n[1], n[2]] for n in w['nodes']])
    loc = {n[0]: (n[1], n[2]) for w in gt for n in w['nodes']}
    # evaluation area: where the editors worked (changesets after the import), 40 m around it
    edited = samples([[[n[1], n[2]] for n in w['nodes']] for w in gt if w['cs'] != 1])
    area = np.zeros((size, size), np.uint8)
    for p in edited: cv2.circle(area, (int(p[1]), int(p[0])), int(40 * PX), 1, -1)
    inside = lambda pts: area[np.clip(pts[:, 0].astype(int), 0, size - 1), np.clip(pts[:, 1].astype(int), 0, size - 1)] > 0
    G = samples(glines); G = G[inside(G)]
    pr = []
    for l in lines:
        s = samples([l]); s = s[inside(s)] if len(s) else s
        pr.append(s)
    Pall = np.vstack([s for s in pr if len(s)]) if any(len(s) for s in pr) else np.zeros((0, 2))
    tg, tp = cKDTree(G), cKDTree(Pall)
    tol = 4 * PX
    prec = float(np.mean(tg.query(Pall)[0] <= tol)) if len(Pall) else 0
    rec = float(np.mean(tp.query(G)[0] <= tol)) if len(G) else 0
    false_roads = sum(stretches(tg.query(s)[0] > tol, 8) for s in pr if len(s))
    missed = 0
    for gl in glines:
        s = samples([gl])
        if not len(s): continue
        s = s[inside(s)]
        if len(s): missed += stretches(tp.query(s)[0] > tol, 8)
    gj = np.array([loc[n] for n, k in deg.items() if k >= 3])
    gj = gj[inside(gj)] if len(gj) else gj
    P, D = ends_and_junctions(lines)
    pj = P[D >= 3]; pj = pj[inside(pj)] if len(pj) else pj
    jt = 8 * PX
    miss_j = int(np.sum(cKDTree(pj).query(gj)[0] > jt)) if len(pj) and len(gj) else len(gj)
    false_j = int(np.sum(cKDTree(gj).query(pj)[0] > jt)) if len(pj) and len(gj) else len(pj)
    return dict(precision=round(prec, 3), recall=round(rec, 3), false_roads=false_roads, missed_roads=missed,
                false_junctions=false_j, missed_junctions=miss_j, gt_junctions=len(gj))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--gt'); ap.add_argument('--draw')
    a = ap.parse_args()
    total = 0; report = {}
    for name in NAMES:
        f = f'{a.out}/{name}_refined.json'
        if not os.path.exists(f): continue
        lines = [np.asarray(l) for l in json.load(open(f))['lines']]
        itsc = cv2.imread(f'{a.out}/{name}_itsc.png', 0); road = cv2.imread(f'{a.out}/{name}_road.png', 0)
        size = road.shape[0]
        fj, brk = blind(name, lines, itsc, road, size)
        r = {'overpass_junctions': len(fj), 'breaks': len(brk), 'km': round(len(samples(lines)) / 1000, 1)}
        total += len(fj) + len(brk)
        if name == 'port' and a.gt:
            t = against_truth(lines, json.load(open(a.gt)), size); r['truth'] = t
            total += t['false_roads'] + t['missed_roads'] + t['false_junctions'] + t['missed_junctions']
        report[name] = r
        if a.draw:
            v = cv2.imread(f'{TEST}/{name}.png')
            for l in lines: cv2.polylines(v, [np.round(l[:, ::-1]).astype(np.int32)], False, (0, 0, 230), 2, cv2.LINE_AA)
            for p in fj: cv2.circle(v, (int(p[1]), int(p[0])), 9, (255, 0, 255), 3)
            for p in brk: cv2.circle(v, (int(p[1]), int(p[0])), 9, (0, 140, 255), 3)
            os.makedirs(a.draw, exist_ok=True); cv2.imwrite(f'{a.draw}/{name}.jpg', v, [cv2.IMWRITE_JPEG_QUALITY, 85])
    report['faults'] = total
    print(json.dumps(report, indent=1))
