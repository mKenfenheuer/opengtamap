#!/usr/bin/env python3
"""Checks that every training region's labels match its picture.

    python3 ml/audit_regions.py build/ml/miami.pkl build/ml/regions3 --count 300 [--start 0 --seed 121 --min-roads 40] [--draw DIR]

Renders the regions again exactly as make_regions.py did (same seed, same
order), with make_tiles.AUDIT set, so the renderer hands back what it drew as
road. Then, per region:

  unlabelled   centre line of a drawn road with no label within 4 px,
               as stretches of at least 12 px
  undrawn      label edges running where nothing was drawn as road,
               as stretches of at least 12 px
  merged       two label lines on one strip: parallel labels 3..40 px apart
               with only drawn road between them, as stretches of 16 px
  roadlike     ground that looks like road but is no road: paved areas
               (parking lots, squares) narrower than 16 m that run on for
               more than 40 m, i.e. strips a model must take for a street

The saved graph must equal the one built again; a region where it does not
is reported as `mismatch` (then the check does not apply to it).
"""
import argparse, os, pickle, sys
import cv2, numpy as np
from skimage.morphology import skeletonize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_tiles as T
import make_regions as R


def runs(mask_pts, min_len):
    n = r = 0
    for v in list(mask_pts) + [False]:
        if v: r += 1
        else:
            if r >= min_len: n += 1
            r = 0
    return n


def check(img, g, audit):
    size = img.shape[0]
    lab = np.zeros((size, size), np.uint8)
    for p, ns in g.items():
        for q in ns: cv2.line(lab, (p[1], p[0]), (q[1], q[0]), 255, 1)
    # streets: their centre lines must carry a label. Motorway carriageways lie
    # side by side with only a white edge between them, so their masks touch;
    # they are only checked for labels running off them (undrawn)
    road = audit['road'] > 127
    mw = audit['mw'] > 127
    dist_lab = cv2.distanceTransform((lab == 0).astype(np.uint8), cv2.DIST_L2, 5)
    dist_road = cv2.distanceTransform((~(road | mw)).astype(np.uint8), cv2.DIST_L2, 5)
    sk = skeletonize(road)
    # skeleton spurs at road ends and corners are short; count connected bits of
    # unlabelled skeleton at least 12 px long
    border = np.zeros_like(road); border[24:-24, 24:-24] = True                  # a road's centre may lie outside
    bad = (sk & border & (dist_lab > 4) & ~cv2.dilate(mw.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(bad, connectivity=8)
    unl = [(st[i, cv2.CC_STAT_LEFT], st[i, cv2.CC_STAT_TOP], st[i, cv2.CC_STAT_AREA]) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 12]
    und = ((lab > 0) & (dist_road > 2)).astype(np.uint8)
    n2, _, st2, _ = cv2.connectedComponentsWithStats(und, connectivity=8)
    undr = [(st2[i, 0], st2[i, 1], st2[i, 4]) for i in range(1, n2) if st2[i, 4] >= 12]
    # paved strips that look like roads: thin (distance transform max < 8 m half... 16 m wide) and long
    paved = (audit['paved'] > 127) & ~road & ~mw
    n3, cc3, st3, _ = cv2.connectedComponentsWithStats(paved.astype(np.uint8), connectivity=8)
    dt = cv2.distanceTransform(paved.astype(np.uint8), cv2.DIST_L2, 5)
    strips = []
    for i in range(1, n3):
        x, y, w, h, a = st3[i]
        if max(w, h) < 80: continue
        half = dt[y:y + h, x:x + w][cc3[y:y + h, x:x + w] == i].max()
        if half * 2 < 32: strips.append((x, y, a))
    # two lines on one strip: a label point whose nearest other label running
    # alongside (parallel, square across) lies 3..40 px away with nothing but
    # drawn road between them
    surf = road | mw
    P = []; D = []
    for p, ns in g.items():
        for q in ns:
            if p < q:
                a = np.array(p, float); b = np.array(q, float); L = np.linalg.norm(b - a)
                if L < 1: continue
                for t in np.arange(0, L, 4) / L:
                    P.append(a + (b - a) * t); D.append((b - a) / L)
    merged = np.zeros_like(road, dtype=np.uint8)
    if len(P) > 1:
        from scipy.spatial import cKDTree
        P = np.array(P); D = np.array(D); tree = cKDTree(P)
        J = np.array([p for p, ns in g.items() if len(ns) >= 3], float)
        near_j = (cKDTree(J).query(P)[0] < 24) if len(J) else np.zeros(len(P), bool)
        for i, j in tree.query_pairs(40):
            v = P[j] - P[i]; Lv = np.linalg.norm(v)
            if Lv < 6 or abs(np.dot(D[i], D[j])) < 0.9 or abs(np.dot(v / Lv, D[i])) > 0.3: continue
            if near_j[i] or near_j[j]: continue
            seg = P[i] + np.outer(np.linspace(0, 1, max(3, int(Lv))), v)
            r = np.clip(np.round(seg[:, 0]).astype(int), 0, size - 1); c = np.clip(np.round(seg[:, 1]).astype(int), 0, size - 1)
            mid = len(r) // 2
            # road surface all the way, and no other road's label in between
            # (that would be a cross street joining the two)
            if surf[r, c].all() and dist_lab[r[mid], c[mid]] > 4:
                cv2.line(merged, (int(P[i][1]), int(P[i][0])), (int(P[j][1]), int(P[j][0])), 1, 1)
    n4, _, st4, _ = cv2.connectedComponentsWithStats(cv2.dilate(merged, np.ones((5, 5), np.uint8)), connectivity=8)
    mer = [(st4[i, 0], st4[i, 1], st4[i, 4]) for i in range(1, n4) if max(st4[i, 2], st4[i, 3]) >= 16]
    return unl, undr, strips, bad, und, paved, mer, merged


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('pkl'); ap.add_argument('dir')
    ap.add_argument('--count', type=int, default=300); ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--seed', type=int, default=21); ap.add_argument('--min-roads', type=int, default=40)
    ap.add_argument('--draw')
    a = ap.parse_args()
    d = pickle.load(open(a.pkl, 'rb'))
    feats = d['features']; grid = T.index(feats, cell=1024.0)
    rng = np.random.default_rng(a.seed)
    cells = [c for c, v in grid.items() if sum(1 for i in v if feats[i][0] == 'road') >= a.min_roads]
    big = [c for c in cells if sum(1 for i in grid[c] if feats[i][0] == 'road' and feats[i][1].get('highway', '').startswith('motorway')) >= 4]
    order = list(rng.permutation(len(big + big + cells)))
    pool = big + big + cells
    done, used = 0, set()
    tot = dict(regions=0, mismatch=0, unlabelled=0, undrawn=0, roadlike=0, merged=0)
    worst = []
    for k in order:
        if done >= a.count: break
        c = pool[k]
        if c in used: continue
        used.add(c)
        x0, y0 = c[0] * 1024.0, c[1] * 1024.0
        near = set()
        for cx in range(c[0] - 1, c[0] + 2):
            for cy in range(c[1] - 1, c[1] + 2):
                near.update(grid.get((cx, cy), []))
        tf = [feats[i] for i in sorted(near)]
        T.AUDIT = {}
        img, _ = T.render(tf, x0, y0, rng)
        g = R.graph_of(tf, x0, y0)
        if len(g) < 50: continue
        n = a.start + done; done += 1
        saved = pickle.load(open(f'{a.dir}/region_{n}_refine_gt_graph.p', 'rb'))
        tot['regions'] += 1
        if saved != g:
            tot['mismatch'] += 1; continue
        unl, undr, strips, bad, und, paved, mer, merged = check(img, g, T.AUDIT)
        tot['unlabelled'] += len(unl); tot['undrawn'] += len(undr); tot['roadlike'] += len(strips); tot['merged'] += len(mer)
        worst.append((len(mer), len(unl) + len(undr) + len(strips), n, len(unl), len(undr), len(strips)))
        if a.draw and (unl or undr or strips or mer):
            os.makedirs(a.draw, exist_ok=True)
            v = img.copy()
            for p, ns in g.items():
                for q in ns: cv2.line(v, (p[1], p[0]), (q[1], q[0]), (0, 0, 230), 2)
            v[cv2.dilate(bad, np.ones((5, 5), np.uint8)) > 0] = (255, 0, 255)
            v[cv2.dilate(und, np.ones((5, 5), np.uint8)) > 0] = (0, 140, 255)
            for x, y, _ in strips: cv2.circle(v, (int(x), int(y)), 20, (0, 200, 0), 4)
            v[cv2.dilate(merged, np.ones((3, 3), np.uint8)) > 0] = (255, 255, 0)
            cv2.imwrite(f'{a.draw}/region_{n}.jpg', v, [cv2.IMWRITE_JPEG_QUALITY, 85])
    worst.sort(reverse=True)
    print(tot)
    print('worst (merged, other faults, region, unlabelled, undrawn, roadlike):', worst[:8])
