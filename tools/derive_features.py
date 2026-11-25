#!/usr/bin/env python3
"""Derives roads (centre lines) and simplified buildings from the vectorised map.

    python3 tools/derive_features.py kalaga key-lento     # samples in build/vector-samples

Input is the output of vectorize_gtadb.py: an SVG of flat-colour shapes. Its
shapes are rendered back at 0.25 m/px and every pixel is given the class of
the nearest fill colour (road, highway, building, green, water, sand, ground),
so everything below works on clean areas rather than on the noisy map image.

Roads: the road area's skeleton, as a graph (tools/netlib.py): junctions
are shared nodes, short spurs are pruned, each road between two junctions is a
smooth curve pinned to them, and one that never strays a metre from a straight
line is that straight line. Buildings: each building area's outline, with
every point dropped that lies within 0.8 m of the line through its
neighbours, and replaced by its minimum rectangle when that covers it almost
exactly.
"""
import json, os, subprocess, sys
import cv2, numpy as np
from scipy import ndimage as ndi
from shapely.geometry import LineString, Point, Polygon, mapping

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from netlib import network, smooth_line, consolidate_junctions
from trace_gtadb import clean_polygon, split_overpasses
from vectorize_gtadb import SAMPLES, BUILD

M_PER_DEG = 111320.0
MPPX = 0.25                                    # the SVG is drawn at 2x of 0.5 m/px


def classes_of(fills):
    """Map class of each fill colour, by hue/saturation/value (OpenCV ranges).

    Measured on the samples: plain ground comes in several greys of
    saturation 21-26; roofs start at 33; streets and lanes are cool light greys
    of value 195 and up; highways are warm, unsaturated creams and whites; sand
    is warm and saturated, so it is tested before the highway creams. A
    highway is a cream core (the lanes) between near-white edges; the two are
    told apart, because the edges are what separates an overpass from the
    carriageway below it."""
    out = {}
    for f in fills:
        r, g, b = int(f[1:3], 16), int(f[3:5], 16), int(f[5:7], 16)
        h, s, v = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0].astype(int)
        if 86 <= h <= 106 and s >= 70: k = 'water'
        elif 35 <= h <= 92 and s >= 30: k = 'green'
        elif 8 <= h <= 35 and s >= 45 and v >= 150: k = 'sand'
        elif 18 <= h <= 38 and 15 <= s <= 45 and v >= 175: k = 'highway'
        elif 40 <= h <= 95 and s <= 14 and v >= 205: k = 'hwedge'
        elif 100 <= h <= 135 and s <= 20 and v >= 195: k = 'road'
        elif 95 <= h <= 125 and s >= 32 and 120 <= v <= 236: k = 'building'
        else: k = 'ground'
        out[f] = k
    return out


def derive(key, out_dir, svg_path=None, X0=None, Ytop=None, size=2048, buildings=True, review=True):
    """Roads (and buildings) of one vectorised square. A sample by its key, or
    any square: its SVG, the world position of its top-left corner (m) and
    its size in SVG pixels (0.25 m each). Returns the features."""
    src = os.path.join(BUILD, 'vector-samples')
    if svg_path is None:
        _, title, cx, cy = next(s for s in SAMPLES if s[0] == key)
        svg_path = f'{src}/{key}.svg'; X0, Ytop = cx - size * MPPX / 2, cy + size * MPPX / 2
    svg = open(svg_path).read()
    import re
    fills = sorted(set(re.findall(r'fill="(#[0-9A-Fa-f]{6})"', svg)))
    cls = classes_of(fills)
    ren = f'{out_dir}/{key}.classes.png'
    subprocess.run(['rsvg-convert', '-w', str(size), '-h', str(size), svg_path, '-o', ren], check=True)
    img = cv2.imread(ren)
    pal = np.array([[int(f[5:7], 16), int(f[3:5], 16), int(f[1:3], 16)] for f in fills], np.float32)
    flat = img.reshape(-1, 3).astype(np.float32)
    idx = np.empty(len(flat), np.int32)
    for i in range(0, len(flat), 1 << 19):
        idx[i:i + (1 << 19)] = ((flat[i:i + (1 << 19), None, :] - pal[None]) ** 2).sum(-1).argmin(1)
    idx = idx.reshape(img.shape[:2])
    kind = np.array([cls[f] for f in fills])
    km = kind[idx]
    H, W = km.shape
    def ll(x, y): return (round((X0 + x * MPPX) / M_PER_DEG, 8), round((Ytop - y * MPPX) / M_PER_DEG, 8))
    feats = []
    def add(c, geom): feats.append({'type': 'Feature', 'properties': {'class': c}, 'geometry': mapping(geom)})

    # roads: work at 0.5 m/px, where the network code is tuned
    half = lambda m: cv2.resize(m.astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_AREA) > 0
    def drop(m, n_):
        lab_, k_ = ndi.label(m); sz_ = ndi.sum(m, lab_, range(k_ + 1)); return sz_[lab_] >= n_
    nroads = 0
    def emit_graph(G, cls_name, raw_ok=lambda a, b: False):
        nonlocal nroads
        for a, b in G.edges:
            if G.edges[a, b]['len'] < 6: continue
            p = G.edges[a, b]['p']
            sp = p if raw_ok(a, b) else smooth_line(p)
            d = sp[-1] - sp[0]; L_ = np.linalg.norm(d)
            # only longer roads are straightened: a short arc (a roundabout,
            # a kerb return) is within a metre of its chord and must stay round
            if L_ > 40 and len(sp) > 2:
                off = np.abs((sp[:, 0] - sp[0, 0]) * d[1] - (sp[:, 1] - sp[0, 1]) * d[0]) / L_
                if off.max() * 0.5 < 1.0: sp = np.vstack([sp[0], sp[-1]])
            line = LineString([ll(*(xy * 2 + 0.5)) for xy in sp]).simplify(0.15 / M_PER_DEG, preserve_topology=False)
            if line.length > 0: add(cls_name, line); nroads += 1

    # Linear structures: the elevated railway is drawn in the same blue as
    # the roofs, so colour cannot tell them apart; shape can. A roof-coloured
    # area whose skeleton runs over 120 m at a median width under 18 m, and
    # that touches at least three separate pieces of street, is a
    # viaduct, not a building, provided it is narrow along all its length and
    # barely branched (large buildings have wide parts and branchy skeletons):
    # it becomes a railway line, and streets passing under it are joined
    # across it like under a highway. It never becomes street itself.
    from skimage.morphology import skeletonize as _skel
    import sknw as _sknw
    bmask = half(km == 'building')
    # the viaduct carries its tracks as thin lines inside it: close them in,
    # but no wider than 2.5 m, or the street strips beside it close too and
    # the viaduct merges with the buildings across the street
    bmask = cv2.morphologyEx(bmask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    # Stations and buildings touch the viaduct, so whole components are no
    # use: the wide parts (anything a 36 m disc fits into) are taken out
    # first, and of what is left, long narrow pieces are viaducts.
    wide = cv2.morphologyEx(bmask.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))).astype(bool)
    thin = bmask & ~cv2.dilate(wide.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    linear = np.zeros_like(bmask)
    street_lab, _ = ndi.label(half(km == 'road'))
    lab_b, nb_ = ndi.label(thin)
    for i_, sl_ in enumerate(ndi.find_objects(lab_b), start=1):
        if sl_ is None: continue
        comp_ = np.pad(lab_b[sl_] == i_, 2)
        if comp_.sum() < 200: continue
        sk_ = _skel(comp_)
        L_m = sk_.sum() * 0.5
        if L_m < 120: continue
        # a viaduct crosses streets; a strip of roof colour between buildings
        # stays inside its block
        ring_ = cv2.dilate(comp_.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        if len(set(np.unique(street_lab[sl_][ring_[2:-2, 2:-2]])) - {0}) < 3: continue
        wid = 2 * cv2.distanceTransform(comp_.astype(np.uint8), cv2.DIST_L2, 5)[sk_] * 0.5   # metres
        if np.median(wid) >= 18: continue
        # count branches only after pruning the stubs a ragged edge grows
        g_ = network(comp_, 'viaduct?', spur=20, min_total=0)
        if sum(1 for n_ in g_.nodes if g_.degree(n_) >= 3) > L_m / 40: continue    # branched: a cluster of buildings
        linear[sl_] |= comp_[2:-2, 2:-2]
    if linear.any():
        # a station splits the line into two tracks for a short stretch;
        # closing within the viaduct makes it one band again
        rail_band = cv2.morphologyEx(linear.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))).astype(bool)
        Rg = network(rail_band, 'rail', spur=30, min_total=120)
        consolidate_junctions(Rg, max_len=30)
        emit_graph(Rg, 'rail')
    linear2 = cv2.resize(linear.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)

    # Highways: the cream cores only, with no closing, so the near-white
    # edges keep every band apart from the bands it crosses. A carriageway
    # passing over others is then one unbroken line; the ones below it fall
    # into pieces, which resolve_knots() joins straight through where the
    # continuation is certain, and leaves open where it is not.
    from knots import resolve_knots
    core = drop(half(km == 'highway'), 200)
    # a lane divider inside a carriageway is a small enclosed hole; left open
    # it makes the skeleton run on both sides of it (an oval). Holes under
    # 300 m^2 are filled; the space between two carriageways is far larger,
    # or not enclosed at all.
    inv_, nh_ = ndi.label(~core)
    hsz_ = ndi.sum(~core, inv_, range(nh_ + 1))
    core |= (hsz_[inv_] < 300 / 0.25) & (inv_ > 0)
    Hg = network(core, 'highway', spur=48, min_total=60)
    split_overpasses(Hg)
    resolve_knots(Hg)
    consolidate_junctions(Hg, max_len=16)
    emit_graph(Hg, 'motorway')
    for nd in Hg.nodes:
        if Hg.nodes[nd].get('open_end'):
            o = Hg.nodes[nd]['o']
            feats.append({'type': 'Feature', 'properties': {'class': 'todo', 'note': 'open highway end: finish by hand'},
                          'geometry': mapping(Point(ll(o[1] * 2 + 0.5, o[0] * 2 + 0.5)))})

    # Streets: their own grey; one interrupted by a highway band on top of
    # it is rejoined across the band without a node (an underpass).
    from trace_gtadb import rejoin_under
    street = half(km == 'road')
    street = cv2.morphologyEx(street.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
    # pavement-grey slivers along a highway's edge are not streets: keep a
    # 1.5 m gap to every highway so street ends stop there
    hw_any = half(np.isin(km, ['highway', 'hwedge']))
    street &= ~cv2.dilate(hw_any.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    street = drop(street, 150)
    # dead-end stubs under 24 m are skeleton noise from squares and car parks
    Sg = network(street, 'street', spur=48, min_total=80)
    consolidate_junctions(Sg, max_len=30, width=2 * cv2.distanceTransform(street.astype(np.uint8), cv2.DIST_L2, 5))
    rejoin_under(Sg, hw_any | linear, 160)
    emit_graph(Sg, 'street', raw_ok=lambda a, b: Sg.edges[a, b].get('under', False))

    nb = 0
    if not buildings:
        os.remove(ren)
        return feats
    # buildings: every building fill separately, so neighbours of a different tone stay apart
    parts = []                                       # (polygon, is it its own rectangle?)
    for fi, f in enumerate(fills):
        if cls[f] != 'building': continue
        m = ((idx == fi) & ~linear2).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cnts:
            area = cv2.contourArea(c) * MPPX ** 2
            if area < 15: continue
            # outline strips and specks share the roof colours but are not compact
            if cv2.contourArea(c) / max(1.0, cv2.contourArea(cv2.convexHull(c))) < 0.6: continue
            a = cv2.approxPolyDP(c, 0.35 / MPPX, True)[:, 0, :].astype(float)
            a = clean_polygon(a, MPPX, tol_m=0.8)
            if len(a) < 3: continue
            box = cv2.boxPoints(cv2.minAreaRect(c))
            t_ = np.zeros((H, W), np.uint8)
            x0_, y0_, w_, h_ = cv2.boundingRect(c)
            sub = np.zeros((h_ + 4, w_ + 4), np.uint8); cv2.drawContours(sub, [c - [x0_ - 2, y0_ - 2]], -1, 1, -1)
            tb = np.zeros_like(sub); cv2.fillPoly(tb, [np.round(box - [x0_ - 2, y0_ - 2]).astype(np.int32)], 1)
            if np.logical_and(sub, tb).sum() / max(1, np.logical_or(sub, tb).sum()) >= 0.85: a = box
            poly = Polygon([ll(*(xy + 0.5)) for xy in a]).buffer(0)
            if poly.geom_type == 'Polygon' and not poly.is_empty: parts.append((poly, a is box))
    # A pyramid or hip roof is drawn as triangular faces in different tones,
    # so one house arrives as several parts. A part that is not a rectangle
    # of its own joins the parts it touches, and what they form together is
    # simplified again; rectangular parts (row houses, wings) stay separate.
    from shapely.ops import unary_union
    from shapely.strtree import STRtree
    eps = 0.3 / M_PER_DEG
    polys = [p for p, _ in parts]; rect = [r for _, r in parts]
    tree = STRtree(polys); group = list(range(len(polys)))
    def root(i):
        while group[i] != i: group[i] = group[group[i]]; i = group[i]
        return i
    for i, p in enumerate(polys):
        if rect[i]: continue
        for j in tree.query(p.buffer(eps)):
            if j != i and polys[j].distance(p) <= eps: group[root(j)] = root(i)
    merged = {}
    for i in range(len(polys)): merged.setdefault(root(i), []).append(i)
    for members in merged.values():
        if len(members) == 1:
            add('building', polys[members[0]]); nb += 1; continue
        u = unary_union([polys[i].buffer(eps) for i in members]).buffer(-eps)
        for g in getattr(u, 'geoms', [u]):
            if g.is_empty or g.geom_type != 'Polygon': continue
            mrr = g.minimum_rotated_rectangle
            if g.area / max(mrr.area, 1e-18) >= 0.85: g = mrr
            else: g = g.simplify(0.5 / M_PER_DEG)
            add('building', g); nb += 1
    if not review:
        os.remove(ren)
        return feats
    json.dump({'type': 'FeatureCollection', 'features': feats}, open(f'{out_dir}/{key}.features.geojson', 'w'))

    # review images: vector render with the derived features on top
    base = (cv2.imread(f'{src}/{key}.render.png') * 0.55 + 110).astype(np.uint8)
    srcimg = cv2.resize(cv2.imread(f'{src}/{key}.src.png'), (W, H), interpolation=cv2.INTER_CUBIC)
    def px(c): return np.array([[((a_ * M_PER_DEG) - X0) / MPPX, (Ytop - b_ * M_PER_DEG) / MPPX] for a_, b_ in c], np.int32)
    for f_ in feats:
        g = f_['geometry']; c = f_['properties']['class']
        if g['type'] == 'Polygon' and c == 'paved':
            cv2.polylines(base, [px(g['coordinates'][0])], True, (0, 150, 0), 2, cv2.LINE_AA)
        elif g['type'] == 'Polygon':
            p = px(g['coordinates'][0]); cv2.polylines(base, [p], True, (160, 40, 0), 2, cv2.LINE_AA)
            for q in p: cv2.circle(base, tuple(int(v) for v in q), 3, (0, 0, 230), -1)
        elif g['type'] == 'Point':
            q = px([g['coordinates']])[0]; cv2.circle(base, (int(q[0]), int(q[1])), 14, (0, 140, 255), 4)
        else:
            cv2.polylines(base, [px(g['coordinates'])], False, (40, 0, 220) if c == 'motorway' else (200, 0, 160) if c == 'rail' else (20, 20, 20), 3, cv2.LINE_AA)
    cv2.imwrite(f'{out_dir}/{key}.derived.jpg', base, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(f'{out_dir}/{key}.roads.jpg', np.hstack([srcimg, base]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    os.remove(ren)
    print(f'{key}: {nroads} road lines, {nb} buildings', flush=True)
    return feats


if __name__ == '__main__':
    out = os.path.join(BUILD, 'vector-samples')
    keys = sys.argv[1:]
    for k in keys: derive(k, out)
    with open(f'{out}/roads.html', 'w') as f:
        f.write('<!doctype html><meta charset="utf-8"><title>Derived roads</title><style>body{font:14px system-ui;margin:20px;'
                'background:#1b1d22;color:#ddd}img{width:100%;display:block;margin:6px 0 28px}</style>'
                '<h1>Derived roads</h1><p>Left: original map. Right: derived centre lines on the vector shapes. '
                'Red: highways (one line per carriageway). Black: streets. Orange circles: open highway ends to finish by hand. '
                'Blue: buildings. Open each image in its own tab to zoom.</p>')
        for k in keys:
            title = next(s[1] for s in SAMPLES if s[0] == k)
            f.write(f'<h2>{title}</h2><a href="{k}.roads.jpg"><img src="{k}.roads.jpg"></a>')
    print(f'{out}/roads.html')
