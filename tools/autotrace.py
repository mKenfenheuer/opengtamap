#!/usr/bin/env python3
"""Drafts the Leonida map from the poster, for review in the editor.

    python3 tools/autotrace.py [--ocr ocr.jsonl] [--places places.json] [--out FILE] [--merge]

Needs: opencv-python-headless, scikit-image, scipy, shapely, sknw, networkx.

Writes build/autotrace.geojson by default. With --merge it also puts the
draft into data/leonida.geojson: every feature still marked `auto` there
is replaced, and every feature without the mark is kept untouched. The editor
removes the mark from a feature as soon as someone edits or confirms it, so
re-running the tracer never overwrites reviewed work.

This is a draft, not a map. What it does well and badly, so review time goes
where it is needed:

- Coastline, lakes and the urban/rural split come from colour classes and are
  close to right; they are smoothed, so tight harbour shapes lose detail.
- Roads come from the white road colour and, for city streets, rural roads
  and tracks, from pale lines brighter than their surroundings, skeletonised
  into centre lines and smoothed with a spline. Railways come from their dark
  purple, buildings from the blue footprints in the city blocks.
  Junctions are shared vertices, roads interrupted by a label are rejoined
  across it, and a road ending next to another is attached to it. A divided
  highway is two lines, one per carriageway. The class comes from the road's
  colour and drawn width, a first guess that confuses wide plazas, car parks
  and runways with roads.
- Text on the poster is found by OCR (Apple Vision, see tools/ocr.swift)
  and masked before anything else, so lettering does not turn into roads.
"""
import argparse, json, math, os, sys
import cv2, numpy as np, networkx as nx, sknw
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from shapely.geometry import LineString, Polygon, Point, mapping

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
# The label-free poster (tools/clean_poster.py) is the better input: roads
# run on under where names were, so nothing needs masking or rejoining there.
CLEAN = os.path.join(ROOT, 'build', 'poster-clean.jpg')
ap.add_argument('--poster', default=CLEAN if os.path.exists(CLEAN) else os.path.join(ROOT, 'source', 'Leonida_Map_Poster_Printable.jpg'))
ap.add_argument('--ocr', default=None, help='OCR boxes to mask; only needed on the original poster')
ap.add_argument('--places', default=os.path.join(ROOT, 'tools', 'places.json'))
ap.add_argument('--out', default=os.path.join(ROOT, 'build', 'autotrace.geojson'))
ap.add_argument('--merge', action='store_true')
ap.add_argument('--debug', default=None, help='write mask previews to this folder')
args = ap.parse_args()

crs = json.load(open(os.path.join(ROOT, 'data', 'crs.json')))
D, (CX, CY) = crs['degrees_per_poster_px'], crs['poster_origin_px']
def ll(x, y): return (round((x - CX) * D, 7), round((CY - y) * D, 7))

img = cv2.imread(args.poster)
H, W = img.shape[:2]
print(f'poster {W}x{H}', file=sys.stderr)

# --- what is not geography -------------------------------------------------
# The map frame (the white margin carries grid letters), and the furniture
# inside it: legend, compass rose, state seal, title. Coordinates are poster
# pixels of Leonida_Map_Poster_Printable.jpg.
nonwhite = (img.min(axis=2) < 235).astype(np.uint8)
rows = np.where(nonwhite.mean(axis=1) > 0.9)[0]; cols = np.where(nonwhite.mean(axis=0) > 0.9)[0]
inside = np.zeros((H, W), bool); inside[rows[0] + 8:rows[-1] - 8, cols[0] + 8:cols[-1] - 8] = True
furniture = np.zeros((H, W), np.uint8)
for x0, y0, x1, y1 in [(430, 380, 1365, 1525), (3880, 6840, 5270, 7410)]:
    cv2.rectangle(furniture, (x0, y0), (x1, y1), 1, -1)
for cx, cy, r in [(964, 5540, 250), (4566, 6495, 480)]:
    cv2.circle(furniture, (cx, cy), r, 1, -1)
furniture = furniture.astype(bool) | ~inside

ocr = [json.loads(l) for l in open(args.ocr)] if args.ocr else []
labels = np.zeros((H, W), np.uint8)
boxes = []
for d in ocr:
    p = 0.3 * d['h']
    b = (int(d['x'] - p), int(d['y'] - p), int(d['x'] + d['w'] + p), int(d['y'] + d['h'] + p))
    boxes.append(b); cv2.rectangle(labels, b[:2], b[2:], 1, -1)
labels = labels.astype(bool)
print(f'{len(boxes)} OCR boxes masked', file=sys.stderr)

# --- colour classes ---------------------------------------------------------
smooth = cv2.bilateralFilter(img, 9, 40, 9)
hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
h, s, v = (hsv[..., i].astype(np.int16) for i in range(3))
WATER, LAND, GREEN, URBAN, SAND, ROAD = range(6)
cls = np.full((H, W), LAND, np.uint8)
cls[(h >= 76) & (h <= 92) & (s >= 105) & (v >= 170)] = WATER
cls[(cls == LAND) & (h >= 45) & (h < 80) & (s >= 70)] = GREEN
cls[(cls == LAND) & (h >= 8) & (h <= 40) & (s >= 35) & (v >= 120)] = SAND
cls[(cls == LAND) & (h >= 80) & (h <= 118) & (s < 105) & (v >= 90)] = URBAN
road_px = (s <= 30) & (v >= 212) & (cls != WATER)
cls[road_px] = ROAD
# Text outlines are dark; anything dark that OCR missed is also treated as label.
dark = (v < 80) & (s < 140)
unknown = labels | cv2.dilate(dark.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
cls[furniture] = WATER
fillable = unknown & ~furniture
_, (iy, ix) = ndi.distance_transform_edt(fillable, return_indices=True)
cls = cls[iy, ix]

def smooth_mask(m, sigma, close=0, open_=0):
    m = m.astype(np.uint8)
    if close: m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)))
    if open_: m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_, open_)))
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma) > 0.5

def drop_small(m, min_px):
    lab, n = ndi.label(m)
    if n == 0: return m
    sizes = ndi.sum(m, lab, range(n + 1)); return sizes[lab] >= min_px

features = []
fid = [0]
def add(cls_name, geom, **props):
    fid[0] += 1
    features.append({'type': 'Feature', 'properties': {'id': f'a{fid[0]:05d}', 'class': cls_name, 'auto': 1, **props},
                     'geometry': mapping(geom)})

def polygons(m, eps, min_area):
    cnts, hier = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outers, holes = [], []
    if hier is None: return outers, holes
    for i, c in enumerate(cnts):
        if cv2.contourArea(c) < min_area: continue
        a = cv2.approxPolyDP(c, eps, True)[:, 0, :]
        if len(a) < 3: continue
        (holes if hier[0][i][3] != -1 else outers).append(Polygon([ll(*p) for p in a]).buffer(0))
    return outers, holes

# --- land, water, land use ---------------------------------------------------
water = cls == WATER
land = smooth_mask(drop_small(~water, 250), 2.0)
land_out, lakes = polygons(land, 1.3, 250)
for p in land_out: add('land', p)
for p in lakes:
    if p.area > 0: add('water', p)
print(f'land {len(land_out)}, lakes {len(lakes)}', file=sys.stderr)

for name, mask, sigma, close, open_, min_px, eps in [
    ('wood', cls == GREEN, 3.0, 9, 7, 4000, 2.0),
    ('residential', (cls == URBAN) | (cls == ROAD), 3.0, 11, 9, 6000, 2.0),
    ('beach', cls == SAND, 1.5, 5, 3, 700, 1.5),
]:
    m = smooth_mask(drop_small(mask & land, min_px // 4), sigma, close, open_) & land
    outs, _ = polygons(drop_small(m, min_px), eps, min_px)
    for p in outs: add(name, p)
    print(f'{name} {len(outs)}', file=sys.stderr)

# --- roads, railways, buildings ----------------------------------------------
nearland = cv2.dilate(land.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
# Highways and main roads are pure white. A divided highway is two white
# carriageways about 10 px apart, and each becomes its own line, the way
# OpenStreetMap draws them: merging them into one band looked tidier, but the
# merge succeeds only in places, and the centre line then weaves from one
# carriageway to the other. City streets are a pale blue-grey, too saturated
# for the white test, and are found as lines brighter than the blocks around
# them (white top-hat) in that colour range; rural roads and dirt tracks the
# same way on green.
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
h0, s0, v0 = (cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., i].astype(np.int16) for i in range(3))
def tophat(k): return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
major = road_px & ~labels & ~furniture & nearland
major = cv2.morphologyEx(major.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
major = drop_small(major, 200)
city_street = (s0 <= 65) & (v0 >= 220) & (tophat(15) >= 9) & (h0 >= 85) & (h0 <= 120)
# rural roads: paler and brighter than the green around them (s ~167, v ~166)
rural_road = (h0 >= 55) & (h0 <= 90) & (s0 <= 105) & (v0 >= 195) & (tophat(11) >= 14)
# dirt tracks: one or two pixels wide and faint, so only a narrow top-hat sees them
track = (h0 >= 50) & (h0 <= 95) & (s0 <= 125) & (v0 >= 180) & (tophat(7) >= 8)
street = (city_street | rural_road | track) & ~labels & ~furniture & land
street = cv2.morphologyEx(street.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
street = drop_small(street, 120)
road = major | street

# The poster's grid (columns 1-9, rows A-M) is a faint pale line across the
# whole map, pale enough to pass the road tests. No road runs dead straight
# along one pixel column or row for an eighth of the poster, so whatever does
# is grid; only the lines crossing open country are long enough to find, and
# the grid is regular, so those give the spacing and phase of all of them.
grid_hits = []
raw_white = (road_px | city_street | rural_road | track) & land
for axis, kernel in ((0, (151, 1)), (1, (1, 151))):
    straight = cv2.morphologyEx(raw_white.astype(np.uint8), cv2.MORPH_OPEN, np.ones(kernel, np.uint8))
    hits = np.where(straight.sum(axis=axis) > (H if axis == 0 else W) * 0.12)[0]
    if len(hits) < 2: continue
    gaps = np.diff(np.unique(hits)); gaps = gaps[gaps > 100]
    if not len(gaps): continue
    step = int(round(float(np.min(gaps)))); phase = int(np.median(hits % step))
    for i in range(phase, W if axis == 0 else H, step):
        grid_hits.append((axis, i))
        sl = (slice(None), slice(max(0, i - 5), i + 6)) if axis == 0 else (slice(max(0, i - 5), i + 6), slice(None))
        # only where the line is thin: a real road crossing it keeps its width
        thin = cv2.morphologyEx(raw_white[sl].astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
        road[sl] &= thin
# tiny holes inside a road blob become tiny loops in the skeleton
inv, nh = ndi.label(~road); hs = ndi.sum(~road, inv, range(nh + 1)); road |= (hs[inv] < 40) & (inv > 0)
road = drop_small(road, 120)
print(f'grid lines removed: {len(grid_hits)}', file=sys.stderr)

# Railways: dark purple double lines in the city (hue 112-180 and 0-15), dark
# grey-olive on green, where only "thin and darker than around it" finds them;
# dark shorelines are bluer and far more saturated
# and far more saturated, text outlines were removed with the labels.
blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
rail = (((v0 <= 130) & ((h0 >= 112) | (h0 <= 15)) & (s0 >= 30) & (blackhat >= 15)) |
        ((v0 <= 115) & (s0 <= 140) & (blackhat >= 25) & ~((h0 >= 85) & (h0 <= 105) & (s0 >= 120)))) & ~furniture & nearland
# the two rails and the sleepers between them close into one band
rail = cv2.morphologyEx(rail.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
rail = drop_small(rail, 60)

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
    G = sknw.build_sknw(skeletonize(mask).astype(np.uint16), multi=False)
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

# Where the tracer cannot be trusted it says so instead of guessing:
# - Interchanges. The poster draws ramps and overpasses as overlapping white
#   lanes, and no skeleton can tell which ramp passes over which; what comes out
#   is a web. In a 61 px window an interchange is about 45 % white, a divided
#   highway at most 27 %. Roads are left out there, and the spot becomes a
#   `todo` area to draw by hand.
# - Big labels. The county names hid whole districts, and what is under them in
#   the clean poster is LaMa's invention. Roads stay, but the spot becomes a
#   `todo` area to check against the original.
from shapely.ops import unary_union
density = cv2.boxFilter(road_px.astype(np.float32), -1, (61, 61))
dense = cv2.dilate((density >= 0.33).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
dense = drop_small(dense.astype(bool) & land, 4000)
hand_zones, _ = polygons(dense, 3.0, 4000)
hand_union = unary_union(hand_zones) if hand_zones else None
for z in hand_zones: add('todo', z, note='Interchange: draw the ramps by hand')
big_labels = []
for path in ([os.path.join(ROOT, 'build', 'ocr.jsonl')] if os.path.exists(os.path.join(ROOT, 'build', 'ocr.jsonl')) else []):
    for l in open(path):
        d = json.loads(l)
        if d['h'] >= 85 and 260 < d['x'] < 5520 and 230 < d['y'] < 7650:
            big_labels.append(Polygon([ll(d['x'] - 20, d['y'] - 20), ll(d['x'] + d['w'] + 20, d['y'] - 20),
                                       ll(d['x'] + d['w'] + 20, d['y'] + d['h'] + 20), ll(d['x'] - 20, d['y'] + d['h'] + 20)]))
if big_labels:
    for z in unary_union(big_labels).geoms if unary_union(big_labels).geom_type == 'MultiPolygon' else [unary_union(big_labels)]:
        add('todo', z, note='Under a big label: the clean poster is guessed here, check against the original (E)')
print(f'todo zones: {len(hand_zones)} interchanges, {len(big_labels)} big labels', file=sys.stderr)

def emit(G, classify, clip=None):
    for a, b in G.edges:
        if G.edges[a, b]['len'] < 6: continue
        sp = smooth_line(G.edges[a, b]['p'])
        # 0.25 px keeps curves round while dropping the points a straight needs none of
        line = LineString([ll(*xy) for xy in sp]).simplify(0.25 * D, preserve_topology=False)
        if clip is not None and line.intersects(clip):
            line = line.difference(clip)
        for part in getattr(line, 'geoms', [line]):
            if part.geom_type == 'LineString' and part.length > 3 * D: add(classify(a, b), part)

dist = cv2.distanceTransform(road.astype(np.uint8), cv2.DIST_L2, 5)
G = network(road, 'road')
RANK = ['street', 'secondary', 'primary', 'motorway']
for a, b in G.edges:
    p = G.edges[a, b]['p']
    # junctions balloon the drawn width; measure the middle of the edge only
    n = len(p); core = p[n // 6: n - n // 6] if n > 12 else p
    xs = np.clip(core[:, 0].astype(int), 0, W - 1); ys = np.clip(core[:, 1].astype(int), 0, H - 1)
    w = 2 * float(np.median(dist[ys, xs])); white = float(major[ys, xs].mean())
    # White is the poster's colour for highways and main roads, pale blue-grey
    # for streets; within white, the drawn width separates the kinds. The
    # classes are a first guess for review, not a survey.
    G.edges[a, b]['cls'] = (3 if w >= 6.5 else 2 if w >= 4.5 else 1) if white >= 0.6 else (1 if w >= 7 else 0)
# A short piece between two longer pieces of the same class takes their class:
# that is a road passing through a junction, not a road changing its kind.
for _ in range(2):
    for a, b in G.edges:
        if G.edges[a, b]['len'] > 80: continue
        def longest(n):
            nb = [(G.edges[n, m]['len'], G.edges[n, m]['cls']) for m in G.neighbors(n) if {n, m} != {a, b}]
            return max(nb)[1] if nb else None
        ca, cb = longest(a), longest(b)
        if ca is not None and ca == cb: G.edges[a, b]['cls'] = ca
emit(G, lambda a, b: RANK[G.edges[a, b]['cls']], clip=hand_union)

R = network(rail, 'rail', spur=20, min_total=60)
emit(R, lambda a, b: 'rail')

# Buildings: the blue footprints inside the grey city blocks.
bld = (h0 >= 95) & (h0 <= 110) & (s0 >= 65) & (v0 >= 195) & (v0 <= 245) & land & ~furniture
bld = cv2.morphologyEx(bld.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
def square_off(c):
    """A building outline with straight walls and right angles.

    The blob's minimum-area rectangle gives its main axis. A blob that fills
    most of that rectangle is the rectangle; anything else is redrawn on a
    3 px grid aligned to the axis, which gives an L, a U or a stepped footprint
    with every corner at 90 degrees, like a building traced in OpenStreetMap."""
    rect = cv2.minAreaRect(c)
    area = cv2.contourArea(c); rw, rh = rect[1]
    if rw * rh == 0: return None
    if area / (rw * rh) >= 0.82 or min(rw, rh) < 9:
        return cv2.boxPoints(rect)
    (cx, cy), ang = rect[0], rect[2]
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    pts = cv2.transform(c.astype(np.float32), M)[:, 0, :]
    x0, y0 = pts.min(axis=0) - 6
    G3 = 3.0
    w_, h_ = int((pts[:, 0].max() - x0) / G3) + 4, int((pts[:, 1].max() - y0) / G3) + 4
    hi = np.zeros((int(h_ * G3), int(w_ * G3)), np.uint8)
    cv2.fillPoly(hi, [np.round(pts - [x0, y0]).astype(np.int32)], 1)
    lo = cv2.resize(hi.astype(np.float32), (w_, h_), interpolation=cv2.INTER_AREA) >= 0.5
    cs, _ = cv2.findContours(lo.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs: return cv2.boxPoints(rect)
    q = max(cs, key=cv2.contourArea)[:, 0, :].astype(np.float32)
    # contour pixels are cell centres: push them out to the cell corners
    q = q * G3 + [x0, y0]
    q += (q - q.mean(axis=0)) * (G3 / 2) / (np.abs(q - q.mean(axis=0)) + 1e-6) * (np.abs(q - q.mean(axis=0)) > 0)
    Mi = cv2.invertAffineTransform(M)
    return cv2.transform(q[None], Mi)[0]

nb = 0
cnts, _ = cv2.findContours(bld, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
for c in cnts:
    if cv2.contourArea(c) < 40: continue
    a = square_off(c)
    if a is None or len(a) < 3: continue
    poly = Polygon([ll(*xy) for xy in a]).buffer(0)
    if not poly.is_empty and poly.geom_type == 'Polygon': add('building', poly); nb += 1
print(f'buildings {nb}', file=sys.stderr)
if args.debug:
    os.makedirs(args.debug, exist_ok=True)
    dbg = np.zeros((H, W, 3), np.uint8); dbg[street] = (255, 255, 255); dbg[major] = (0, 200, 255); dbg[rail] = (200, 0, 200)
    cv2.imwrite(os.path.join(args.debug, 'roads.png'), dbg)

# --- place names ---------------------------------------------------------------
if os.path.exists(args.places):
    for p in json.load(open(args.places)):
        add('place', Point(ll(p['x'], p['y'])), name=p['name'], rank=p['rank'])

from collections import Counter
print('features:', dict(Counter(f['properties']['class'] for f in features)), file=sys.stderr)

fc = {'type': 'FeatureCollection', 'features': features}
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(fc, open(args.out, 'w'))
print(f'wrote {args.out}', file=sys.stderr)

if args.merge:
    data_path = os.path.join(ROOT, 'data', 'leonida.geojson')
    data = json.load(open(data_path))
    kept = [f for f in data['features'] if not f['properties'].get('auto')]
    merged = kept + features
    with open(data_path + '.tmp', 'w') as f:
        f.write('{"type": "FeatureCollection", "features": [\n')
        f.write(',\n'.join(json.dumps(ft, separators=(',', ':')) for ft in merged))
        f.write('\n]}\n')
    os.replace(data_path + '.tmp', data_path)
    print(f'merged into {data_path}: kept {len(kept)} reviewed, added {len(features)} draft', file=sys.stderr)

if args.debug:
    os.makedirs(args.debug, exist_ok=True)
    pal = np.array([[223, 211, 170], [224, 238, 242], [120, 190, 120], [200, 190, 200], [150, 220, 245], [255, 255, 255]], np.uint8)
    cv2.imwrite(os.path.join(args.debug, 'classes.jpg'), cv2.resize(pal[cls], (W // 4, H // 4), interpolation=cv2.INTER_NEAREST))
