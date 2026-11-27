#!/usr/bin/env python3
"""Runways and airport grounds from the Yanis community map.

    python3 ml/aeroways.py DB DATA_DIR OUT.osc

DATA_DIR is ml/height_data.py's output: yanis.png is the Yanis V18 map at
2 m per pixel. It draws runways as white bars on the airports' grey
(204, 204, 204) ground. White wider than 22 m (an opening removes every
road) that forms a bar at least 400 m long and 20 to 100 m wide is a
runway: aeroway=runway along its middle, with its width and a ref from its
heading ("09/27"). The airport's grey around runways, closed over gaps and
holes, becomes an aeroway=aerodrome area, named as most GTADB addresses
within 1 km name it ("Allied Air Hangar, Vice City International Airport"),
else after the map's label (--labels, ml/yanis_labels.py) or a GTADB
airport there.

The road model drew bits of road on the runway markings, and one runway as
a road: roads still as the models drew them (ogm:review) that lie on a
runway for 60 % of their length or more go.
"""
import argparse, json, math, os, sqlite3
from collections import Counter
from xml.sax.saxutils import quoteattr

import cv2, numpy as np
from shapely.geometry import LineString, Point, Polygon

M = 111320.0
REVIEW = {'source': 'OpenGTAMap model (Yanis GTA VI Community Map)', 'ogm:review': 'model'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('data'); ap.add_argument('out')
    ap.add_argument('--labels', help="ml/yanis_labels.py's output: the map's own airport names")
    ap.add_argument('--landmarks', default='source/gtadb/map/data/6/landmarks.json')
    a = ap.parse_args()
    g = json.load(open(f'{a.data}/grid.json'))
    X0, Y1, PX = g['X0'], g['Y1'], g['px']
    y = cv2.imread(f'{a.data}/yanis.png').astype(np.int16)
    xy_of = lambda c, r: (X0 + (c + 0.5) * PX, Y1 - (r + 0.5) * PX)

    white = (y.min(2) >= 240).astype(np.uint8)
    k = int(math.ceil(22 / PX)) | 1
    wide = cv2.morphologyEx(white, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(wide, 8)
    bars = []                                              # (end a, end b in metres, width m)
    for i in range(1, n):
        if st[i, 4] * PX * PX < 400 * 20: continue
        pts = np.column_stack(np.where(lab == i))[:, ::-1].astype(float)     # (col, row)
        m0 = pts.mean(0); u = np.linalg.eigh(np.cov((pts - m0).T))[1][:, -1]; v = np.array([-u[1], u[0]])
        s_, t_ = (pts - m0) @ u, (pts - m0) @ v
        # across the bar every 4 px along it: taxiways joining it widen it only where they join
        b = np.floor((s_ - s_.min()) / 4).astype(int)
        ext = np.array([(t_[b == k].max() - t_[b == k].min() + 1) if (b == k).any() else 0 for k in range(b.max() + 1)])
        mid = np.array([np.median(t_[b == k]) if (b == k).any() else 0 for k in range(b.max() + 1)])
        Wd = float(np.median(ext[ext > 0]))
        on = np.where(ext >= 0.5 * Wd)[0]
        if not len(on): continue
        k0, k1 = on.min(), on.max()
        seg = ext[k0:k1 + 1]
        L, W_m = (k1 - k0 + 1) * 4 * PX, Wd * PX
        if L < 150 or not 20 <= W_m <= 100 or ((seg >= 0.6 * Wd) & (seg <= 1.6 * Wd)).mean() < 0.75: continue
        off = float(np.median(mid[k0:k1 + 1]))
        ends = [m0 + (s_.min() + k * 4 + (0 if k == k0 else 4)) * u + off * v for k in (k0, k1)]
        bars.append((np.array(xy_of(*ends[0])), np.array(xy_of(*ends[1])), W_m))
    # pieces of one runway (cut by a crossing taxiway): in line, close together
    merged = True
    while merged:
        merged = False
        for i in range(len(bars)):
            for j in range(i + 1, len(bars)):
                a0, a1, wa = bars[i]; b0, b1, wb = bars[j]
                da = (a1 - a0) / np.hypot(*(a1 - a0)); db_ = (b1 - b0) / np.hypot(*(b1 - b0))
                if abs(da @ db_) < math.cos(math.radians(3)): continue
                nrm = np.array([-da[1], da[0]])
                if max(abs((b0 - a0) @ nrm), abs((b1 - a0) @ nrm)) > 15: continue
                ss = sorted([0, (a1 - a0) @ da, (b0 - a0) @ da, (b1 - a0) @ da])
                sa, sb = sorted([0, (a1 - a0) @ da]), sorted([(b0 - a0) @ da, (b1 - a0) @ da])
                if max(sa[0], sb[0]) - min(sa[1], sb[1]) > 600 or abs(wa - wb) > 0.3 * max(wa, wb): continue
                bars[i] = (a0 + ss[0] * da, a0 + ss[-1] * da, max(wa, wb)); bars.pop(j); merged = True; break
            if merged: break
    runways = []                                           # (line in metres, width m, polygon)
    for e0, e1, W_m in bars:
        if np.hypot(*(e1 - e0)) < 400: continue
        line = LineString([tuple(e0), tuple(e1)])
        runways.append((line, round(W_m), line.buffer(W_m / 2, cap_style=2)))
    print(f'{len(runways)} runways', [(round(l.length), w) for l, w, _ in runways])

    # airport grounds: the grey around runways
    grey = (np.abs(y - 204).max(2) <= 6).astype(np.uint8)
    rw_mask = np.zeros_like(grey)
    for _, _, p in runways:
        cv2.fillPoly(rw_mask, [np.round([((x - X0) / PX - 0.5, (Y1 - yy) / PX - 0.5) for x, yy in p.exterior.coords]).astype(np.int32)], 1)
    # taxiways and service roads cut the grey apart: close over them
    ground = cv2.morphologyEx(grey | rw_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(ground, 8)
    keep = np.unique(lab[(rw_mask > 0) & (lab > 0)])
    fields = []
    for i in keep:
        m = (lab == i).astype(np.uint8)
        x, yy, w, h = st[i, :4]
        sub = m[yy:yy + h, x:x + w]
        sub = cv2.morphologyEx(np.pad(sub, 20), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        cs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        ring = [xy_of(px + x - 20, py + yy - 20) for px, py in c[:, 0]]
        p = Polygon(ring).buffer(0).simplify(4.0)
        if p.geom_type == 'MultiPolygon': p = max(p.geoms, key=lambda q: q.area)
        if p.geom_type == 'Polygon' and p.area > 50000: fields.append(p)
    from shapely.ops import unary_union as _uu
    fields = [q for q in getattr(_uu([f.buffer(50) for f in fields]), 'geoms', [_uu([f.buffer(50) for f in fields])])] if fields else []
    fields = [q.buffer(-50).simplify(4.0) for q in fields]
    fields = [q if q.geom_type == 'Polygon' else max(q.geoms, key=lambda x: x.area) for q in fields if not q.is_empty]
    print(f'{len(fields)} airport grounds', [round(p.area / 1e6, 2) for p in fields])

    db = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
    names = []
    for lat, lon, t in db.execute("SELECT lat, lon, tags FROM nodes WHERE visible = 1 AND tags LIKE '%aerodrome%'"):
        t = json.loads(t)
        if t.get('aeroway') == 'aerodrome' and t.get('name') and re_airport(t['name']) and t['name'] != 'Airfield':
            names.append((lon * M, lat * M, t['name'], 2))
    if os.path.exists(a.landmarks):                       # GTADB's addresses: "Allied Air Hangar, Vice City International Airport"
        for v in json.load(open(a.landmarks)).values():
            if not v[1] or len(v[1]) < 2: continue
            for part in [p_.strip() for p_ in v[0].split(',')]:
                if re_airport(part) and part != 'Airfield': names.append((float(v[1][0]), float(v[1][1]), part, 0))
    if a.labels:
        lab_ = json.load(open(a.labels)); lab_ = lab_['labels'] if isinstance(lab_, dict) else lab_
        for f in lab_:
            # (the real place it stands for is in brackets below the name: not that one)
            if f['score'] >= 0.9 and re_airport(f['text'].title()) and '(' not in f['text'] and ')' not in f['text']:
                names.append((f['x'], f['y'], f['text'].title(), 1))

    # roads drawn on runways
    union = None
    if runways:
        from shapely.ops import unary_union
        union = unary_union([p.buffer(3) for _, _, p in runways])
    dead, nodes, ways = [], {}, {}
    if union is not None:
        for i, v, t in db.execute("SELECT id, version, tags FROM ways WHERE visible = 1 AND tags LIKE '%\"highway\"%' AND tags LIKE '%ogm:review%'"):
            ways[i] = v
        pts = {}
        for w, nd, lon, lat in db.execute('''SELECT wn.way_id, wn.node_id, n.lon, n.lat FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id
                                             JOIN ways w ON w.id = wn.way_id WHERE w.visible = 1 AND w.tags LIKE '%ogm:review%' ORDER BY wn.way_id, wn.seq'''):
            if w in ways: pts.setdefault(w, []).append((nd, lon * M, lat * M))
        for w, p in pts.items():
            if len(p) < 2: continue
            ln = LineString([(x, yy) for _, x, yy in p])
            if ln.length > 0 and ln.intersection(union).length >= 0.6 * ln.length: dead.append(w)
        used = Counter()
        for (w, nd) in db.execute('SELECT wn.way_id, wn.node_id FROM way_nodes wn JOIN ways w ON w.id = wn.way_id WHERE w.visible = 1'):
            if w not in dead: used[nd] += 1
        nv = dict(db.execute('SELECT id, version FROM nodes WHERE visible = 1'))
        tagged = {i for (i,) in db.execute("SELECT id FROM nodes WHERE visible = 1 AND tags IS NOT NULL AND tags NOT IN ('', '{}')")}
        nodes = {nd: nv[nd] for w in dead for nd, _, _ in pts[w] if not used[nd] and nd not in tagged}

    tag = lambda t: ''.join(f'<tag k={quoteattr(k)} v={quoteattr(str(v))}/>' for k, v in t.items())
    out_nodes, out_ways, nid, wid = [], [], -1, -1
    def node(x, yy):
        nonlocal nid
        out_nodes.append(f'<node id="{nid}" version="0" lat="{yy / M:.9f}" lon="{x / M:.9f}"/>'); nid -= 1
        return nid + 1
    for line, width, _ in runways:
        (x0, y0), (x1, y1) = line.coords
        b = (math.degrees(math.atan2(x1 - x0, y1 - y0)) + 360) % 360      # bearing from north
        d1 = round(b / 10) % 36 or 36; d2 = round(((b + 180) % 360) / 10) % 36 or 36
        lo, hi = sorted((d1, d2))
        ids = [node(x0, y0), node(x1, y1)]
        out_ways.append(f'<way id="{wid}" version="0">' + ''.join(f'<nd ref="{i}"/>' for i in ids)
                        + tag({'aeroway': 'runway', 'ref': f'{lo:02d}/{hi:02d}', 'width': str(width), **REVIEW}) + '</way>'); wid -= 1
    for p in fields:
        ring = list(p.exterior.coords)[:-1]
        ids = [node(x, yy) for x, yy in ring]; ids.append(ids[0])
        c = p.representative_point()
        # inside or within 1 km: GTADB's addresses (the name most of them give), then the map's label, then GTADB's airports
        pp = p.buffer(1000)
        votes = Counter((pri, nm) for x, yy, nm, pri in names if pp.contains(Point(x, yy)))
        t = {'aeroway': 'aerodrome'}
        if votes: t['name'] = sorted(votes.items(), key=lambda kv: (kv[0][0], -kv[1]))[0][0][1]
        out_ways.append(f'<way id="{wid}" version="0">' + ''.join(f'<nd ref="{i}"/>' for i in ids) + tag({**t, **REVIEW}) + '</way>'); wid -= 1
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/aeroways.py">\n<create>\n')
        f.write('\n'.join(out_nodes + out_ways)); f.write('\n</create>\n<delete>\n')
        f.write('\n'.join(f'<way id="{w}" version="{ways[w]}"/>' for w in dead)); f.write('\n</delete>\n<delete if-unused="true">\n')
        f.write('\n'.join(f'<node id="{nd}" version="{v}"/>' for nd, v in sorted(nodes.items()))); f.write('\n</delete>\n</osmChange>\n')
    print(f'{len(runways)} runways, {len(fields)} aerodromes; {len(dead)} roads on runways removed ({len(nodes)} nodes)')


def re_airport(name):
    import re
    return re.search(r'\b(Airport|Airfield|Airstrip|Air ?Base|Air Station)\b', name) is not None


if __name__ == '__main__':
    main()
