#!/usr/bin/env python3
"""Peaks and street names from GTADB's landmarks.

    python3 ml/gtadb_names.py DB HEIGHT2M.npy GRID.json OUT.osc [--landmarks source/gtadb/map/data/6/landmarks.json]

Peaks: landmarks named Mount ..., ... Hill(s) or ... Ridge become
natural=peak (Mount) or natural=hill, moved to the highest point of the
height map (ml/height_infer.py) within 300 m, with ele= from it. GTADB
writes names in quotes where they come from the community, not the game;
those keep the name and get a note saying so.

Street names: landmark addresses name a street ("Shop, Calderone Ave,
Southside, Vice City"). Roads that continue one another straight on form
strokes (as in ml/motorway_direction.py). For each street with at least two
landmarks, the stroke they sit nearest to (of those with at least 30 % of
them within 60 m that run the way they line up, within 25 degrees) is the
street, with the strokes that continue it on the same line (not parallel
streets); where the landmarks bunch together, only the one stroke; their ways between the outermost landmarks, 150 m
beyond them, get the name, if they have none yet and are still as the
models drew them (ogm:review).
Names a single letter apart ("Mirimar Dr", "Miramar Dr") are one street,
under the more frequent spelling. Everything carries source=GTADB.
"""
import argparse, json, re, sqlite3, sys, os
from collections import Counter, defaultdict
from xml.sax.saxutils import quoteattr

import numpy as np
from shapely.geometry import LineString, Point

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import motorway_direction as MD

M = 111320.0
HILL = re.compile(r'^"?((Mount|Mt\.?)\s.+|.+\s(Hill|Hills|Ridge))"?$')
STREET = re.compile(r"^(?:\d+[A-Z]?\s+)?(.*\b(St|Ave|Blvd|Rd|Dr|Hwy|Way|Ln|Pl|Pkwy|Ter|Cir|Causeway|Trail|Row|Manor|Street|Avenue|Boulevard|Road|Drive)\.?)$")
NOT_STREET = re.compile(r'\b(Plaza|Court|Off-Road)\b')
MINOR = {'residential', 'unclassified', 'tertiary', 'secondary', 'primary', 'trunk', 'living_street', 'road', 'service'}


def lev1(a, b):
    """True if a and b differ by at most one letter (substitution, insertion or deletion)."""
    if a == b: return True
    if abs(len(a) - len(b)) > 1: return False
    if len(a) == len(b): return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b): a, b = b, a
    return any(a == b[:i] + b[i + 1:] for i in range(len(b)))


def peaks(lm, h, g):
    out = []
    for name, (x, y) in lm:
        if not HILL.match(name) or re.search(r'\b(Farm|Center|Cabin|Park)\b', name): continue
        clean = name.strip('"')
        c, r = int((x - g['X0']) / g['px']), int((g['Y1'] - y) / g['px'])
        R = int(300 / g['px'])
        win = h[max(r - R, 0):r + R, max(c - R, 0):c + R]
        if win.size == 0 or not np.isfinite(win).any(): continue
        k = np.nanargmax(win); rr, cc = np.unravel_index(k, win.shape)
        rr += max(r - R, 0); cc += max(c - R, 0)
        px, py = g['X0'] + (cc + 0.5) * g['px'], g['Y1'] - (rr + 0.5) * g['px']
        tags = {'natural': 'peak' if re.match(r'(Mount|Mt)\b', clean) else 'hill', 'name': clean,
                'ele': str(int(round(float(h[rr, cc])))), 'source': 'GTADB'}
        if name.startswith('"'): tags['note'] = 'Community name (in quotes on GTADB), not confirmed in the game'
        out.append((px, py, tags))
    return out


def streets(lm):
    pts = defaultdict(list)
    for parts, xy in lm:
        for p in parts[:-1]:
            m = STREET.match(p)
            if m and m.group(1) != '?' and not NOT_STREET.search(m.group(1)): pts[m.group(1)].append(xy)
    names = sorted(pts, key=lambda n: -len(pts[n]))
    merged = {}
    for n in names:                                        # one letter apart and close: one street, the frequent spelling
        to = next((k for k in merged if lev1(k, n) and k.split()[-1] == n.split()[-1]
                   and np.hypot(*(np.mean(pts[k], 0) - np.mean(pts[n], 0))) < 800), None)
        if to: merged[to] += pts[n]
        else: merged[n] = list(pts[n])
    return {n: p for n, p in merged.items() if len(p) >= 2}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('height'); ap.add_argument('grid'); ap.add_argument('out')
    ap.add_argument('--landmarks', default='source/gtadb/map/data/6/landmarks.json')
    a = ap.parse_args()
    raw = json.load(open(a.landmarks))
    lm_names, lm_parts = [], []
    for v in raw.values():
        if not v[1] or len(v[1]) < 2: continue
        parts = [p.strip() for p in v[0].split(',')]
        xy = (float(v[1][0]), float(v[1][1]))
        lm_names.append((parts[0], xy)); lm_parts.append((parts, xy))

    h = np.load(a.height); g = json.load(open(a.grid))
    pk = peaks(lm_names, h, g)
    print('peaks:', [(t['name'], t['ele']) for _, _, t in pk])

    # roads and their strokes
    db = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
    ways = {}
    for i, v, t in db.execute("SELECT id, version, tags FROM ways WHERE visible = 1 AND tags LIKE '%\"highway\"%'"):
        t = json.loads(t)
        if t.get('highway') not in MINOR or t.get('area') == 'yes': continue
        ways[i] = {'version': v, 'tags': t, 'free': 'ogm:review' in t, 'nodes': []}
    for w, n, lon, lat in db.execute('''SELECT wn.way_id, wn.node_id, n.lon, n.lat FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id
                                        JOIN ways w ON w.id = wn.way_id WHERE w.visible = 1 AND w.tags LIKE '%"highway"%' ORDER BY wn.way_id, wn.seq'''):
        if w in ways: ways[w]['nodes'].append((n, lon * M, lat * M))
    for w in ways.values():
        w['xy'] = np.array([(x, y) for _, x, y in w['nodes']]); w['ids'] = [n for n, _, _ in w['nodes']]
    ways = {i: w for i, w in ways.items() if len(w['ids']) >= 2}
    strk, _, _ = MD.strokes(ways)
    geoms = []                                            # per stroke: its line and the position of each way along it
    for length, seq in strk:
        xy, spans, s0 = [], [], 0.0
        for w, sgn in seq:
            p = ways[w]['xy'] if sgn == 1 else ways[w]['xy'][::-1]
            seg = np.hypot(*np.diff(p, axis=0).T).sum()
            spans.append((w, s0, s0 + seg)); s0 += seg
            xy += list(p if not xy else p[1:])
        geoms.append((LineString(xy), spans))
    from shapely import STRtree
    tree = STRtree([ln for ln, _ in geoms])

    named, report = {}, []
    for name, pts in sorted(streets(lm_parts).items(), key=lambda kv: -len(kv[1])):
        P = np.array(pts)
        # the direction the street's landmarks line up in, if they spread out enough to tell
        c = P - P.mean(0)
        ev, evec = np.linalg.eigh(c.T @ c / len(P))
        d = evec[:, -1] if np.sqrt(ev[-1]) > 40 else None
        cand = set()
        for x, y in pts: cand |= set(tree.query(Point(x, y).buffer(70)))
        kept = []
        for k in cand:
            ln = geoms[k][0]
            near = [ln.project(Point(x, y)) for x, y in pts if ln.distance(Point(x, y)) <= 60]
            if len(near) < max(2, 0.3 * len(pts)): continue
            if d is not None:
                cos = []
                for s_ in near:
                    a_, b_ = ln.interpolate(max(s_ - 10, 0)), ln.interpolate(min(s_ + 10, ln.length))
                    v = np.array([b_.x - a_.x, b_.y - a_.y]); nv = np.hypot(*v)
                    if nv > 0: cos.append(abs(v @ d) / nv)
                if not cos or np.mean(cos) < np.cos(np.radians(25)): continue
            score = sum(np.exp(-ln.distance(Point(x, y)) / 20) for x, y in pts)   # landmarks line a street on both sides: nearest wins
            kept.append((k, near, score))
        if not kept: report.append((name, len(pts), 'no road fits')); continue
        kept.sort(key=lambda kn: -kn[2])
        if d is None:
            kept = kept[:1]                                # bunched together: only the one street they sit on
        else:
            # more strokes only where they continue the best one on the same line, not parallel streets
            nrm = np.array([-d[1], d[0]]); ctr = P.mean(0)
            def offset(k):
                ln = geoms[k][0]
                q = np.array([(pt.x, pt.y) for pt in (ln.interpolate(s_) for s_ in np.linspace(0, ln.length, 50))])
                return float(np.median((q - ctr) @ nrm))
            o0 = offset(kept[0][0])
            kept = [kept[0]] + [kn for kn in kept[1:] if abs(offset(kn[0]) - o0) < 12]
        kept = [(k, near) for k, near, _ in kept]
        got = 0
        for k, near in kept:
            lo, hi = min(near) - 150, max(near) + 150
            for w, s0, s1 in geoms[k][1]:
                if s1 < lo or s0 > hi: continue
                t = ways[w]['tags']
                if not ways[w]['free'] or t.get('name') or w in named: continue
                named[w] = name; got += 1
        report.append((name, len(pts), f'{len(kept)} stroke(s), {got} ways'))
    for r in report: print('  ', r)

    tag = lambda t: ''.join(f'<tag k={quoteattr(k)} v={quoteattr(str(v))}/>' for k, v in t.items())
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/gtadb_names.py">\n<create>\n')
        for i, (x, y, t) in enumerate(pk):
            f.write(f'<node id="{-1 - i}" version="0" lat="{y / M:.9f}" lon="{x / M:.9f}">' + tag(t) + '</node>\n')
        f.write('</create>\n<modify>\n')
        for w, name in named.items():
            t = {**ways[w]['tags'], 'name': name, 'source:name': 'GTADB'}
            f.write(f'<way id="{w}" version="{ways[w]["version"]}">' + ''.join(f'<nd ref="{n}"/>' for n in ways[w]['ids']) + tag(t) + '</way>\n')
        f.write('</modify>\n</osmChange>\n')
    print(f'{len(pk)} peaks, {len(named)} road ways named')


if __name__ == '__main__':
    main()
