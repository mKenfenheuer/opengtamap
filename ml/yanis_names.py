#!/usr/bin/env python3
"""Street names and route numbers from the labels of the Yanis community map.

    python3 ml/yanis_names.py DB LABELS.json OUT.osc [--shields SHIELDS.json] [--report REPORT.json]

LABELS.json is ml/yanis_labels.py's output (its "shields" may come from a
second file). Roads that continue one another straight on form strokes (as
in ml/motorway_direction.py).

Names: a label whose text reads like a street ("SW 3rd Ave", "El Joven
Blvd") and that lies on a stroke (on a motorway only a highway's name, such
as "Admiral Cswy": city streets run beside and under motorways) (its middle within 14 m of the line,
running along it within 25 degrees) names that stroke. OCR slips are evened
out first: "SW10th Ave" becomes "SW 10th Ave", "Cicada-Ave" and "CicadaAve"
"Cicada Ave", "Catalan Blyd" "Catalan Blvd",
and a name read once that is a letter apart from one read more often
nearby takes that spelling. Along the stroke every way takes the name of
the nearest label, up to 450 m from it.

Route numbers: Interstate, US, State Road and County Road shields lie on
their road. The nearest stroke within 30 m carries the route, and for a
motorway also the opposite carriageway beside it. Shields within 150 m of
one another on a stroke are routes running together ("US 1;SR 5"). Along
the stroke every way takes the routes of the nearest shields, up to 2 km
from them on motorways and 1 km on other roads (county roads need a number
of two digits or more: a single blue digit is mostly big lettering in the
sea or on a photo). OSM's spelling: "I 95",
"US 1", "SR 826", "CR 62".

Only ways still as the models drew them (ogm:review) that have no name (or
no ref) yet are changed. Names carry source:name=Yanis GTA VI Community
Map, route numbers source:ref the same.
"""
import argparse, json, os, re, sqlite3, sys
from collections import Counter, defaultdict
from xml.sax.saxutils import quoteattr

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, Point

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import motorway_direction as MD

M = 111320.0
SOURCE = 'Yanis GTA VI Community Map'
ROADS = {'motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'residential', 'unclassified', 'living_street',
         'road', 'service', 'motorway_link', 'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link', 'busway'}
NO_REF = {'service', 'living_street', 'motorway_link', 'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link'}
SUFFIX = (r'St|Ave|Blvd|Rd|Dr|Hwy|Way|Ln|Pl|Pkwy|Ter|Terr|Cir|Ct|Trl|Trail|Causeway|Cswy|Row|Pass|Loop|Expy|Fwy|Tpke|Turnpike'
          r'|Run|Sq|Bridge|Street|Avenue|Boulevard|Road|Drive|Lane|Parkway|Highway|Plaza|Path|Walk|Crossing|Xing|Bend|Cv|Pt|Point|Mall|Alley|Grove|Key')
STREET = re.compile(rf"^(?:[NSEW]{{1,2}} )?[A-Z0-9][\w'.&\- ]*?\b(?:{SUFFIX})\.?(?: [NSEW]{{1,2}})?$")
# a motorway takes a name only if it is a highway's: city streets run beside and under motorways
HIGHWAY_NAME = re.compile(r'\b(Cswy|Causeway|Hwy|Highway|Expy|Expressway|Fwy|Freeway|Tpke|Turnpike|Pkwy|Parkway|Bridge|Skyway|Tollway)\b')
NAME_R, NAME_D, NAME_ANG = 450.0, 14.0, 25.0
REF_D, REF_PAIR, REF_JOIN = 30.0, 45.0, 150.0
REF_R = {'motorway': 2000.0}
KIND_ORDER = {'I': 0, 'US': 1, 'SR': 2, 'CR': 3}


def lev(a, b):
    if a == b: return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


OCR_SLIPS = {'Blyd': 'Blvd', 'BIvd': 'Blvd', 'Bivd': 'Blvd', 'Blvo': 'Blvd', 'Avc': 'Ave', 'Ave.': 'Ave', 'Dr.': 'Dr', 'St.': 'St'}


def clean(t):
    t = t.strip().strip('-_.,;:\'"')
    t = re.sub(r"(?<=\w)[-_.](?=\w)|'(?=\d)", ' ', t)                    # SW-7th-Ave, Westbrook.Dr, SW'4thSt
    t = re.sub(rf'([a-z0-9])({SUFFIX})$', r'\1 \2', t)                   # ShorefrontAve, SW4thSt
    t = re.sub(r'^([NSEW]{1,2})(\d)', r'\1 \2', t)                       # SW10th -> SW 10th
    t = re.sub(r'\s+', ' ', t).strip()
    w = t.split(' ')
    if w and w[-1] in OCR_SLIPS: w[-1] = OCR_SLIPS[w[-1]]
    t = ' '.join(w)
    t = re.sub(r'(\d)(St|Nd|Rd|Th)\b', lambda m: m.group(1) + m.group(2).lower(), t)
    return t


def angle_diff(a, b):
    d = abs(a - b) % 180
    return min(d, 180 - d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('labels'); ap.add_argument('out')
    ap.add_argument('--shields'); ap.add_argument('--report')
    ap.add_argument('--min-score', type=float, default=0.85)
    a = ap.parse_args()
    lab = json.load(open(a.labels))
    labels = lab['labels'] if isinstance(lab, dict) else lab
    shields = json.load(open(a.shields))['shields'] if a.shields else (lab.get('shields', []) if isinstance(lab, dict) else [])

    db = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
    ways = {}
    for i, v, t in db.execute("SELECT id, version, tags FROM ways WHERE visible = 1 AND tags LIKE '%\"highway\"%'"):
        t = json.loads(t)
        if t.get('highway') not in ROADS or t.get('area') == 'yes': continue
        ways[i] = {'version': v, 'tags': t, 'free': 'ogm:review' in t, 'nodes': []}
    for w, n, lon, lat in db.execute('''SELECT wn.way_id, wn.node_id, n.lon, n.lat FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id
                                        JOIN ways w ON w.id = wn.way_id WHERE w.visible = 1 AND w.tags LIKE '%"highway"%' ORDER BY wn.way_id, wn.seq'''):
        if w in ways: ways[w]['nodes'].append((n, lon * M, lat * M))
    for w in ways.values():
        w['xy'] = np.array([(x, y) for _, x, y in w['nodes']]); w['ids'] = [n for n, _, _ in w['nodes']]
    ways = {i: w for i, w in ways.items() if len(w['ids']) >= 2}
    strk, _, _ = MD.strokes(ways)
    geoms = []                                            # per stroke: line, [(way, from, to)], class
    for length, seq in strk:
        xy, spans, s0 = [], [], 0.0
        for w, sgn in seq:
            p = ways[w]['xy'] if sgn == 1 else ways[w]['xy'][::-1]
            seg = np.hypot(*np.diff(p, axis=0).T).sum()
            spans.append((w, s0, s0 + seg)); s0 += seg
            xy += list(p if not xy else p[1:])
        cls = Counter(ways[w]['tags']['highway'] for w, _ in seq).most_common(1)[0][0]
        geoms.append((LineString(xy), spans, cls))
    tree = STRtree([g[0] for g in geoms])

    def direction(ln, s):
        p, q = ln.interpolate(max(s - 10, 0)), ln.interpolate(min(s + 10, ln.length))
        return np.degrees(np.arctan2(q.y - p.y, q.x - p.x))

    # ---- names
    reads = []                                            # (stroke, s along it, name, score, x, y)
    rejected = Counter()
    for f in labels:
        if f['score'] < a.min_score: continue
        t = clean(f['text'])
        if not STREET.match(t) or not re.search(r'[a-z]', t): rejected['not a street'] += 1; continue
        p = Point(f['x'], f['y'])
        best = None
        for k in tree.query(p.buffer(NAME_D)):
            if geoms[k][2].startswith('motorway') and not HIGHWAY_NAME.search(t): continue
            ln = geoms[k][0]; d = ln.distance(p)
            if d > NAME_D: continue
            s = ln.project(p)
            if angle_diff(direction(ln, s), f['angle']) > NAME_ANG: continue
            if best is None or d < best[0]: best = (d, k, s)
        if best is None: rejected['no road under it'] += 1; continue
        reads.append([best[1], best[2], t, f['score'], f['x'], f['y']])
    # spellings: a name read once that is a letter apart from one read more often nearby takes that one
    # (counted over every reading, also those on no road; numbered streets only when number and quarter agree)
    count, where = Counter(), defaultdict(list)
    for f in labels:
        t = clean(f['text'])
        if f['score'] >= a.min_score and STREET.match(t): count[t] += 1; where[t].append((f['x'], f['y']))
    quarter = lambda n: (re.sub(r'\D', '', n), n.split()[0] if re.fullmatch(r'[NSEW]{1,2}', n.split()[0]) else '')
    fix = {}
    for n in count:
        for m in sorted(count, key=lambda m: -count[m]):
            if m == n or count[m] <= count[n] or quarter(m) != quarter(n): continue
            if n.split()[-1] != m.split()[-1] or lev(n.lower(), m.lower()) > (1 if len(n) < 10 else 2): continue
            if min(np.hypot(x - u, y - v) for x, y in where[n] for u, v in where[m]) < 3000: fix[n] = m; break
    for r in reads: r[2] = fix.get(r[2], r[2])

    on = defaultdict(list)
    for k, s, t, sc, _, _ in reads: on[k].append((s, t))
    named, disagree = {}, []
    for k, lst in on.items():
        for w, s0, s1 in geoms[k][1]:
            mid = (s0 + s1) / 2
            dist = [(0 if s0 <= s <= s1 else min(abs(s - s0), abs(s - s1)), abs(s - mid), t) for s, t in lst]
            d, _, t = min(dist)
            if d > NAME_R: continue
            have = ways[w]['tags'].get('name')
            if have:
                if have != t: disagree.append((w, have, t))
                continue
            if ways[w]['free']: named[w] = t

    # ---- route numbers
    # (a single digit in blue is mostly big lettering in the sea or on a photo: county roads need two)
    sh = [f for f in shields if f.get('ref') and f['score'] >= 0.6 and re.fullmatch(r'[1-9]\d{0,2}[A-Z]?', f['ref'])
          and not (f['kind'] == 'CR' and len(f['ref']) < 2)]
    refs_on = defaultdict(list)                          # stroke -> [(s, ref)]
    unplaced = 0
    for f in sh:
        p = Point(f['x'], f['y']); ref = f"{f['kind']} {f['ref']}"
        near = []
        for k in tree.query(p.buffer(REF_PAIR)):
            if geoms[k][2] in NO_REF: continue
            d = geoms[k][0].distance(p)
            if d <= REF_PAIR: near.append((d, k))
        near.sort()
        if not near or near[0][0] > REF_D: unplaced += 1; continue
        d0, k0 = near[0]
        ln0 = geoms[k0][0]; s0 = ln0.project(p)
        refs_on[k0].append((s0, ref))
        if geoms[k0][2] == 'motorway':                    # the other carriageway beside it
            a0 = direction(ln0, s0)
            for d, k in near[1:]:
                if geoms[k][2] != 'motorway': continue
                ln = geoms[k][0]; s = ln.project(p)
                if angle_diff(direction(ln, s), a0) < 20: refs_on[k].append((s, ref)); break
    reffed = {}
    for k, lst in refs_on.items():
        lst.sort()
        groups = []                                       # shields close together: routes running together
        for s, r in lst:
            if groups and s - groups[-1][1] < REF_JOIN: groups[-1][1] = s; groups[-1][2].add(r)
            else: groups.append([s, s, {r}])
        R = REF_R.get(geoms[k][2], 1000.0)
        for w, s0, s1 in geoms[k][1]:
            mid = (s0 + s1) / 2
            best = min(((0 if (s0 <= g0 <= s1 or s0 <= g1 <= s1 or g0 <= s0 <= g1) else min(abs(g0 - mid), abs(g1 - mid)), g[2]) for g in groups
                        for g0, g1 in [(g[0], g[1])]), key=lambda x: x[0])
            if best[0] > R: continue
            if ways[w]['tags'].get('ref') or not ways[w]['free']: continue
            reffed[w] = ';'.join(sorted(best[1], key=lambda r: (KIND_ORDER[r.split()[0]], int(re.sub(r'\D', '', r.split()[1]) or 0))))

    # an earlier run's street names on motorways go again
    unname = {w for w, d in ways.items() if d['tags']['highway'].startswith('motorway') and d['tags'].get('source:name') == SOURCE
              and d['free'] and not HIGHWAY_NAME.search(d['tags'].get('name', '')) and w not in named}
    tag = lambda t: ''.join(f'<tag k={quoteattr(k)} v={quoteattr(str(v))}/>' for k, v in t.items())
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap ml/yanis_names.py">\n<modify>\n')
        for w in sorted(set(named) | set(reffed) | unname):
            t = dict(ways[w]['tags'])
            if w in unname: t.pop('name', None); t.pop('source:name', None)
            if w in named: t.update({'name': named[w], 'source:name': SOURCE})
            if w in reffed: t.update({'ref': reffed[w], 'source:ref': SOURCE})
            f.write(f'<way id="{w}" version="{ways[w]["version"]}">' + ''.join(f'<nd ref="{n}"/>' for n in ways[w]['ids']) + tag(t) + '</way>\n')
        f.write('</modify>\n</osmChange>\n')
    names = Counter(named.values())
    print(f'labels: {len(reads)} on roads ({dict(rejected)}), {len(count)} spellings, {len(fix)} evened out -> {len(set(r[2] for r in reads))} names on roads')
    print(f'{len(named)} ways named ({len(names)} streets), {len(disagree)} ways already named differently, {len(unname)} street names taken off motorways')
    print(f'shields: {len(sh)} usable, {unplaced} not on a road; {len(reffed)} ways got a ref: {Counter(reffed.values()).most_common(15)}')
    if a.report:
        json.dump({'fixed': fix, 'disagree': disagree[:500], 'streets': names.most_common(),
                   'reads': [r[2:] for r in reads]}, open(a.report, 'w'), indent=1)


if __name__ == '__main__':
    main()
