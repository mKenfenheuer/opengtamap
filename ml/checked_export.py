#!/usr/bin/env python3
"""What mappers did with the models' work, as training data for the next round.

    python3 ml/checked_export.py DB OUT.geojson

Every way and relation that carried ogm:review=model at some point and that a
mapper (anyone but the import account) then touched, plus everything mappers
added themselves, with a verdict:

- confirmed: the mapper removed ogm:review and left the geometry as it was;
- corrected: the mapper changed the geometry (or tags) on the way;
- deleted:   the mapper deleted it: a false detection (geometry as last seen);
- added:     drawn by a mapper, not by the models: a missed detection.

Properties: verdict, kind (road, rail, building, water, land, as on the
progress card), the element's tags, its id and the model's geometry where it
differs ("model_geometry"). Coordinates in game metres (x east, y north).

These are labels from GTA's own map, not from Florida: once there are a few
hundred, ml/make_regions.py can draw training regions around them (the
model's earlier output is the hard negative, the mapper's the target), and
a fine-tuning round counts if ml/evaluate.py improves on them. Few so far:
the script reports how many there are.
"""
import argparse, json, os, sqlite3, sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'osm'))
import api

M = 111320.0
TAG = '"ogm:review": '


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('db'); ap.add_argument('out')
    a = ap.parse_args()
    db = sqlite3.connect(f'file:{a.db}?mode=ro', uri=True)
    imports = {i for (i,) in db.execute("SELECT id FROM users WHERE display_name = 'OpenGTAMap import'")}
    by = dict(db.execute('SELECT id, user_id FROM changesets'))
    loc = {i: (round(lon * M, 2), round(lat * M, 2)) for i, lon, lat in db.execute('SELECT id, lon, lat FROM nodes WHERE lat IS NOT NULL')}
    for i, v, lon, lat in db.execute('SELECT id, version, lon, lat FROM node_history WHERE lat IS NOT NULL ORDER BY version'):
        loc.setdefault(i, (round(lon * M, 2), round(lat * M, 2)))
    cur_nodes = defaultdict(list)
    for w, n in db.execute('SELECT way_id, node_id FROM way_nodes ORDER BY way_id, seq'): cur_nodes[w].append(n)

    versions = defaultdict(list)                          # way id -> [(version, visible, tags, changeset, nodes)]
    for i, v, vis, t, cs, nodes in db.execute('SELECT id, version, visible, tags, changeset, nodes FROM way_history'):
        versions[i].append((v, vis, t or '', cs, json.loads(nodes) if nodes else []))
    for i, v, vis, t, cs in db.execute('SELECT id, version, visible, tags, changeset FROM ways'):
        versions[i].append((v, vis, t or '', cs, cur_nodes.get(i, [])))

    def geom(nodes):
        c = [loc[n] for n in nodes if n in loc]
        if len(c) >= 4 and nodes[0] == nodes[-1]: return {'type': 'Polygon', 'coordinates': [c]}
        return {'type': 'LineString', 'coordinates': c} if len(c) >= 2 else None

    feats, count = [], Counter()
    for i, vs in versions.items():
        vs.sort()
        mapper = [k for k, x in enumerate(vs) if by.get(x[3]) not in imports]
        if not mapper: continue
        model = [k for k, x in enumerate(vs) if x[1] and TAG in x[2]]
        last = vs[-1]
        if not model:
            if vs[0][3] in by and by[vs[0][3]] not in imports and last[1] and last[2]:
                verdict, base = 'added', None
            else: continue
        else:
            m = model[-1]
            after = [k for k in mapper if k > m]
            if not after: continue
            base = vs[m]
            if not last[1]: verdict = 'deleted'
            elif TAG in last[2]: verdict = 'corrected'
            else: verdict = 'confirmed' if last[4] == base[4] else 'corrected'
        shown = base if verdict == 'deleted' else last
        tags = json.loads(shown[2]) if shown[2] else {}
        g = geom(shown[4])
        if g is None: continue
        props = {'verdict': verdict, 'kind': api.review_kind(tags), 'id': f'w{i}', **{k: v for k, v in tags.items() if k != 'ogm:review'}}
        if verdict == 'corrected' and base[4] != last[4]: props['model_geometry'] = geom(base[4])
        feats.append({'type': 'Feature', 'properties': props, 'geometry': g})
        count[(verdict, props['kind'])] += 1
    json.dump({'type': 'FeatureCollection', 'features': feats}, open(a.out, 'w'))
    print(f'{len(feats)} features -> {a.out}')
    for (v, k), n in sorted(count.items()): print(f'  {v:9s} {k:9s} {n}')


if __name__ == '__main__':
    main()
