#!/usr/bin/env python3
"""The public database export: the whole map, every changeset, indexes.

    python3 osm/db_export.py [--db osm/leonida.db] [--out build/db]

Writes, and serves at /db/ (mirrored nightly to
https://github.com/mKenfenheuer/opengtamap-db in the same layout):

    README.md                   what is here and how to stay in sync
    index.json                  everything below, with sizes and SHA-256
    latest/leonida.osm.gz       the whole map, OpenStreetMap XML
    latest/leonida.geojson.gz   every tagged feature as GeoJSON
    latest/state.txt            the last changeset the dump contains
    changesets/state.txt        the last changeset written
    changesets/index.json       all changesets: id, user, comment, time, changes
    changesets/000/000/021.osc.gz   changeset 21 as osmChange (as OSM's replication diffs)
    changesets/000/000/021.json     its metadata
    .../index.html              a file browser in every folder

Changesets are written once, when they are closed, and never change; the
dumps are rewritten every night (with no time stamp in them, so the same map
gives the same bytes). Users appear by display name and id, never by e-mail.
"""
import argparse, gzip, hashlib, html, json, os, sys, time
from collections import defaultdict
from xml.sax.saxutils import quoteattr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import export, osmdb

SITE = 'https://opengtamap.org'
GITHUB = 'https://github.com/mKenfenheuer/opengtamap-db'


def cs_path(i):
    s = f'{i:09d}'
    return f'changesets/{s[:3]}/{s[3:6]}/{s[6:]}'


def write_atomic(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.part', 'wb') as f: f.write(data)
    os.replace(path + '.part', path)


def gz(text):
    import io
    b = io.BytesIO()
    with gzip.GzipFile(filename='', mode='wb', compresslevel=6, fileobj=b, mtime=0) as f: f.write(text.encode('utf-8'))
    return b.getvalue()


def changesets(db, out):
    """osmChange and metadata for every closed changeset not written yet."""
    users = dict(db.execute('SELECT id, display_name FROM users'))
    todo = []
    for i, tags, created, closed, uid, a, b, c, d, n in db.execute(
            'SELECT id, tags, created, closed, user_id, min_lat, max_lat, min_lon, max_lon, num_changes FROM changesets WHERE closed IS NOT NULL ORDER BY id'):
        meta = {'id': i, 'created_at': created, 'closed_at': closed, 'uid': uid, 'user': users.get(uid, ''),
                'tags': osmdb.tags_of(tags), 'changes_count': n,
                'bbox': None if a is None else {'min_lat': a, 'max_lat': b, 'min_lon': c, 'max_lon': d}}
        if not (os.path.exists(f'{out}/{cs_path(i)}.osc.gz') and os.path.exists(f'{out}/{cs_path(i)}.json')): todo.append(meta)
        yield meta, None
    if not todo: return
    want = {m['id'] for m in todo}
    # every version of every element, grouped by the changeset that made it
    vers = defaultdict(dict)                              # changeset -> {(type, id, version): (...)}
    for table, kind in (('node_history', 'node'), ('nodes', 'node')):
        for i, v, lat, lon, vis, t, cs, ts in db.execute(f'SELECT id, version, lat, lon, visible, tags, changeset, timestamp FROM {table}'):
            if cs in want: vers[cs][('node', i, v)] = (vis, t, ts, (lat, lon))
    for i, v, vis, t, cs, ts, nodes in db.execute('SELECT id, version, visible, tags, changeset, timestamp, nodes FROM way_history'):
        if cs in want: vers[cs][('way', i, v)] = (vis, t, ts, json.loads(nodes) if nodes else [])
    cur_nodes = defaultdict(list)
    for w, n in db.execute('SELECT way_id, node_id FROM way_nodes ORDER BY way_id, seq'): cur_nodes[w].append(n)
    for i, v, vis, t, cs, ts in db.execute('SELECT id, version, visible, tags, changeset, timestamp FROM ways'):
        if cs in want: vers[cs][('way', i, v)] = (vis, t, ts, cur_nodes.get(i, []))
    for i, v, vis, t, cs, ts, mem in db.execute('SELECT id, version, visible, tags, changeset, timestamp, members FROM relation_history'):
        if cs in want: vers[cs][('relation', i, v)] = (vis, t, ts, json.loads(mem) if mem else [])
    cur_mem = defaultdict(list)
    for r, ty, ref, role in db.execute('SELECT relation_id, type, ref, role FROM relation_members ORDER BY relation_id, seq'): cur_mem[r].append([ty, ref, role])
    for i, v, vis, t, cs, ts in db.execute('SELECT id, version, visible, tags, changeset, timestamp FROM relations'):
        if cs in want: vers[cs][('relation', i, v)] = (vis, t, ts, cur_mem.get(i, []))
    order = {'node': 0, 'way': 1, 'relation': 2}
    for meta in todo:
        cs = meta['id']; who = f' changeset="{cs}" uid="{meta["uid"]}" user={quoteattr(meta["user"])}'
        blocks = {'create': [], 'modify': [], 'delete': []}
        for (kind, i, v), (vis, t, ts, body) in sorted(vers[cs].items(), key=lambda kv: (order[kv[0][0]], kv[0][1], kv[0][2])):
            tags = ''.join(f'<tag k={quoteattr(k)} v={quoteattr(str(x))}/>' for k, x in osmdb.tags_of(t).items())
            head = f'<{kind} id="{i}" version="{v}" timestamp="{ts}"{who}'
            if not vis:
                blocks['delete'].append(f'{head}/>'); continue
            if kind == 'node': xml = f'{head} lat="{body[0]}" lon="{body[1]}"' + (f'>{tags}</node>' if tags else '/>')
            elif kind == 'way': xml = f'{head}>' + ''.join(f'<nd ref="{n}"/>' for n in body) + f'{tags}</way>'
            else: xml = f'{head}>' + ''.join(f'<member type="{ty}" ref="{ref}" role={quoteattr(role)}/>' for ty, ref, role in body) + f'{tags}</relation>'
            blocks['create' if v == 1 else 'modify'].append(xml)
        doc = '<?xml version="1.0" encoding="UTF-8"?>\n<osmChange version="0.6" generator="OpenGTAMap db_export.py">\n'
        for b in ('create', 'modify', 'delete'):
            if blocks[b]: doc += f'<{b}>\n' + '\n'.join(blocks[b]) + f'\n</{b}>\n'
        doc += '</osmChange>\n'
        write_atomic(f'{out}/{cs_path(cs)}.osc.gz', gz(doc))
        write_atomic(f'{out}/{cs_path(cs)}.json', (json.dumps(meta, indent=1, ensure_ascii=False) + '\n').encode())
        yield meta, True


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def size_str(n):
    return f'{n} B' if n < 1024 else f'{n / 1024:.1f} KiB' if n < 1 << 20 else f'{n / (1 << 20):.1f} MiB'


def browse(out):
    """index.html in every folder: a plain file browser."""
    for d, dirs, files in os.walk(out):
        dirs[:] = sorted(x for x in dirs if not x.startswith('.'))
        rel = os.path.relpath(d, out); rel = '' if rel == '.' else rel + '/'
        crumbs = [f'<a href="/db/">db</a>']
        acc = '/db/'
        for part in rel.strip('/').split('/') if rel else []:
            acc += part + '/'; crumbs.append(f'<a href="{acc}">{html.escape(part)}</a>')
        rows = [] if not rel else ['<tr><td><a href="../">../</a></td><td></td><td></td></tr>']
        for x in dirs: rows.append(f'<tr><td><a href="{html.escape(x)}/">{html.escape(x)}/</a></td><td></td><td></td></tr>')
        for x in sorted(files):
            if x == 'index.html' or x.endswith('.part') or x.startswith('.'): continue
            st = os.stat(os.path.join(d, x))
            rows.append(f'<tr><td><a href="{html.escape(x)}">{html.escape(x)}</a></td><td class="n">{size_str(st.st_size)}</td>'
                        f'<td>{time.strftime("%Y-%m-%d %H:%M", time.gmtime(st.st_mtime))} UTC</td></tr>')
        page = f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>OpenGTAMap database: /{html.escape(rel)}</title>
<style>body{{font:15px/1.5 -apple-system,system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#222}}
table{{border-collapse:collapse;width:100%}}td{{padding:.25rem .75rem .25rem 0;border-bottom:1px solid #eee}}td.n{{text-align:right;white-space:nowrap}}
a{{color:#2f5fd0;text-decoration:none}}a:hover{{text-decoration:underline}}.muted{{color:#666}}</style></head>
<body><h1>{" / ".join(crumbs)}</h1>
<p class="muted">The OpenGTAMap database, exported every night: the whole map and every changeset, under the
<a href="https://opendatacommons.org/licenses/odbl/1-0/">ODbL 1.0</a> (credit "© OpenGTAMap contributors").
<a href="/db/README.md">README</a> · <a href="/db/index.json">index.json</a> · <a href="{GITHUB}">GitHub mirror</a> · <a href="{SITE}/">opengtamap.org</a> · <a href="{SITE}/imprint">Imprint</a></p>
<table>{"".join(rows)}</table></body></html>
'''
        write_atomic(os.path.join(d, 'index.html'), page.encode())


README = f'''# OpenGTAMap database

The map data of [OpenGTAMap]({SITE}), the free, editable map of Leonida (GTA VI),
exported every night. Served at {SITE}/db/ and mirrored to {GITHUB}
in the same layout.

## Licence

Open Database License 1.0 (ODbL), as OpenStreetMap's data. Credit
"© OpenGTAMap contributors" and share databases built on it under the same
licence. Background sources and their credits: {SITE}/copyright

## Layout

| Path | What |
|---|---|
| `index.json` | every file below with size and SHA-256, the latest changeset |
| `latest/leonida.osm.gz` | the whole map, OpenStreetMap XML (osmium, JOSM, tilemaker, planetiler) |
| `latest/leonida.geojson.gz` | every tagged feature as GeoJSON, multipolygons assembled |
| `latest/state.txt` | `sequenceNumber`: the last changeset the dump contains |
| `changesets/index.json` | all changesets: id, user, comment, time, number of changes, file |
| `changesets/state.txt` | the last changeset written |
| `changesets/AAA/BBB/CCC.osc.gz` | changeset AAABBBCCC as osmChange, as OSM's replication diffs |
| `changesets/AAA/BBB/CCC.json` | its metadata |

Coordinates are in degrees, as in the editor (the game's metres divided by
111,320). Elements the OpenGTAMap models drew that no mapper has checked
yet carry `ogm:review=model`.

## Staying in sync

Start from `latest/leonida.osm.gz`, then apply every changeset after the
`sequenceNumber` in `latest/state.txt` up to the one in
`changesets/state.txt`, in order, for example with
`osmium apply-changes leonida.osm.gz 040.osc.gz 041.osc.gz -o new.osm.gz`.
`index.json` lists each file's SHA-256 to check a download.

From GitHub, the repository holds the current state only (one commit, renewed
every night; the history is in `changesets/`):

```sh
git clone --depth 1 {GITHUB}.git
git -C opengtamap-db fetch --depth 1 && git -C opengtamap-db reset --hard origin/main
```
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--db', default=os.path.join(HERE, 'leonida.db'))
    ap.add_argument('--out', default=os.path.join(os.path.dirname(HERE), 'build', 'db'))
    a = ap.parse_args()
    out = a.out
    os.makedirs(out, exist_ok=True)
    db = osmdb.connect(a.db)
    metas, new = [], 0
    for meta, wrote in changesets(db, out):
        if wrote: new += 1
        elif meta not in metas: metas.append(meta)
    metas = sorted({m['id']: m for m in metas}.values(), key=lambda m: m['id'])
    last = metas[-1] if metas else None
    # the dump: everything the database holds now, so at least up to the last closed changeset
    export.write(a.db, f'{out}/latest', gz=True)
    stamp = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    state = f'sequenceNumber={last["id"] if last else 0}\ntimestamp={(last or {}).get("closed_at", stamp)}\n'
    write_atomic(f'{out}/latest/state.txt', state.encode())
    write_atomic(f'{out}/changesets/state.txt', state.encode())
    idx = []
    for m in metas:
        p = cs_path(m['id'])
        idx.append({**{k: m[k] for k in ('id', 'created_at', 'closed_at', 'uid', 'user', 'changes_count')},
                    'comment': m['tags'].get('comment', ''), 'osc': p + '.osc.gz', 'meta': p + '.json',
                    'size': os.path.getsize(f'{out}/{p}.osc.gz'), 'sha256': sha(f'{out}/{p}.osc.gz')})
    write_atomic(f'{out}/changesets/index.json', (json.dumps(idx, indent=1, ensure_ascii=False) + '\n').encode())
    write_atomic(f'{out}/README.md', README.encode())
    for old in ('leonida.osm.gz', 'leonida.geojson.gz'):                  # the first layout, before latest/
        if os.path.exists(f'{out}/{old}'): os.remove(f'{out}/{old}')
    files = [{'path': p, 'size': os.path.getsize(f'{out}/{p}'), 'sha256': sha(f'{out}/{p}')}
             for p in ('latest/leonida.osm.gz', 'latest/leonida.geojson.gz', 'latest/state.txt', 'changesets/index.json', 'changesets/state.txt')]
    top = {'name': 'OpenGTAMap database', 'site': SITE, 'mirror': GITHUB, 'licence': 'ODbL-1.0',
           'attribution': '© OpenGTAMap contributors', 'sequence': last['id'] if last else 0,
           'files': files, 'changesets': {'count': len(idx), 'index': 'changesets/index.json'}}
    write_atomic(f'{out}/index.json', (json.dumps(top, indent=1, ensure_ascii=False) + '\n').encode())
    browse(out)
    print(f'{len(idx)} changesets ({new} new), up to {top["sequence"]} -> {out}')


if __name__ == '__main__':
    main()
