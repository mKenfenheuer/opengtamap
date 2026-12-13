"""Reading and writing the map the way the OpenStreetMap API 0.6 does.

server.py sets DB (osmdb.PG); admin.py sets it for apply. Elements come out in the
API's JSON form; uploads are osmChange documents and return a diffResult.
"""
import json
import xml.etree.ElementTree as ET

import osmdb

DB = None
KINDS = ('node', 'way', 'relation')
last_dirty = []          # boxes (minlat, maxlat, minlon, maxlon) the last upload changed


def rows(sql, args=()):
    cur = DB.execute(sql, args); cols = [getattr(c, 'name', None) or c[0] for c in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def in_list(col, ids):
    return osmdb.in_ids(DB, col, ids)


# ---------- users ----------

def changeset_users(cs_ids):
    """changeset id -> (uid, display name)"""
    out = {}
    for cond, args in in_list('c.id', set(cs_ids)):
        for c, uid, name in DB.execute(f'SELECT c.id, u.id, u.display_name FROM changesets c JOIN users u ON u.id = c.user_id WHERE {cond}', args):
            out[c] = (uid, name)
    return out


def with_users(els):
    who = changeset_users(e['changeset'] for e in els)
    for e in els:
        uid, name = who.get(e['changeset'], (1, osmdb.SYSTEM_USER))
        e['user'] = name; e['uid'] = uid
    return els


def user_json(u, private=False):
    n = DB.execute('SELECT COUNT(*) FROM changesets WHERE user_id = ?', (u['id'],)).fetchone()[0]
    out = {'id': u['id'], 'display_name': u['display_name'], 'account_created': u['created'],
           'description': u['description'], 'contributor_terms': {'agreed': True},
           'roles': [u['role']] if u['role'] in ('admin', 'moderator') else [],
           'changesets': {'count': n}, 'traces': {'count': 0},
           'blocks': {'received': {'count': 0, 'active': 0}}}
    if private:
        out.update(languages=['en'], messages={'received': {'count': 0, 'unread': 0}, 'sent': {'count': 0}})
    return out


# ---------- current elements ----------

def element(kind, row, extra):
    e = {'type': kind, 'id': row['id']}
    e.update(extra)
    e.update({'timestamp': row['timestamp'], 'version': row['version'], 'changeset': row['changeset']})
    if not row['visible']: e['visible'] = False
    t = osmdb.tags_of(row['tags'])
    if t: e['tags'] = t
    return e


def nodes_json(ids, users=True):
    out = []
    for cond, args in in_list('id', ids):
        for r in rows(f'SELECT * FROM nodes WHERE {cond}', args):
            out.append(element('node', r, {'lat': r['lat'], 'lon': r['lon']} if r['visible'] else {}))
    return with_users(out) if users else out


def ways_json(ids, users=True):
    out = []
    for cond, args in in_list('way_id', ids):
        nds = {}
        for w, n in DB.execute(f'SELECT way_id, node_id FROM way_nodes WHERE {cond} ORDER BY way_id, seq', args):
            nds.setdefault(w, []).append(n)
        for r in rows(f'SELECT * FROM ways WHERE {cond.replace("way_id", "id")}', args):
            out.append(element('way', r, {'nodes': nds.get(r['id'], [])} if r['visible'] else {}))
    return with_users(out) if users else out


def relations_json(ids, users=True):
    out = []
    for cond, args in in_list('relation_id', ids):
        mem = {}
        for rel, t, ref, role in DB.execute(f'SELECT relation_id, type, ref, role FROM relation_members WHERE {cond} ORDER BY relation_id, seq', args):
            mem.setdefault(rel, []).append({'type': t, 'ref': ref, 'role': role})
        for r in rows(f'SELECT * FROM relations WHERE {cond.replace("relation_id", "id")}', args):
            out.append(element('relation', r, {'members': mem.get(r['id'], [])} if r['visible'] else {}))
    return with_users(out) if users else out


def current(kind, ids):
    return {'node': nodes_json, 'way': ways_json, 'relation': relations_json}[kind](ids)


def map_bbox(minlon, minlat, maxlon, maxlat):
    """Everything in a box, the way GET /api/0.6/map answers it: the nodes in
    it, every way using one of them with all its nodes, and every relation
    using any of these."""
    join, cond, args = osmdb.nodes_inside(DB, 'n', minlat, maxlat, minlon, maxlon)
    node_ids = {r[0] for r in DB.execute(f'SELECT n.id FROM nodes n {join} WHERE {cond}', args)}
    way_ids = set()
    for cond, args in in_list('node_id', node_ids):
        way_ids |= {r[0] for r in DB.execute(f'SELECT DISTINCT way_id FROM way_nodes WHERE {cond}', args)}
    visible = set()
    for cond, args in in_list('id', way_ids):
        visible |= {r[0] for r in DB.execute(f'SELECT id FROM ways WHERE visible = 1 AND {cond}', args)}
    way_ids = visible
    all_nodes = set(node_ids)
    for cond, args in in_list('way_id', way_ids):
        all_nodes |= {r[0] for r in DB.execute(f'SELECT node_id FROM way_nodes WHERE {cond}', args)}
    rel_ids = set()
    for t, ids in (('node', node_ids), ('way', way_ids)):
        for cond, args in in_list('ref', ids):
            rel_ids |= {r[0] for r in DB.execute(f"SELECT relation_id FROM relation_members WHERE type = '{t}' AND {cond}", args)}
    for cond, args in in_list('ref', set(rel_ids)):
        rel_ids |= {r[0] for r in DB.execute(f"SELECT relation_id FROM relation_members WHERE type = 'relation' AND {cond}", args)}
    rels = [r for r in relations_json(rel_ids, False) if r.get('visible', True)]
    return with_users(nodes_json(all_nodes, False) + ways_json(way_ids, False) + rels)


# GET /api/0.6/map in one statement: the same elements as map_bbox(), each
# assembled as JSON by PostgreSQL, which also finds the nodes in the box
# through the index on their positions.
MAP_SQL = """
WITH bn AS (SELECT n.id FROM nodes n
            WHERE n.visible = 1 AND point(n.lon, n.lat) <@ box(point(:w, :s), point(:e, :n))),
     vw AS (SELECT DISTINCT wn.way_id AS id FROM bn JOIN way_nodes wn ON wn.node_id = bn.id
            JOIN ways w ON w.id = wn.way_id WHERE w.visible = 1),
     an AS (SELECT id FROM bn UNION SELECT wn.node_id FROM vw JOIN way_nodes wn ON wn.way_id = vw.id),
     r1 AS (SELECT m.relation_id AS id FROM bn JOIN relation_members m ON m.type = 'node' AND m.ref = bn.id
            UNION SELECT m.relation_id FROM vw JOIN relation_members m ON m.type = 'way' AND m.ref = vw.id),
     r2 AS (SELECT id FROM r1 UNION
            SELECT m.relation_id FROM r1 JOIN relation_members m ON m.type = 'relation' AND m.ref = r1.id),
     raw(k, j, tags) AS (
       -- nodes are most of it: their JSON is put together as text, which is quicker
       SELECT 0, '{"type": "node", "id": ' || n.id
                 || CASE WHEN n.visible = 1 THEN ', "lat": ' || n.lat || ', "lon": ' || n.lon ELSE '' END
                 || ', "timestamp": "' || n.timestamp || '", "version": ' || n.version || ', "changeset": ' || n.changeset
                 || CASE WHEN n.visible = 1 THEN '' ELSE ', "visible": false' END
                 || ', "user": ' || to_json(COALESCE(u.display_name, :sys))::text || ', "uid": ' || COALESCE(u.id, 1) || '}', n.tags
         FROM an JOIN nodes n ON n.id = an.id
         LEFT JOIN changesets c ON c.id = n.changeset LEFT JOIN users u ON u.id = c.user_id
       UNION ALL
       SELECT 1, json_build_object('type', 'way', 'id', w.id,
                                   'nodes', COALESCE((SELECT json_agg(node_id ORDER BY seq) FROM way_nodes WHERE way_id = w.id), '[]'),
                                   'timestamp', w.timestamp, 'version', w.version, 'changeset', w.changeset,
                                   'user', COALESCE(u.display_name, :sys), 'uid', COALESCE(u.id, 1))::text, w.tags
         FROM vw JOIN ways w ON w.id = vw.id
         LEFT JOIN changesets c ON c.id = w.changeset LEFT JOIN users u ON u.id = c.user_id
       UNION ALL
       SELECT 2, json_build_object('type', 'relation', 'id', r.id,
                                   'members', COALESCE((SELECT json_agg(json_build_object('type', type, 'ref', ref, 'role', role) ORDER BY seq)
                                                        FROM relation_members WHERE relation_id = r.id), '[]'),
                                   'timestamp', r.timestamp, 'version', r.version, 'changeset', r.changeset,
                                   'user', COALESCE(u.display_name, :sys), 'uid', COALESCE(u.id, 1))::text, r.tags
         FROM r2 JOIN relations r ON r.id = r2.id
         LEFT JOIN changesets c ON c.id = r.changeset LEFT JOIN users u ON u.id = c.user_id
         WHERE r.visible = 1)
-- the tags (JSON text already) go in as they are, before the closing brace
SELECT COALESCE('[' || string_agg(CASE WHEN tags IS NULL OR tags IN ('', '{}') THEN j
                                       ELSE left(j, -1) || ', "tags": ' || tags || '}' END, ',' ORDER BY k) || ']', '[]')
  FROM raw
"""


def map_bbox_json(minlon, minlat, maxlon, maxlat):
    """map_bbox() as JSON text (the elements array), built by PostgreSQL."""
    return DB.execute(MAP_SQL, {'s': minlat, 'n': maxlat, 'w': minlon, 'e': maxlon, 'sys': osmdb.SYSTEM_USER}).fetchone()[0]


def full(kind, i):
    """A way with its nodes, a relation with its members (and their nodes)."""
    if kind == 'way':
        w = ways_json([i])
        if not w: return None
        return nodes_json(w[0].get('nodes', [])) + w
    r = relations_json([i])
    if not r: return None
    mem = r[0].get('members', [])
    ways = ways_json([m['ref'] for m in mem if m['type'] == 'way'])
    nids = {m['ref'] for m in mem if m['type'] == 'node'} | {n for w in ways for n in w.get('nodes', [])}
    return nodes_json(nids) + ways + relations_json([m['ref'] for m in mem if m['type'] == 'relation']) + r


def parents(kind, i):
    """Visible ways and relations that use this element."""
    out = []
    if kind == 'node':
        out += [('way', r[0]) for r in DB.execute('SELECT DISTINCT w.id FROM way_nodes wn JOIN ways w ON w.id = wn.way_id WHERE wn.node_id = ? AND w.visible = 1', (i,))]
    out += [('relation', r[0]) for r in DB.execute('SELECT DISTINCT r.id FROM relation_members m JOIN relations r ON r.id = m.relation_id WHERE m.type = ? AND m.ref = ? AND r.visible = 1', (kind, i))]
    return out


# ---------- history ----------

def history(kind, i):
    """Every version of an element, oldest first, in the API's JSON form."""
    out = []
    for r in rows(f'SELECT * FROM {kind}_history WHERE id = ? ORDER BY version', (i,)):
        extra = {}
        if r['visible']:
            if kind == 'node': extra = {'lat': r['lat'], 'lon': r['lon']}
            elif kind == 'way': extra = {'nodes': json.loads(r['nodes'])}
            else: extra = {'members': [{'type': t, 'ref': ref, 'role': role} for t, ref, role in json.loads(r['members'])]}
        out.append(element(kind, r, extra))
    cur = current(kind, [i])
    return with_users(out + [{k: v for k, v in e.items() if k not in ('user', 'uid')} for e in cur])


def version(kind, i, v):
    return next((e for e in history(kind, i) if e['version'] == v), None)


def archive(kind, i):
    """Copies an element's current version into its history table, before an
    edit replaces it."""
    if kind == 'node':
        DB.execute('INSERT INTO node_history SELECT id, version, lat, lon, visible, tags, changeset, timestamp FROM nodes WHERE id = ? ON CONFLICT DO NOTHING', (i,))
    elif kind == 'way':
        nds = [r[0] for r in DB.execute('SELECT node_id FROM way_nodes WHERE way_id = ? ORDER BY seq', (i,))]
        DB.execute('INSERT INTO way_history SELECT id, version, visible, tags, changeset, timestamp, ? FROM ways WHERE id = ? ON CONFLICT DO NOTHING', (json.dumps(nds), i))
    else:
        mem = [list(r) for r in DB.execute('SELECT type, ref, role FROM relation_members WHERE relation_id = ? ORDER BY seq', (i,))]
        DB.execute('INSERT INTO relation_history SELECT id, version, visible, tags, changeset, timestamp, ? FROM relations WHERE id = ? ON CONFLICT DO NOTHING', (json.dumps(mem), i))


# ---------- changesets ----------

def changeset_json(r):
    uid, name = changeset_users([r['id']]).get(r['id'], (1, osmdb.SYSTEM_USER))
    out = {'type': 'changeset', 'id': r['id'], 'created_at': r['created'], 'open': r['closed'] is None,
           'comments_count': 0, 'changes_count': r['num_changes'], 'user': name, 'uid': uid,
           'tags': osmdb.tags_of(r['tags'])}
    if r['closed']: out['closed_at'] = r['closed']
    if r['min_lat'] is not None:
        out.update(minlat=r['min_lat'], minlon=r['min_lon'], maxlat=r['max_lat'], maxlon=r['max_lon'])
    return out


def changeset_row(i):
    r = rows('SELECT * FROM changesets WHERE id = ?', (i,))
    return r[0] if r else None


def changeset_contents(cs, limit=500, offset=0):
    """(kind, id, version, action) of what a changeset did, by kind and id.
    Each kind's current and earlier versions are read in index order only up
    to the page asked for, so the first pages of an import with a million
    elements need no sort of them all."""
    out = []
    for kind in sorted(KINDS):
        if len(out) >= limit: break
        n = offset + limit - len(out)                # each table read in index order only as far as the page reaches
        got = DB.execute(f'''SELECT id, version, visible FROM (
                                (SELECT id, version, visible FROM {kind}s WHERE changeset = ? ORDER BY id, version LIMIT ?)
                                UNION ALL
                                (SELECT id, version, visible FROM {kind}_history WHERE changeset = ? ORDER BY id, version LIMIT ?)) x
                              ORDER BY id, version LIMIT ? OFFSET ?''', (cs, n, cs, n, limit - len(out), offset)).fetchall()
        if got: offset = 0
        elif offset:                                 # all of this kind lie before the page
            n = DB.execute(f'''SELECT (SELECT COUNT(*) FROM {kind}s WHERE changeset = ?)
                                    + (SELECT COUNT(*) FROM {kind}_history WHERE changeset = ?)''', (cs, cs)).fetchone()[0]
            offset = max(0, offset - n)
        out += [(kind, i, v, 'delete' if not vis else 'create' if v == 1 else 'modify') for i, v, vis in got]
    return out


# ---------- writing ----------

class Conflict(Exception):
    def __init__(self, code, msg): super().__init__(msg); self.code = code


def upload(cs, xml_text):
    """Applies an osmChange document in changeset cs; returns the diffResult.
    The caller holds a transaction and rolls it back on Conflict."""
    doc = ET.fromstring(xml_text)
    placeholder = {k: {} for k in KINDS}
    result = []
    ts = osmdb.now()
    box = [None, None, None, None]                  # min_lat, max_lat, min_lon, max_lon
    def grow(lat, lon):
        box[0] = lat if box[0] is None else min(box[0], lat); box[1] = lat if box[1] is None else max(box[1], lat)
        box[2] = lon if box[2] is None else min(box[2], lon); box[3] = lon if box[3] is None else max(box[3], lon)
    def grow_node(n):
        r = DB.execute('SELECT lat, lon FROM nodes WHERE id = ?', (n,)).fetchone()
        if r: grow(*r)
    def real(kind, i):
        i = int(i)
        if i < 0:
            if i not in placeholder[kind]: raise Conflict(400, f'Placeholder {kind} {i} not found')
            return placeholder[kind][i]
        return i
    def tags(el): return {t.get('k'): t.get('v') for t in el.findall('tag')} or None
    def check_version(kind, i, el):
        row = DB.execute(f'SELECT version, visible FROM {kind}s WHERE id = ?', (i,)).fetchone()
        if not row: raise Conflict(404, f'The {kind} with the id {i} was not found')
        if int(el.get('version')) != row[0]:
            raise Conflict(409, f'Version mismatch: Provided {el.get("version")}, server had: {row[0]} of {kind.capitalize()} {i}')
        return row
    def write(kind, i, el, ver, create):
        t = tags(el); tj = json.dumps(t) if t else None
        if kind == 'node':
            lat, lon = float(el.get('lat')), float(el.get('lon'))
            if not (-90 <= lat <= 90 and -180 <= lon <= 180): raise Conflict(400, f'Node {i} is outside the world')
            if create: DB.execute('INSERT INTO nodes (id, lat, lon, version, visible, tags, changeset, timestamp) VALUES (?,?,?,?,1,?,?,?)', (i, lat, lon, ver, tj, cs, ts))
            else: DB.execute('UPDATE nodes SET lat=?, lon=?, version=?, visible=1, tags=?, changeset=?, timestamp=? WHERE id=?', (lat, lon, ver, tj, cs, ts, i))
            if not osmdb.is_pg(DB):                 # SQLite keeps the positions in an R-tree of their own
                DB.execute('DELETE FROM node_box WHERE id = ?', (i,))
                DB.execute('INSERT INTO node_box VALUES (?,?,?,?,?)', (i, lat, lat, lon, lon))
            grow(lat, lon)
        elif kind == 'way':
            nds = [real('node', nd.get('ref')) for nd in el.findall('nd')]
            if len(nds) < 2: raise Conflict(412, f'Way {i} must have at least two nodes')
            for n in set(nds):
                v = DB.execute('SELECT visible FROM nodes WHERE id = ?', (n,)).fetchone()
                if not v or not v[0]: raise Conflict(412, f'Way {i} requires the nodes with id in ({n}), which either do not exist, or are not visible.')
            if create: DB.execute('INSERT INTO ways (id, version, visible, tags, changeset, timestamp) VALUES (?,?,1,?,?,?)', (i, ver, tj, cs, ts))
            else: DB.execute('UPDATE ways SET version=?, visible=1, tags=?, changeset=?, timestamp=? WHERE id=?', (ver, tj, cs, ts, i))
            DB.execute('DELETE FROM way_nodes WHERE way_id = ?', (i,))
            DB.executemany('INSERT INTO way_nodes VALUES (?,?,?)', [(i, s, n) for s, n in enumerate(nds)])
            for n in nds[::max(1, len(nds) // 20)] + nds[-1:]: grow_node(n)
        else:
            if any(m.get('type') not in KINDS for m in el.findall('member')):
                raise Conflict(400, f'Relation {i}: a member must be a node, way or relation')
            mem = [(m.get('type'), real(m.get('type'), m.get('ref')), m.get('role') or '') for m in el.findall('member')]
            for t, r, _ in mem:
                v = DB.execute(f'SELECT visible FROM {t}s WHERE id = ?', (r,)).fetchone()
                if not v or not v[0]: raise Conflict(412, f'Relation {i} requires the {t} with id {r}, which either does not exist, or is not visible.')
            if create: DB.execute('INSERT INTO relations (id, version, visible, tags, changeset, timestamp) VALUES (?,?,1,?,?,?)', (i, ver, tj, cs, ts))
            else: DB.execute('UPDATE relations SET version=?, visible=1, tags=?, changeset=?, timestamp=? WHERE id=?', (ver, tj, cs, ts, i))
            DB.execute('DELETE FROM relation_members WHERE relation_id = ?', (i,))
            DB.executemany('INSERT INTO relation_members VALUES (?,?,?,?,?)', [(i, s, t, r, role) for s, (t, r, role) in enumerate(mem)])
    touched = {k: set() for k in KINDS}
    dirty = []                                      # boxes whose map tiles change
    def node_was(i):
        r = DB.execute('SELECT lat, lon FROM nodes WHERE id = ?', (i,)).fetchone()
        if r: dirty.append((r[0], r[0], r[1], r[1]))
    def used(kind, i):
        if kind == 'node' and DB.execute('SELECT 1 FROM way_nodes wn JOIN ways w ON w.id = wn.way_id WHERE wn.node_id = ? AND w.visible = 1 LIMIT 1', (i,)).fetchone():
            return True
        return bool(DB.execute('SELECT 1 FROM relation_members m JOIN relations r ON r.id = m.relation_id WHERE m.type = ? AND m.ref = ? AND r.visible = 1 LIMIT 1', (kind, i)).fetchone())
    for block in doc:
        action = block.tag
        for el in block:
            kind = el.tag
            if kind not in placeholder: continue
            if action == 'create':
                old = int(el.get('id'))
                # ids are never reused, not even those of deleted elements
                new = DB.execute(f'SELECT GREATEST(COALESCE((SELECT MAX(id) FROM {kind}s), 0), COALESCE((SELECT MAX(id) FROM {kind}_history), 0)) + 1').fetchone()[0]
                placeholder[kind][old] = new
                write(kind, new, el, 1, True)
                touched[kind].add(new)
                result.append((kind, old, new, 1))
            elif action == 'modify':
                i = real(kind, el.get('id'))
                row = check_version(kind, i, el)
                if kind == 'node': node_was(i)
                archive(kind, i)
                write(kind, i, el, row[0] + 1, False)
                touched[kind].add(i)
                result.append((kind, int(el.get('id')), i, row[0] + 1))
            elif action == 'delete':
                i = real(kind, el.get('id'))
                row = check_version(kind, i, el)
                if not row[1]: raise Conflict(410, f'The {kind} with the id {i} has already been deleted')
                if used(kind, i):
                    if block.get('if-unused') is not None:
                        result.append((kind, int(el.get('id')), i, row[0])); continue
                    raise Conflict(412, f'{kind.capitalize()} {i} is still used.')
                if kind == 'node': grow_node(i); node_was(i)
                archive(kind, i)
                touched[kind].add(i)
                DB.execute(f'UPDATE {kind}s SET visible = 0, version = ?, changeset = ?, timestamp = ? WHERE id = ?', (row[0] + 1, cs, ts, i))
                if kind == 'node' and not osmdb.is_pg(DB): DB.execute('DELETE FROM node_box WHERE id = ?', (i,))
                result.append((kind, int(el.get('id')), None, None))
    # extents of everything that changed shape, for the map tiles
    ways = set(touched['way'])
    for cond, args in in_list('node_id', touched['node']):
        ways |= {r[0] for r in DB.execute(f'SELECT DISTINCT way_id FROM way_nodes WHERE {cond}', args)}
    for w in ways:
        dirty.extend(b for b in osmdb.way_box(DB, w) if b)
    rels = set(touched['relation'])
    for t, ids in (('way', ways), ('node', touched['node'])):
        for cond, args in in_list('ref', ids):
            rels |= {r[0] for r in DB.execute(f"SELECT DISTINCT relation_id FROM relation_members WHERE type = '{t}' AND {cond}", args)}
    for r in rels:
        dirty.extend(b for b in osmdb.relation_box(DB, r) if b)
    for n in touched['node']:
        row = DB.execute('SELECT lat, lon, visible FROM nodes WHERE id = ?', (n,)).fetchone()
        if row and row[2]: dirty.append((row[0], row[0], row[1], row[1]))
    global last_dirty
    last_dirty = dirty
    changed = sum(1 for r in result)
    if box[0] is not None:
        DB.execute('''UPDATE changesets SET min_lat = LEAST(COALESCE(min_lat, :a), :a), max_lat = GREATEST(COALESCE(max_lat, :b), :b),
                      min_lon = LEAST(COALESCE(min_lon, :c), :c), max_lon = GREATEST(COALESCE(max_lon, :d), :d) WHERE id = :cs''',
                   {'a': box[0], 'b': box[1], 'c': box[2], 'd': box[3], 'cs': cs})
    DB.execute('UPDATE changesets SET num_changes = num_changes + ? WHERE id = ?', (changed, cs))
    out = ET.Element('diffResult', version='0.6', generator='OpenGTAMap')
    for kind, old, new, ver in result:
        a = {'old_id': str(old)}
        if new is not None: a.update(new_id=str(new), new_version=str(ver))
        ET.SubElement(out, kind, a)
    return ET.tostring(out, encoding='unicode')


# ---------- elements still to check ----------

# ml/map_import.py tags what the models drew ogm:review=model; a mapper
# removes the tag once the element is right (the editor's "Checked" button)
REVIEW_LIKE = '%"ogm:review": %'


def review_count():
    w = DB.execute('SELECT COUNT(*) FROM ways WHERE visible = 1 AND tags LIKE ?', (REVIEW_LIKE,)).fetchone()[0]
    r = DB.execute('SELECT COUNT(*) FROM relations WHERE visible = 1 AND tags LIKE ?', (REVIEW_LIKE,)).fetchone()[0]
    return {'ways': w, 'relations': r, 'total': w + r}


REVIEW_KINDS = (('road', 'Roads'), ('rail', 'Railways'), ('building', 'Buildings'), ('water', 'Water'), ('land', 'Land cover'))
_progress = {'at': 0, 'data': None}


def review_kind(t):
    if t.get('building'): return 'building'
    if t.get('highway') and t.get('area') != 'yes': return 'road'
    if t.get('railway'): return 'rail'
    if t.get('natural') == 'water': return 'water'
    return 'land'


def review_progress():
    """How much of what the models drew mappers have checked, per kind. Left:
    elements that still carry ogm:review. Checked: elements whose tag a mapper
    removed, or that a mapper deleted, while they carried it (what an import
    removed, or split off as a new piece, counts for neither). Total = left +
    checked. Counted at most once a minute."""
    import time
    from collections import defaultdict
    if _progress['data'] and time.time() - _progress['at'] < 60: return _progress['data']
    imports = {i for (i,) in DB.execute("SELECT id FROM users WHERE display_name = 'OpenGTAMap import'")}
    by = dict(DB.execute('SELECT id, user_id FROM changesets'))
    left = {k: 0 for k, _ in REVIEW_KINDS}; checked = dict(left)
    for table, hist in (('ways', 'way_history'), ('relations', 'relation_history')):
        for (t,) in DB.execute(f'SELECT tags FROM {table} WHERE visible = 1 AND tags LIKE ?', (REVIEW_LIKE,)):
            left[review_kind(json.loads(t))] += 1
        ever = {i for (i,) in DB.execute(f'SELECT id FROM {hist} WHERE tags LIKE ?', (REVIEW_LIKE,))}
        versions = defaultdict(list)
        for q in (f'SELECT id, version, visible, tags, changeset FROM {hist}', f'SELECT id, version, visible, tags, changeset FROM {table}'):
            for i, v, vis, t, cs in DB.execute(q):
                if i in ever: versions[i].append((v, vis, t, cs))
        for i, vs in versions.items():
            vs.sort()
            for (_, vis0, t0, _), (_, vis1, t1, cs1) in zip(vs, vs[1:]):
                was = vis0 and t0 and '"ogm:review": ' in t0
                now = vis1 and t1 and '"ogm:review": ' in t1
                if was and not now and by.get(cs1) not in imports:
                    checked[review_kind(json.loads(t0))] += 1
                    break
    kinds = [{'kind': k, 'label': label, 'total': left[k] + checked[k], 'left': left[k], 'checked': checked[k]} for k, label in REVIEW_KINDS]
    T = sum(k['total'] for k in kinds); L = sum(k['left'] for k in kinds)
    data = {'total': T, 'left': L, 'checked': T - L, 'kinds': kinds}
    _progress.update(at=time.time(), data=data)
    return data


# how sure each unchecked element is (ml/review_score.py): {"w12": [score, kind]}
SCORES_PATH = None
_scores = {'mtime': None, 'data': {}}
SURE = 0.9


def review_scores():
    """The scores file, read again when it changes."""
    import os
    try: m = os.path.getmtime(SCORES_PATH) if SCORES_PATH else None
    except OSError: m = None
    if m != _scores['mtime']:
        try: _scores['data'] = json.load(open(SCORES_PATH)) if m else {}
        except (OSError, ValueError): _scores['data'] = {}
        _scores['mtime'] = m
    return _scores['data']


def review_next(lat, lon, exclude=(), order='near'):
    """The unchecked way or relation whose middle lies nearest to lat/lon,
    leaving out the ids in exclude ('w12', 'r3'). With order='doubt' the
    least sure one (ml/review_score.py) within about 2 km instead, nearest
    first among equals; further out only if nothing is left there."""
    ex = set(exclude)
    scores = review_scores() if order == 'doubt' else {}
    d = 0.02 if scores else 0.002                    # about 2.2 km / 220 m, then 4 times wider each round
    while True:
        best = None
        for kind, table in (('way', 'way_box'), ('relation', 'relation_box')):
            cond, args = osmdb.boxes_touching(DB, 'b', lat - d, lat + d, lon - d, lon + d)
            for i, a, b, c, e in DB.execute(f'''SELECT x.id, b.minlat, b.maxlat, b.minlon, b.maxlon FROM {table} b JOIN {kind}s x ON x.id = b.id
                                              WHERE {cond} AND x.visible = 1 AND x.tags LIKE ?''', (*args, REVIEW_LIKE)):
                key = kind[0] + str(i)
                if key in ex: continue
                clat, clon = (a + b) / 2, (c + e) / 2
                dist = ((clat - lat) ** 2 + (clon - lon) ** 2) ** 0.5
                rank = (round(scores.get(key, [0.5])[0], 2), dist) if scores else (dist,)
                if best is None or rank < best[0]: best = (rank, kind, i, clat, clon, dist)
        if best and (best[5] <= d or d > 1): break
        if d > 1: return None
        d *= 4
    out = {'type': best[1], 'id': best[2], 'lat': best[3], 'lon': best[4]}
    if scores: out['score'] = scores.get(best[1][0] + str(best[2]), [None])[0]
    return out


def review_sure(minlon, minlat, maxlon, maxlat, limit=2000):
    """The unchecked ways and relations within the box that score SURE or more."""
    scores = review_scores()
    out = []
    for kind, table in (('way', 'way_box'), ('relation', 'relation_box')):
        cond, args = osmdb.boxes_inside(DB, 'b', minlat, maxlat, minlon, maxlon)
        for (i,) in DB.execute(f'''SELECT x.id FROM {table} b JOIN {kind}s x ON x.id = b.id
                                   WHERE {cond} AND x.visible = 1 AND x.tags LIKE ? ORDER BY x.id''', (*args, REVIEW_LIKE)):
            key = kind[0] + str(i)
            if scores.get(key, [0])[0] >= SURE: out.append(key)
            if len(out) >= limit: return out
    return out


# ---------- geometry for the website ----------

def geometry(kind, i):
    """GeoJSON geometry of an element's current version (or None)."""
    if kind == 'node':
        r = DB.execute('SELECT lat, lon, visible FROM nodes WHERE id = ?', (i,)).fetchone()
        return {'type': 'Point', 'coordinates': [r[1], r[0]]} if r and r[2] else None
    if kind == 'way':
        pts = DB.execute('SELECT n.lon, n.lat FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id WHERE wn.way_id = ? ORDER BY wn.seq', (i,)).fetchall()
        v = DB.execute('SELECT visible FROM ways WHERE id = ?', (i,)).fetchone()
        if not pts or not v or not v[0]: return None
        return {'type': 'LineString', 'coordinates': [list(p) for p in pts]}
    lines = []
    for t, ref in DB.execute('SELECT type, ref FROM relation_members WHERE relation_id = ? ORDER BY seq', (i,)):
        g = geometry(t, ref) if t != 'relation' else None
        if g and g['type'] == 'LineString': lines.append(g['coordinates'])
        elif g and g['type'] == 'Point': lines.append([g['coordinates'], g['coordinates']])
    return {'type': 'MultiLineString', 'coordinates': lines} if lines else None
