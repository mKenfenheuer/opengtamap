"""The map database: OpenStreetMap data with users, changesets and history.

Nodes, ways and relations with tags and versions, exactly the OSM data model,
so the iD editor can work on it through server.py and the standard OSM tools
(osmium, tilemaker, planetiler) can read its export. Coordinates are the
map's own (data/crs.json): lon = X / 111320, lat = Y / 111320 in in-game
metres.

History works as on openstreetmap.org: the tables nodes, ways and relations
hold every element's current version; when an edit replaces or deletes a
version, the version it replaces moves to node_history, way_history or
relation_history first. So an element's history is its rows there plus its
current row, and nothing is ever lost.

Every changeset belongs to a user; changeset 1 is the vectorised import and
belongs to the system user "OpenGTAMap import" (id 1).
"""
import json, sqlite3, threading, time

SCHEMA = '''
CREATE TABLE IF NOT EXISTS nodes (id INTEGER PRIMARY KEY, lat REAL NOT NULL, lon REAL NOT NULL,
    version INTEGER NOT NULL DEFAULT 1, visible INTEGER NOT NULL DEFAULT 1, tags TEXT,
    changeset INTEGER NOT NULL DEFAULT 1, timestamp TEXT NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS node_box USING rtree(id, minlat, maxlat, minlon, maxlon);
CREATE TABLE IF NOT EXISTS ways (id INTEGER PRIMARY KEY, version INTEGER NOT NULL DEFAULT 1,
    visible INTEGER NOT NULL DEFAULT 1, tags TEXT, changeset INTEGER NOT NULL DEFAULT 1, timestamp TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS way_nodes (way_id INTEGER NOT NULL, seq INTEGER NOT NULL, node_id INTEGER NOT NULL,
    PRIMARY KEY (way_id, seq)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS way_nodes_node ON way_nodes(node_id);
CREATE TABLE IF NOT EXISTS relations (id INTEGER PRIMARY KEY, version INTEGER NOT NULL DEFAULT 1,
    visible INTEGER NOT NULL DEFAULT 1, tags TEXT, changeset INTEGER NOT NULL DEFAULT 1, timestamp TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS relation_members (relation_id INTEGER NOT NULL, seq INTEGER NOT NULL,
    type TEXT NOT NULL, ref INTEGER NOT NULL, role TEXT NOT NULL DEFAULT '', PRIMARY KEY (relation_id, seq)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS relation_members_ref ON relation_members(type, ref);
CREATE TABLE IF NOT EXISTS changesets (id INTEGER PRIMARY KEY, tags TEXT, created TEXT NOT NULL, closed TEXT);
-- extents of visible ways and relations, so a map tile finds every area that
-- covers it, also when none of its nodes lie inside
CREATE VIRTUAL TABLE IF NOT EXISTS way_box USING rtree(id, minlat, maxlat, minlon, maxlon);
CREATE VIRTUAL TABLE IF NOT EXISTS relation_box USING rtree(id, minlat, maxlat, minlon, maxlon);

CREATE TABLE IF NOT EXISTS node_history (id INTEGER NOT NULL, version INTEGER NOT NULL, lat REAL, lon REAL,
    visible INTEGER NOT NULL, tags TEXT, changeset INTEGER NOT NULL, timestamp TEXT NOT NULL,
    PRIMARY KEY (id, version)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS way_history (id INTEGER NOT NULL, version INTEGER NOT NULL, visible INTEGER NOT NULL,
    tags TEXT, changeset INTEGER NOT NULL, timestamp TEXT NOT NULL, nodes TEXT NOT NULL,
    PRIMARY KEY (id, version)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS relation_history (id INTEGER NOT NULL, version INTEGER NOT NULL, visible INTEGER NOT NULL,
    tags TEXT, changeset INTEGER NOT NULL, timestamp TEXT NOT NULL, members TEXT NOT NULL,
    PRIMARY KEY (id, version)) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, display_name TEXT NOT NULL, email TEXT,
    pass_hash TEXT, created TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL DEFAULT 'user', status TEXT NOT NULL DEFAULT 'active');
CREATE UNIQUE INDEX IF NOT EXISTS users_name ON users(lower(display_name));
CREATE UNIQUE INDEX IF NOT EXISTS users_email ON users(lower(email));
CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, csrf TEXT NOT NULL,
    created TEXT NOT NULL, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS oauth_codes (code TEXT PRIMARY KEY, user_id INTEGER NOT NULL, client_id TEXT,
    redirect_uri TEXT, challenge TEXT, method TEXT, scope TEXT, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS password_resets (token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS email_tokens (token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, email TEXT NOT NULL,
    expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS access_tokens (token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, client_id TEXT,
    scope TEXT, created TEXT NOT NULL, session TEXT);
'''

# columns added to tables that existed before accounts and history
CHANGESET_COLUMNS = [('user_id', 'INTEGER NOT NULL DEFAULT 1'), ('min_lat', 'REAL'), ('max_lat', 'REAL'),
                     ('min_lon', 'REAL'), ('max_lon', 'REAL'), ('num_changes', 'INTEGER NOT NULL DEFAULT 0')]

INDEXES = '''
CREATE INDEX IF NOT EXISTS nodes_changeset ON nodes(changeset);
CREATE INDEX IF NOT EXISTS ways_changeset ON ways(changeset);
CREATE INDEX IF NOT EXISTS relations_changeset ON relations(changeset);
CREATE INDEX IF NOT EXISTS node_history_changeset ON node_history(changeset);
CREATE INDEX IF NOT EXISTS way_history_changeset ON way_history(changeset);
CREATE INDEX IF NOT EXISTS relation_history_changeset ON relation_history(changeset);
CREATE INDEX IF NOT EXISTS changesets_user ON changesets(user_id, id);
'''

SYSTEM_USER = 'OpenGTAMap import'


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def connect(path):
    db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=NORMAL')
    db.execute('PRAGMA foreign_keys=OFF')
    db.executescript(SCHEMA)
    migrate(db)
    return db


class ThreadDB:
    """The database for a multi-threaded server: every thread gets its own
    connection, so requests read side by side (WAL lets readers run while
    one writer writes) instead of queueing for a single connection. SQLite
    itself serialises the writers; a writer waits up to 30 s for its turn.
    connect() must have run once first (schema and migrations)."""

    def __init__(self, path):
        self.path = path
        self.local = threading.local()

    def conn(self):
        c = getattr(self.local, 'c', None)
        if c is None:
            c = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
            c.execute('PRAGMA busy_timeout = 30000')
            c.execute('PRAGMA synchronous = NORMAL')
            c.execute('PRAGMA foreign_keys = OFF')
            c.execute('PRAGMA temp_store = MEMORY')
            c.execute('PRAGMA cache_size = -32000')          # 32 MB per connection
            c.execute('PRAGMA mmap_size = 1073741824')       # read through the OS page cache, shared by all
            self.local.c = c
        return c

    def execute(self, *a): return self.conn().execute(*a)
    def executemany(self, *a): return self.conn().executemany(*a)
    def executescript(self, *a): return self.conn().executescript(*a)


def migrate(db):
    """Brings a database from before accounts and history up to date."""
    have = {r[1] for r in db.execute('PRAGMA table_info(changesets)')}
    for col, decl in CHANGESET_COLUMNS:
        if col not in have: db.execute(f'ALTER TABLE changesets ADD COLUMN {col} {decl}')
    db.executescript(INDEXES)
    # e-mail confirmation: the accounts from before it count as confirmed
    if 'email_verified' not in {r[1] for r in db.execute('PRAGMA table_info(users)')}:
        db.execute('ALTER TABLE users ADD COLUMN email_verified INTEGER NOT NULL DEFAULT 0')
        db.execute('UPDATE users SET email_verified = 1 WHERE email IS NOT NULL')
    # the address a reset link was mailed to (none for links an administrator hands out)
    if 'email' not in {r[1] for r in db.execute('PRAGMA table_info(password_resets)')}:
        db.execute('ALTER TABLE password_resets ADD COLUMN email TEXT')
    if not db.execute('SELECT 1 FROM way_box LIMIT 1').fetchone() and db.execute('SELECT 1 FROM ways LIMIT 1').fetchone():
        db.execute('BEGIN')
        db.execute('''INSERT INTO way_box SELECT wn.way_id, MIN(n.lat), MAX(n.lat), MIN(n.lon), MAX(n.lon)
                      FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id JOIN ways w ON w.id = wn.way_id
                      WHERE w.visible = 1 GROUP BY wn.way_id''')
        for (r,) in db.execute('SELECT id FROM relations WHERE visible = 1').fetchall():
            relation_box(db, r)
        db.execute('COMMIT')
    if not db.execute('SELECT 1 FROM users WHERE id = 1').fetchone():
        db.execute("INSERT INTO users (id, display_name, created, role, description) VALUES (1, ?, ?, 'system', ?)",
                   (SYSTEM_USER, now(), 'The map as vectorised from the GTADB map tiles (CC BY 4.0).'))


def way_box(db, i):
    """Recomputes a way's extent; returns (old, new) boxes as (minlat, maxlat, minlon, maxlon) or None."""
    old = db.execute('SELECT minlat, maxlat, minlon, maxlon FROM way_box WHERE id = ?', (i,)).fetchone()
    db.execute('DELETE FROM way_box WHERE id = ?', (i,))
    new = None
    if db.execute('SELECT visible FROM ways WHERE id = ?', (i,)).fetchone() == (1,):
        new = db.execute('''SELECT MIN(n.lat), MAX(n.lat), MIN(n.lon), MAX(n.lon) FROM way_nodes wn
                            JOIN nodes n ON n.id = wn.node_id WHERE wn.way_id = ?''', (i,)).fetchone()
        if new and new[0] is not None: db.execute('INSERT INTO way_box VALUES (?,?,?,?,?)', (i, *new))
        else: new = None
    return old, new


def relation_box(db, i):
    """Recomputes a relation's extent from its members (nodes, ways, and the
    extents of member relations); returns (old, new)."""
    old = db.execute('SELECT minlat, maxlat, minlon, maxlon FROM relation_box WHERE id = ?', (i,)).fetchone()
    db.execute('DELETE FROM relation_box WHERE id = ?', (i,))
    new = None
    if db.execute('SELECT visible FROM relations WHERE id = ?', (i,)).fetchone() == (1,):
        boxes = db.execute('''SELECT b.minlat, b.maxlat, b.minlon, b.maxlon FROM relation_members m JOIN way_box b ON b.id = m.ref
                              WHERE m.relation_id = ? AND m.type = 'way'
                              UNION ALL SELECT n.lat, n.lat, n.lon, n.lon FROM relation_members m JOIN nodes n ON n.id = m.ref
                              WHERE m.relation_id = ? AND m.type = 'node' AND n.visible = 1
                              UNION ALL SELECT b.minlat, b.maxlat, b.minlon, b.maxlon FROM relation_members m JOIN relation_box b ON b.id = m.ref
                              WHERE m.relation_id = ? AND m.type = 'relation' AND m.ref != ?''', (i, i, i, i)).fetchall()
        if boxes:
            new = (min(b[0] for b in boxes), max(b[1] for b in boxes), min(b[2] for b in boxes), max(b[3] for b in boxes))
            db.execute('INSERT INTO relation_box VALUES (?,?,?,?,?)', (i, *new))
    return old, new


def tags_of(text):
    return json.loads(text) if text else {}
