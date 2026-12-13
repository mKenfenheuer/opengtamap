#!/usr/bin/env python3
"""Copies a SQLite map database into an empty PostgreSQL database.

    python3 osm/pg_import.py leonida.db [--db POSTGRESQL_URL]

For the move from SQLite (the database the server used before) and for a
map that tools/merge_world.py built. Every table comes over with every row
and column; the extents of the ways and relations (way_box, relation_box)
are computed afresh from the nodes. It refuses to write into a database that
holds a map already, and it checks the row counts at the end.
"""
import argparse, os, sqlite3, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import osmdb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sqlite')
    ap.add_argument('--db', default=None, help='the PostgreSQL database (default: OGM_DATABASE_URL)')
    a = ap.parse_args()
    if not os.path.exists(a.sqlite): sys.exit(f'{a.sqlite} not found')
    try:                                                       # what is still in the write-ahead log, into the file
        w = sqlite3.connect(a.sqlite); w.execute('PRAGMA wal_checkpoint(TRUNCATE)'); w.close()
    except sqlite3.Error:
        pass
    src = sqlite3.connect(f'file:{os.path.abspath(a.sqlite)}?mode=ro', uri=True)
    db = osmdb.connect(a.db, max_size=2)
    if db.execute('SELECT 1 FROM nodes LIMIT 1').fetchone() or db.execute('SELECT 1 FROM changesets LIMIT 1').fetchone():
        sys.exit('The PostgreSQL database holds a map already: nothing copied')
    have = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    t0 = time.time()
    counts = {}
    with db.write():
        db.execute('DELETE FROM users')                       # the system account connect() put there; it comes over too
        for table in osmdb.MAP_TABLES + osmdb.ACCOUNT_TABLES:
            if table not in have: print(f'{table}: not in {a.sqlite}, left empty'); continue
            pg_cols = [r[0] for r in db.execute('SELECT column_name FROM information_schema.columns WHERE table_name = ? ORDER BY ordinal_position', (table,))]
            cols = [r[1] for r in src.execute(f'PRAGMA table_info({table})') if r[1] in pg_cols]
            n = 0
            with db.conn().cursor().copy(f'COPY {table} ({", ".join(cols)}) FROM STDIN') as cp:
                for row in src.execute(f'SELECT {", ".join(cols)} FROM {table}'):
                    cp.write_row(row); n += 1
            counts[table] = n
            print(f'{table}: {n} rows ({time.time() - t0:.0f} s)', flush=True)
        db.execute('''INSERT INTO way_box SELECT wn.way_id, MIN(n.lat), MAX(n.lat), MIN(n.lon), MAX(n.lon)
                      FROM way_nodes wn JOIN nodes n ON n.id = wn.node_id JOIN ways w ON w.id = wn.way_id
                      WHERE w.visible = 1 GROUP BY wn.way_id''')
        for (r,) in db.execute('SELECT id FROM relations WHERE visible = 1 ORDER BY id').fetchall():
            osmdb.relation_box(db, r)
        osmdb.fix_sequences(db)
        for table, n in counts.items():
            got = db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
            if got != n: raise SystemExit(f'{table}: {got} rows arrived of {n}: nothing copied')
    db.execute('ANALYZE')
    boxes = [db.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in ('way_box', 'relation_box')]
    print(f'done in {time.time() - t0:.0f} s: {sum(counts.values())} rows; extents of {boxes[0]} ways and {boxes[1]} relations')


if __name__ == '__main__':
    main()
