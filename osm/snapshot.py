#!/usr/bin/env python3
"""A SQLite copy of the map, for the scripts in ml/ and tools/.

    python3 osm/snapshot.py OUT.db [--db POSTGRESQL_URL]

The scripts read the map from a SQLite file (connect_sqlite() in osmdb.py
has its tables); this writes one from the live database, as the database
was when the copy began: every node, way and relation with its history, the
changesets, the extents (node_box, way_box, relation_box) and, of the
accounts, only the id, display name, role and status. No e-mail addresses,
passwords, profile texts or sessions. OUT.db is replaced only once the copy
is complete.
"""
import argparse, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import osmdb

BATCH = 20000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--db', default=None, help='the PostgreSQL database (default: OGM_DATABASE_URL)')
    a = ap.parse_args()
    write(osmdb.connect(a.db, max_size=2), a.out)


def write(db, out):
    part = out + '.part'
    for f in (part, part + '-wal', part + '-shm'):
        if os.path.exists(f): os.remove(f)
    t0 = time.time()
    dst = osmdb.connect_sqlite(part)
    dst.execute('PRAGMA synchronous = OFF')
    dst.execute('BEGIN')
    dst.execute('DELETE FROM users')                       # the system account comes over with the others
    tables = [(t, None) for t in osmdb.MAP_TABLES] + [('users', ['id', 'display_name', 'created', 'role', 'status']),
                                                       ('way_box', None), ('relation_box', None)]
    with db.snapshot():
        for table, cols in tables:
            if cols is None:
                cols = [r[0] for r in db.execute('SELECT column_name FROM information_schema.columns WHERE table_name = ? ORDER BY ordinal_position', (table,))]
            insert = f'INSERT INTO {table} ({", ".join(cols)}) VALUES ({", ".join("?" * len(cols))})'
            batch, n = [], 0
            for row in db.stream(f'SELECT {", ".join(cols)} FROM {table} ORDER BY 1'):
                batch.append(row)
                if len(batch) >= BATCH: dst.executemany(insert, batch); n += len(batch); batch = []
            dst.executemany(insert, batch); n += len(batch)
            print(f'{table}: {n} rows', flush=True)
    dst.execute('INSERT INTO node_box SELECT id, lat, lat, lon, lon FROM nodes WHERE visible = 1')
    dst.execute('COMMIT')
    dst.execute('PRAGMA journal_mode = DELETE')            # one file, to copy or compress
    dst.close()
    os.replace(part, out)
    print(f'{out}: {os.path.getsize(out) / 1e6:.0f} MB in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
