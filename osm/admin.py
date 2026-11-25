#!/usr/bin/env python3
"""Administration of the map database from the command line.

    python3 osm/admin.py users                       # list accounts
    python3 osm/admin.py role NAME admin|moderator|user
    python3 osm/admin.py suspend NAME | unsuspend NAME
    python3 osm/admin.py reassign FROM_NAME TO_NAME  # move every changeset of one account to another
    python3 osm/admin.py rename OLD_NAME NEW_NAME
    python3 osm/admin.py reset-link NAME [--base https://opengtamap.org]
                                                     # one-time link (24 h) to set the password

Safe to run while the server is running (SQLite in WAL mode). Suspending
logs the account out everywhere.
"""
import argparse, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import osmdb, auth


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--db', default=os.path.join(HERE, 'leonida.db'))
    ap.add_argument('command', choices=['users', 'role', 'suspend', 'unsuspend', 'reassign', 'rename', 'reset-link'])
    ap.add_argument('--base', default='https://opengtamap.org')
    ap.add_argument('args', nargs='*')
    a = ap.parse_args()
    db = osmdb.connect(a.db)
    def need(name):
        u = auth.user_by(db, display_name=name)
        if not u: sys.exit(f'No account named {name!r}')
        return u
    if a.command == 'users':
        for i, name, role, status, created in db.execute('SELECT id, display_name, role, status, created FROM users ORDER BY id'):
            n = db.execute('SELECT COUNT(*) FROM changesets WHERE user_id = ?', (i,)).fetchone()[0]
            print(f'{i:5d}  {name:30s} {role:10s} {status:10s} {created}  {n} changesets')
    elif a.command == 'role':
        u = need(a.args[0]); role = a.args[1]
        if role not in ('admin', 'moderator', 'user'): sys.exit('role must be admin, moderator or user')
        db.execute('UPDATE users SET role = ? WHERE id = ?', (role, u['id'])); print(f'{u["display_name"]} is now {role}')
    elif a.command in ('suspend', 'unsuspend'):
        u = need(a.args[0])
        db.execute('UPDATE users SET status = ? WHERE id = ?', ('suspended' if a.command == 'suspend' else 'active', u['id']))
        if a.command == 'suspend':
            db.execute('DELETE FROM sessions WHERE user_id = ?', (u['id'],))
            db.execute('DELETE FROM access_tokens WHERE user_id = ?', (u['id'],))
        print(f'{u["display_name"]}: {a.command}ed')
    elif a.command == 'reassign':
        src, dst = need(a.args[0]), need(a.args[1])
        n = db.execute('UPDATE changesets SET user_id = ? WHERE user_id = ?', (dst['id'], src['id'])).rowcount
        print(f'{n} changesets moved from {src["display_name"]} to {dst["display_name"]}')
    elif a.command == 'rename':
        u = need(a.args[0]); new = a.args[1]
        if not auth.NAME_RE.match(new): sys.exit('Not a valid display name')
        other = auth.user_by(db, display_name=new)
        if other and other['id'] != u['id']: sys.exit(f'{new!r} is taken')
        db.execute('UPDATE users SET display_name = ? WHERE id = ?', (new, u['id'])); print(f'{u["display_name"]} is now {new}')
    elif a.command == 'reset-link':
        u = need(a.args[0])
        if u['role'] == 'system': sys.exit('The system account cannot log in')
        print(f'{a.base.rstrip("/")}/reset/{auth.new_reset(db, u["id"])}')


if __name__ == '__main__':
    main()
