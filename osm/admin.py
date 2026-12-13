#!/usr/bin/env python3
"""Administration of the map database from the command line.

    python3 osm/admin.py users                       # list accounts
    python3 osm/admin.py role NAME admin|moderator|user
    python3 osm/admin.py suspend NAME | unsuspend NAME
    python3 osm/admin.py reassign FROM_NAME TO_NAME  # move every changeset of one account to another
    python3 osm/admin.py apply FILE.osc[.gz] --user NAME --comment TEXT [--unless KEY=VALUE]
                                                     # an osmChange file as one changeset of that account
    python3 osm/admin.py rename OLD_NAME NEW_NAME
    python3 osm/admin.py reset-link NAME [--base https://opengtamap.org]
                                                     # one-time link (24 h) to set the password
    python3 osm/admin.py erase NAME                  # delete an account's personal data (on request)
    python3 osm/admin.py confirm NAME                # count the account's e-mail address as confirmed
    python3 osm/admin.py mail-test ADDRESS           # send one test mail through the mail server, now

Safe to run while the server is running. The database is PostgreSQL
(OGM_DATABASE_URL, or libpq's PG* variables; --db overrides). Suspending
logs the account out everywhere. Erasing (as the privacy policy promises on
request) removes the e-mail address, password, profile text, sessions and
tokens and replaces the display name with deleted_user_ID; the account's
edits stay in the map and its history, as the ODbL needs them, under that
name. Backups still hold the old data for up to 14 days.
"""
import argparse, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import json
import osmdb, auth, api, tiles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--db', default=None, help='the PostgreSQL database (default: OGM_DATABASE_URL)')
    ap.add_argument('--data', default=os.environ.get('OGM_DATA') or HERE, help='the folder with vt-cache/ (map tiles to redraw)')
    ap.add_argument('command', choices=['users', 'role', 'suspend', 'unsuspend', 'reassign', 'rename', 'reset-link', 'apply', 'erase', 'confirm', 'mail-test'])
    ap.add_argument('--user')
    ap.add_argument('--comment', default='')
    ap.add_argument('--unless', metavar='KEY=VALUE', help='apply: do nothing if a visible way with this tag exists already')
    ap.add_argument('--base', default='https://opengtamap.org')
    ap.add_argument('args', nargs='*')
    a = ap.parse_args()
    db = osmdb.connect(a.db, max_size=2)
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
    elif a.command == 'apply':
        if not a.user: sys.exit('--user is required')
        u = need(a.user)
        if a.unless:
            k, v = a.unless.split('=', 1)
            if db.execute('SELECT 1 FROM ways WHERE visible = 1 AND tags LIKE ? LIMIT 1', (f'%{json.dumps(k)}: {json.dumps(v)}%',)).fetchone():
                print(f'nothing to do: there are ways tagged {a.unless} already'); return
        path = a.args[0]
        if path.endswith('.gz'):
            import gzip; text = gzip.open(path, 'rt', encoding='utf-8').read()
        else:
            text = open(path, encoding='utf-8').read()
        api.DB = db
        with db.write():
            cs = db.execute('INSERT INTO changesets (tags, created, user_id) VALUES (?, ?, ?) RETURNING id',
                            (json.dumps({'comment': a.comment, 'created_by': 'OpenGTAMap admin.py'}), osmdb.now(), u['id'])).fetchone()[0]
            api.upload(cs, text)
            db.execute('UPDATE changesets SET closed = ? WHERE id = ?', (osmdb.now(), cs))
        cache = os.environ.get('OGM_VT_CACHE') or os.path.join(os.path.abspath(a.data), 'vt-cache')
        n = tiles.invalidate(cache, api.last_dirty) if os.path.isdir(cache) else 0
        print(f'changeset {cs} by {u["display_name"]}: {db.execute("SELECT num_changes FROM changesets WHERE id = ?", (cs,)).fetchone()[0]} changes, {n} map tiles to redraw')
    elif a.command == 'erase':
        u = need(a.args[0]); i = u['id']
        db.execute("UPDATE users SET display_name = ?, email = NULL, pass_hash = NULL, description = '', status = 'deleted' WHERE id = ?",
                   (f'deleted_user_{i}', i))
        for table in ('sessions', 'access_tokens', 'oauth_codes', 'password_resets', 'email_tokens'):
            db.execute(f'DELETE FROM {table} WHERE user_id = ?', (i,))
        print(f'{u["display_name"]}: personal data erased, edits kept as deleted_user_{i}')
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
    elif a.command == 'confirm':
        u = need(a.args[0])
        if not u['email']: sys.exit(f'{u["display_name"]} has no e-mail address')
        db.execute('UPDATE users SET email_verified = 1 WHERE id = ?', (u['id'],)); print(f'{u["display_name"]}: e-mail address confirmed')
    elif a.command == 'mail-test':
        import mail
        if not (mail.HOST and mail.PASSWORD): sys.exit('No mail server configured (OGM_MAIL_CONFIG): nothing would be sent')
        err = mail.deliver(mail.message(a.args[0], 'OpenGTAMap test mail',
                                        'This is a test of the mail server. Nothing to do.\n' + mail.FOOTER))
        sys.exit(f'failed: {err}' if err else 0)


if __name__ == '__main__':
    main()
